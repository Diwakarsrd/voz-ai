"""Offline latency benchmark for the VOZ pipeline.

Provider timings are modeled (see ``ProviderTiming``), so this measures what
VOZ controls: orchestration overhead, stage overlap, chunking, speculation and
barge-in handling under identical provider conditions. For real providers use
``--live``, ``--live-turns`` or ``--live-ablation`` (needs API keys).

Run:
    python -m voz.bench                 # compare presets
    python -m voz.bench --sweep         # sweep tuning knobs
    python -m voz.bench --json          # machine-readable output
    python -m voz.bench --live          # cold vs warm provider probe (needs keys)
    python -m voz.bench --live-turns 1  # live end-to-end run (needs keys)
    python -m voz.bench --live-ablation # all presets, same live providers (needs keys)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import PRESETS, PipelineConfig, preset
from .pipeline import VoicePipeline
from .providers.mock import MockLLM, MockSTT, MockTTS, ScriptUtterance
from .timing import enable_high_resolution_timer
from .types import Event, TurnEndEvent, TurnStartEvent, frame_bytes_for_ms


@dataclass
class BenchTurn:
    text: str
    speech_ms: int = 1100
    reply: str = "Sure, I can help with that."


DEFAULT_TURNS: list[BenchTurn] = [
    BenchTurn(
        "What's the weather in Mumbai today?",
        1100,
        "It's 30 degrees and sunny in Mumbai right now. Light winds, so it should feel warm all afternoon.",
    ),
    BenchTurn(
        "Remind me to call mom at six.",
        1000,
        "Okay, I'll remind you to call mom at six this evening. Anything else?",
    ),
    BenchTurn(
        "How do I make a cup of chai?",
        1100,
        "Boil water with tea leaves, sugar, and ginger. Add milk, simmer for two minutes, then strain it.",
    ),
    BenchTurn(
        "Thanks, that's all for now.",
        900,
        "You're welcome. Have a great day!",
    ),
]


@dataclass
class ProviderTiming:
    """Realistic cloud-provider timings (milliseconds)."""

    stt_finalize_ms: float = 110.0       # endpoint -> final transcript
    llm_ttft_ms: float = 160.0           # TTFT without prompt cache
    llm_cache_ttft_ms: float = 100.0     # TTFT with prompt cache hit
    llm_token_ms: float = 16.0           # per output token
    tts_ttfb_ms: float = 130.0           # TTS request -> first audio bytes
    tts_chars_per_sec: float = 16.0      # speech rate (audio duration)
    tts_rtf: float = 0.15                # generation time / audio duration


@dataclass
class BenchResult:
    name: str
    summary: dict[str, Any]
    turns: list[dict[str, Any]]
    wall_ms: float
    config: dict[str, Any] | None = None
    events: list[Event] | None = None


class _Collector:
    def __init__(self) -> None:
        self.events: list[Event] = []
        self.done: dict[int, asyncio.Event] = {}

    def __call__(self, ev: Event) -> None:
        self.events.append(ev)
        if isinstance(ev, TurnStartEvent):
            self.done.setdefault(ev.turn_id, asyncio.Event())
        elif isinstance(ev, TurnEndEvent):
            self.done.setdefault(ev.turn_id, asyncio.Event()).set()


def _tone_pcm(duration_ms: float, sample_rate: int = 16000, freq: float = 220.0) -> bytes:
    n = max(1, int(sample_rate * duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float32) / sample_rate
    return (8000.0 * np.sin(2.0 * math.pi * freq * t)).astype(np.int16).tobytes()


async def _feed_speech(
    pipeline: VoicePipeline, pcm: bytes, sample_rate: int, frame_ms: int, next_t: float
) -> float:
    fb = frame_bytes_for_ms(frame_ms, sample_rate)
    for off in range(0, len(pcm), fb):
        frame = pcm[off : off + fb]
        if len(frame) < fb:
            frame = frame + b"\x00" * (fb - len(frame))
        pipeline.push_audio(frame)
        next_t += frame_ms / 1000.0
        delay = next_t - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
    return next_t


async def _feed_silence_until(
    pipeline: VoicePipeline,
    event: asyncio.Event,
    sample_rate: int,
    frame_ms: int,
    next_t: float,
    timeout_s: float,
) -> float:
    silent = bytes(frame_bytes_for_ms(frame_ms, sample_rate))
    deadline = time.perf_counter() + timeout_s
    while not event.is_set():
        if time.perf_counter() > deadline:
            raise TimeoutError("turn did not finish before timeout")
        pipeline.push_audio(silent)
        next_t += frame_ms / 1000.0
        delay = next_t - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
    return next_t


async def run_conversation(
    name: str,
    cfg: PipelineConfig,
    turns: Sequence[BenchTurn] | None = None,
    *,
    timing: ProviderTiming | None = None,
    frame_ms: int = 20,
    gap_ms: float = 250.0,
    timeout_s: float = 25.0,
    with_events: bool = False,
    start_delay_s: float = 0.0,
) -> BenchResult:
    timing = timing or ProviderTiming()
    turns = list(turns or DEFAULT_TURNS)
    replies = {t.text: t.reply for t in turns}
    stt = MockSTT(
        [ScriptUtterance(t.text, t.speech_ms) for t in turns],
        finalize_ms=timing.stt_finalize_ms,
    )
    llm = MockLLM(
        replies,
        ttft_ms=timing.llm_ttft_ms,
        cache_ttft_ms=timing.llm_cache_ttft_ms,
        token_ms=timing.llm_token_ms,
    )
    tts = MockTTS(
        ttfb_ms=timing.tts_ttfb_ms,
        chars_per_sec=timing.tts_chars_per_sec,
        rtf=timing.tts_rtf,
    )
    collector = _Collector()
    pipeline = VoicePipeline(cfg, stt=stt, llm=llm, tts=tts, on_event=collector)
    if start_delay_s > 0:
        await asyncio.sleep(start_delay_s)
    await pipeline.start()
    sr = cfg.sample_rate
    t0 = time.perf_counter()
    next_t = t0
    try:
        for i, turn in enumerate(turns):
            pcm = _tone_pcm(turn.speech_ms, sr)
            next_t = await _feed_speech(pipeline, pcm, sr, frame_ms, max(next_t, time.perf_counter()))
            done = collector.done.setdefault(i + 1, asyncio.Event())
            next_t = await _feed_silence_until(
                pipeline, done, sr, frame_ms, next_t, timeout_s
            )
            if gap_ms > 0:
                await asyncio.sleep(gap_ms / 1000.0)
                next_t = time.perf_counter()
    finally:
        await pipeline.close()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return BenchResult(
        name=name,
        summary=pipeline.recorder.summary(),
        turns=[m.breakdown() for m in pipeline.recorder.turns],
        wall_ms=round(wall_ms, 1),
        config=cfg.to_dict(),
        events=collector.events if with_events else None,
    )


async def run_benchmark(
    names: Sequence[str] | None = None,
    turns: Sequence[BenchTurn] | None = None,
    *,
    parallel: bool = True,
    timing: ProviderTiming | None = None,
    **kwargs,
) -> list[BenchResult]:
    names = list(names or ["naive", "streaming", "fast", "ultra"])
    if parallel:
        coros = []
        for i, name in enumerate(names):
            coros.append(
                run_conversation(
                    name,
                    preset(name),
                    turns,
                    timing=timing,
                    start_delay_s=0.02 * i,
                    **kwargs,
                )
            )
        return list(await asyncio.gather(*coros))
    out: list[BenchResult] = []
    for name in names:
        out.append(run_conversation(name, preset(name), turns, timing=timing, **kwargs))
    return out


def sweep_configs() -> list[tuple[str, PipelineConfig]]:
    base = preset("ultra")
    out: list[tuple[str, PipelineConfig]] = []
    for sil in (180, 220, 280, 360):
        out.append((f"silence={sil}", base.replace(vad_min_silence_ms=sil)))
    for fm in (24, 32, 40, 56):
        out.append((f"first_max={fm}", base.replace(first_chunk_max_chars=fm)))
    for par in (0, 1, 2, 3):
        out.append((f"parallel_tts={par}", base.replace(parallel_tts=par)))
    out.append(("spec_tts=off", base.replace(speculative_tts=False)))
    out.append(("spec_llm=off", base.replace(speculative_llm=False)))
    out.append(("first_min=8", base.replace(first_chunk_min_chars=8)))
    return out


async def run_sweep(
    turns: Sequence[BenchTurn] | None = None,
    *,
    timing: ProviderTiming | None = None,
) -> list[BenchResult]:
    configs = sweep_configs()
    coros = [
        run_conversation(name, cfg, turns, timing=timing, start_delay_s=0.02 * i)
        for i, (name, cfg) in enumerate(configs)
    ]
    return list(await asyncio.gather(*coros))


def _cell(stat: dict[str, Any] | None, key: str = "p50") -> str:
    if not stat:
        return "-"
    v = stat.get(key)
    return "-" if v is None else f"{v:.0f}"


def format_table(results: Sequence[BenchResult]) -> str:
    header = (
        f"{'config':<20} {'turns':>5} {'TTFA p50':>8} {'TTFA p95':>8} {'TTFA max':>8} "
        f"{'LLM TTFT':>8} {'TTS TTFB':>8} {'endpt':>5} {'STT fin':>7} {'total p50':>9} "
        f"{'spec acc':>8} {'spec':>4}"
    )
    lines = [header, "-" * len(header)]
    for r in results:
        s = r.summary
        spec = s.get("speculative") or {}
        acc = spec.get("accept_rate")
        acc_s = f"{acc * 100:.0f}%" if acc is not None else "-"
        lines.append(
            f"{r.name:<20} {s['turns_completed']:>5} {_cell(s.get('ttfa_ms')):>8} "
            f"{_cell(s.get('ttfa_ms'), 'p95'):>8} {_cell(s.get('ttfa_ms'), 'max'):>8} "
            f"{_cell(s.get('llm_ttft_ms')):>8} {_cell(s.get('tts_ttfb_ms')):>8} "
            f"{_cell(s.get('endpoint_wait_ms')):>5} {_cell(s.get('stt_finalize_ms')):>7} "
            f"{_cell(s.get('total_ms')):>9} {acc_s:>8} {spec.get('started', 0):>4}"
        )
    lines.append("")
    lines.append("Values in ms. TTFA = end of user speech -> first assistant audio byte.")
    return "\n".join(lines)


def _median(values: Sequence[float]) -> float:
    s = sorted(values)
    return s[len(s) // 2] if s else float("nan")


async def probe_live(llm, tts, stt=None, *, repeats: int = 4) -> dict[str, Any]:
    """Measure cold (first request) vs warm (reused connection) TTFB.

    Cold = the first request on a fresh provider/client: it pays DNS + TCP +
    TLS. Warm = later requests on the same client: the connection is reused.
    """
    out: dict[str, Any] = {}

    llm_times: list[float | None] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        first: float | None = None
        async for delta in llm.stream(
            [{"role": "user", "content": "Say hello in three words."}],
            prompt_cache=False,
        ):
            if delta and first is None:
                first = time.perf_counter() - t0
                break
        llm_times.append(None if first is None else round(first * 1000.0, 1))
    out["llm_ttft_cold_ms"] = llm_times[0]
    warm = [v for v in llm_times[1:] if v is not None]
    out["llm_ttft_warm_ms"] = round(_median(warm), 1) if warm else None
    region = getattr(llm, "last_headers", {}).get("x-groq-region")
    if region:
        out["llm_region"] = region

    tts_times: list[float | None] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        first = None
        async for chunk in tts.stream("Hello there."):
            if chunk:
                first = time.perf_counter() - t0
                break
        tts_times.append(None if first is None else round(first * 1000.0, 1))
    out["tts_ttfb_cold_ms"] = tts_times[0]
    warm = [v for v in tts_times[1:] if v is not None]
    out["tts_ttfb_warm_ms"] = round(_median(warm), 1) if warm else None

    if stt is not None and hasattr(stt, "open"):
        connects: list[float] = []
        for _ in range(2):
            try:
                session = await stt.open()
                await session.close()
                connects.append(float(getattr(stt, "last_connect_ms", float("nan"))))
            except Exception as exc:
                connects.append(float("nan"))
                out["stt_error"] = repr(exc)
                break
        if len(connects) == 2:
            out["stt_connect_cold_ms"] = round(connects[0], 1)
            out["stt_connect_warm_ms"] = round(connects[1], 1)
    return out


def format_live_probe(p: dict[str, Any]) -> str:
    def _v(key: str) -> str:
        v = p.get(key)
        return "-" if v is None else f"{v:.0f} ms"

    rows = [
        ("LLM TTFT", _v("llm_ttft_cold_ms"), _v("llm_ttft_warm_ms")),
        ("TTS TTFB", _v("tts_ttfb_cold_ms"), _v("tts_ttfb_warm_ms")),
        ("STT connect", _v("stt_connect_cold_ms"), _v("stt_connect_warm_ms")),
    ]
    lines = [f"{'stage':<12} {'cold':>10} {'warm':>10}", "-" * 34]
    for stage, cold, warm in rows:
        if cold == "-" and warm == "-":
            continue
        lines.append(f"{stage:<12} {cold:>10} {warm:>10}")
    if p.get("llm_region"):
        lines.append(f"LLM region header: {p['llm_region']}")
    if p.get("stt_error"):
        lines.append(f"STT probe error: {p['stt_error']}")
    lines.append("Cold = first request on a fresh client (pays DNS/TCP/TLS). Warm = reused connection.")
    return "\n".join(lines)


async def run_live_conversation(
    name: str,
    cfg: PipelineConfig,
    turns: Sequence[BenchTurn] | None = None,
    *,
    frame_ms: int = 20,
    gap_ms: float = 800.0,
    timeout_s: float = 45.0,
    warmup: bool = True,
) -> BenchResult:
    """Live end-to-end run with real providers from the environment.

    Question audio is synthesized with the active TTS provider (16 kHz PCM).
    """
    from .factory import build_providers, close_providers

    turns = list(turns or DEFAULT_TURNS)
    stt, llm, tts = build_providers(cfg)
    if warmup:
        for p in (llm, tts):
            fn = getattr(p, "warmup", None)
            if fn is not None:
                try:
                    await fn()
                except Exception:
                    pass
    collector = _Collector()
    pipeline = VoicePipeline(cfg, stt=stt, llm=llm, tts=tts, on_event=collector)
    await pipeline.start()
    sr = cfg.sample_rate
    t0 = time.perf_counter()
    next_t = t0
    try:
        for i, turn in enumerate(turns):
            chunks: list[bytes] = []
            async for audio in tts.stream(turn.text):
                if audio:
                    chunks.append(audio)
            pcm = b"".join(chunks)
            if not pcm:
                raise RuntimeError("could not synthesize question audio")
            next_t = await _feed_speech(pipeline, pcm, sr, frame_ms, max(next_t, time.perf_counter()))
            done = collector.done.setdefault(i + 1, asyncio.Event())
            next_t = await _feed_silence_until(pipeline, done, sr, frame_ms, next_t, timeout_s)
            if gap_ms > 0:
                await asyncio.sleep(gap_ms / 1000.0)
                next_t = time.perf_counter()
    finally:
        await pipeline.close()
        await close_providers((stt, llm, tts))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return BenchResult(
        name=name,
        summary=pipeline.recorder.summary(),
        turns=[m.breakdown() for m in pipeline.recorder.turns],
        wall_ms=round(wall_ms, 1),
        config=cfg.to_dict(),
    )


async def run_live_ablation(
    names: Sequence[str] | None = None,
    turns: Sequence[BenchTurn] | None = None,
    **kwargs,
) -> list[BenchResult]:
    """Run several presets against the same live providers, one after another.

    Every preset gets a fresh set of providers and a warm-up, so the only
    difference between rows is VOZ's orchestration strategy.
    """
    names = list(names or ["naive", "streaming", "fast", "ultra"])
    out: list[BenchResult] = []
    for name in names:
        out.append(await run_live_conversation(name, preset(name), turns, **kwargs))
    return out


def format_live_ablation(results: Sequence[BenchResult]) -> str:
    lines = [format_table(results), ""]
    base = next((r for r in results if r.name == "naive"), None)
    base_p50 = ((base.summary.get("ttfa_ms") or {}).get("p50") if base else None)
    if base_p50:
        lines.append(f"Change vs naive TTFA p50 ({base_p50:.0f} ms):")
        for r in results:
            if r is base:
                continue
            p50 = (r.summary.get("ttfa_ms") or {}).get("p50")
            if p50 is None:
                continue
            diff = p50 - base_p50
            pct = diff / base_p50 * 100.0
            lines.append(
                f"  {r.name:<10} {diff:+.0f} ms ({pct:+.0f}%) -> {p50:.0f} ms"
            )
    return "\n".join(lines)


def _result_to_dict(r: BenchResult) -> dict[str, Any]:
    d: dict[str, Any] = {
        "name": r.name,
        "summary": r.summary,
        "turns": r.turns,
        "wall_ms": r.wall_ms,
    }
    if r.config is not None:
        d["config"] = r.config
    return d


def main(argv: Sequence[str] | None = None) -> int:
    enable_high_resolution_timer()
    parser = argparse.ArgumentParser(
        prog="python -m voz.bench",
        description="Benchmark VOZ pipeline strategies with modeled provider latencies.",
    )
    parser.add_argument("--presets", default=None, help="comma list (default: all presets)")
    parser.add_argument("--turns", type=int, default=0, help="number of scripted turns (0 = all)")
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", default="", help="write JSON results to this path")
    parser.add_argument("--live", action="store_true", help="cold vs warm provider probe with real keys")
    parser.add_argument("--live-turns", type=int, default=0, help="run a live end-to-end conversation (needs keys)")
    parser.add_argument("--preset", default="ultra", help="preset for --live-turns")
    parser.add_argument("--live-ablation", action="store_true", help="run --presets against the same live providers (needs keys)")
    parser.add_argument("--no-warmup", action="store_true", help="skip provider warmup in live runs")
    args = parser.parse_args(argv)

    turns = DEFAULT_TURNS[: args.turns] if args.turns > 0 else DEFAULT_TURNS
    if args.live or args.live_turns > 0 or args.live_ablation:
        from .factory import build_providers, close_providers

        cfg = preset(args.preset)

        async def _run_live() -> tuple[dict[str, Any] | None, list[BenchResult]]:
            probe = None
            res: list[BenchResult] = []
            if args.live:
                providers = build_providers(cfg)
                stt, llm, tts = providers
                try:
                    probe = await probe_live(llm, tts, stt)
                finally:
                    await close_providers(providers)
            if args.live_ablation:
                names = [
                    n.strip()
                    for n in (args.presets or "naive,streaming,fast,ultra").split(",")
                    if n.strip()
                ]
                for n in names:
                    if n not in PRESETS:
                        parser.error(f"unknown preset {n!r}; choose from {sorted(PRESETS)}")
                res = await run_live_ablation(
                    names,
                    turns[: args.live_turns or 3],
                    warmup=not args.no_warmup,
                )
            elif args.live_turns > 0:
                res = [
                    await run_live_conversation(
                        args.preset,
                        cfg,
                        turns[: args.live_turns],
                        warmup=not args.no_warmup,
                    )
                ]
            return probe, res

        probe, res = asyncio.run(_run_live())
        if args.json:
            out: dict[str, Any] = {}
            if probe is not None:
                out["probe"] = probe
            if res:
                out["live"] = [_result_to_dict(r) for r in res]
            print(json.dumps(out, indent=2))
        else:
            if probe is not None:
                print(format_live_probe(probe))
            if res:
                if args.live_ablation:
                    print(format_live_ablation(res))
                else:
                    print(format_table(res))
        if res and args.out:
            Path(args.out).write_text(
                json.dumps([_result_to_dict(r) for r in res], indent=2), encoding="utf-8"
            )
        return 0

    if args.sweep:
        results = asyncio.run(run_sweep(turns))
    else:
        names = [
            n.strip()
            for n in (args.presets or "naive,streaming,fast,ultra").split(",")
            if n.strip()
        ]
        for n in names:
            if n not in PRESETS:
                parser.error(f"unknown preset {n!r}; choose from {sorted(PRESETS)}")
        results = asyncio.run(run_benchmark(names, turns, parallel=not args.sequential))

    print(format_table(results))
    if args.json or args.out:
        payload = [_result_to_dict(r) for r in results]
        text = json.dumps(payload, indent=2)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        if args.json:
            print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
