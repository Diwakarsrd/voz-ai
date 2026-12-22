# VOZ - a fast, streaming voice AI pipeline

VOZ is a cascaded, streaming voice agent built to stay under 800 ms from the
moment the user stops speaking to the moment the AI starts talking back, and
to get as close to 500 ms as the providers allow. It is written in Python
(asyncio) with FastAPI and WebRTC-ready transport (WebSocket by default), and
ships with mock providers so the whole system can be run and measured with no
API keys.

## Product demo: Indian-English voice agent

The narrow use case is a fast voice agent for Indian English support calls:
the user speaks, the agent answers, and the user can interrupt at any time.
`python -m voz.server` serves a product demo page at
`http://127.0.0.1:8765`:

- Start/stop microphone control, a live waveform, a streaming conversation
  transcript, and an interrupt button (barge-in).
- A type-a-message box, so the full LLM -> TTS -> audio path also runs without
  a microphone (typed turns skip the microphone and STT).
- A live latency panel: time to first audio with a colour grade (green under
  500 ms, amber under 800 ms, red above), plus the stage breakdown (end-of-
  speech wait, speech to text, model first token, voice first byte), recent
  turns, and the session p50. On load the page shows an example session with
  the mock `ultra` benchmark numbers; the first real turn replaces it.
- A mode switch to compare `ultra`, `fast`, `streaming`, and `naive` on the
  same page.
- A clear status pill: **Live** (real STT/LLM/TTS) or **Demo mode** (mock
  providers, scripted replies, tone audio), so nobody mistakes the offline
  demo for the live product.

The server exposes `/api/info` for that status (provider names, mode,
language, sample rate; never keys). Copy `.env.example` to `.env`, fill in
`DEEPGRAM_API_KEY` and `OPENAI_API_KEY`, and the same page runs live. The
default STT language is `en-IN` and `DEEPGRAM_REGION=in` uses Deepgram's
India endpoint.

## What is implemented

- `voz/vad.py` - lightweight energy-based Voice Activity Detector and
  endpointer (pre-roll, noise-floor adaptation, onset and silence thresholds).
  Only depends on `feed(frame) -> list[VADEvent]`, so a Silero/WebRTC VAD
  can be swapped in later.
- `voz/chunker.py` - clause and sentence chunker that emits the first short
  clause as early as possible, then sentence-sized chunks, with guards for
  abbreviations, decimals, initials, and ellipses.
- `voz/pipeline.py` - the orchestrator: stages overlap, streaming STT feeds
  partials into the LLM, TTS jobs run in parallel and play in order, audio
  playback is gated on confirmation, and barge-in cancels the active turn.
- `voz/providers/` - mock providers (realistic latency model, offline) plus
  cloud adapters: OpenAI-compatible streaming LLM, Deepgram streaming STT,
  and Deepgram / ElevenLabs / Cartesia streaming TTS.
- `voz/server.py` - FastAPI WebSocket server (binary PCM16 in/out), `/api/info`
  provider status, and the browser product demo (microphone capture, streaming
  playback, live latency meter, mock/live banner).
- `voz/bench.py` - benchmark and tuning sweep.
- `voz/metrics.py` - per-turn latency breakdown and percentiles.

## Latency strategy

1. Speculation: a stable or sentence-final partial transcript starts the LLM
   (and, when `speculative_tts` is on, the first TTS request) before the
   final transcript arrives. Playback is gated until the final transcript
   confirms the partial; on mismatch the speculative work is cancelled and
   restarted with the final text. This is the single biggest win.
2. Clause chunking: the first speakable chunk is the first short clause
   (`first_chunk_max_chars` ~ 40), so TTS starts on the first few words.
3. Parallel TTS: later chunks synthesize while earlier chunks play, in order.
4. Short, stable system prompt + prompt caching for low LLM TTFT.
5. Prompt-cache-friendly message layout (system prompt first, stable prefix).
6. Tunable endpoint silence (`vad_min_silence_ms`): lower is faster, higher
   is safer against cutting the user mid-pause.

## Benchmark (mock provider timings)

The numbers below come from `python -m voz.bench` with **mock providers**
(modeled network/GPU timings, no API calls). They isolate what VOZ controls:
orchestration overhead, stage overlap, chunking, speculation, and barge-in.
The raw output is saved in `assets/benchmarks.txt`. These are not live
network measurements; the live runs are listed separately below.

| preset    | turns | TTFA p50 | TTFA p95 | LLM TTFT | TTS TTFB | endpoint | STT final | spec accept |
|-----------|------:|---------:|---------:|---------:|---------:|---------:|----------:|-------------|
| naive     | 4     | 885 ms   | 947 ms   | 160 ms   | 124 ms   | 275 ms   | 83 ms     | -           |
| streaming | 4     | 777 ms   | 842 ms   | 156 ms   | 120 ms   | 277 ms   | 92 ms     | -           |
| fast      | 4     | 620 ms   | 707 ms   | 99 ms    | 127 ms   | 279 ms   | 94 ms     | -           |
| ultra     | 4     | 368 ms   | 383 ms   | 98 ms    | 127 ms   | 281 ms   | 83 ms     | 100% (4/4)  |

TTFA = end of user speech to first assistant audio byte. The `ultra` preset
meets the under-500 ms target with 368 ms p50 and 383 ms p95.

A tuning sweep (`python -m voz.bench --sweep`) shows the endpoint silence is
the dominant knob: 180 ms gives ~264 ms TTFA, 360 ms gives ~444 ms. The
default of 280 ms is a balanced choice; lower it for faster (but riskier)
turn-taking.

## Live benchmark (Groq + Deepgram)

### First live run (before connection reuse)

Measured with real cloud providers from India: Groq `openai/gpt-oss-20b` LLM,
Deepgram streaming STT `nova-3`, Deepgram streaming TTS `aura-2-thalia-en`.
Single run, 4 turns (3 completed).

| preset | turns | TTFA p50 | TTFA p95 | LLM TTFT | TTS TTFB | STT final |
|--------|------:|---------:|---------:|---------:|---------:|----------:|
| ultra  | 3     | 6108 ms  | 6287 ms  | 1919 ms  | 3274 ms  | 558 ms    |

The extra ~5.7 s was provider-side, not orchestration:
- **LLM (1919 ms):** `openai/gpt-oss-20b` is a reasoning model. Its first
  tokens go to a hidden `reasoning` channel, so voice content is delayed.
  The only other fast models on this account were `allam-2-7b` and
  `qwen/qwen3.8-27b`; `llama-3.1-8b-instant` was not available. Groq's
  `x-groq-region` header was `bom`.
- **TTS (3274 ms):** each chunk opened a new HTTP connection to
  `api.deepgram.com` (US), paying DNS + TCP + TLS from India every time.

### Cold vs warm connection probe (`python -m voz.bench --live`)

First request on a fresh client (cold) vs later requests on the same pooled
client (warm). Measured with `allam-2-7b` and `DEEPGRAM_REGION=in`:

| stage       | cold (default US host) | warm (default US host) | cold (`in` region) | warm (`in` region) |
|-------------|-----------------------:|-----------------------:|-------------------:|-------------------:|
| LLM TTFT    | 1370 ms                | 143 ms                 | 1365 ms            | 153 ms             |
| TTS TTFB    | 1872 ms                | 884 ms                 | 1237 ms            | 220 ms             |
| STT connect | 1123 ms                | 1010 ms                | 306 ms             | 461 ms             |

Pooling removes most of the warm-request cost, and the India regional
endpoint (`api.in.deepgram.com`) cuts TTS and STT connection time further.
`DEEPGRAM_REGION=in` (or `DEEPGRAM_BASE_URL`) selects it.

### Live smoke after pooling + region

`python -m voz.bench --live-turns 1` with warm-up, pooled keep-alive client,
`DEEPGRAM_REGION=in`, and `allam-2-7b` (one warm turn, speech synthesized by
Deepgram TTS):

| turns | TTFA p50 | LLM TTFT | TTS TTFB | endpoint | STT final |
|------:|---------:|---------:|---------:|---------:|----------:|
| 1     | 693 ms   | 148 ms   | 156 ms   | 280 ms   | 104 ms    |

This is a single warm turn, so treat it as a smoke result, not a distribution.

### Live ablation: all presets, same live providers (`python -m voz.bench --live-ablation`)
Each preset got fresh providers, a warm-up, and 3 live turns with the same
`allam-2-7b` + Deepgram setup (`DEEPGRAM_REGION=in`). Raw output is in
`assets/live_ablation.txt` and `assets/live_ablation.json`.

| preset | turns | TTFA p50 | TTFA p95 | LLM TTFT | TTS TTFB | endpoint | STT final | total p50 | spec started |
|--------|------:|---------:|---------:|---------:|---------:|---------:|----------:|----------:|-------------:|
| naive | 3 | 744 ms | 791 ms | 137 ms | 164 ms | 281 ms | 67 ms | 3552 ms | 0 |
| streaming | 3 | 689 ms | 712 ms | 151 ms | 164 ms | 280 ms | 66 ms | 2117 ms | 0 |
| fast | 3 | 938 ms | 942 ms | 157 ms | 184 ms | 281 ms | 270 ms | 2851 ms | 0 |
| ultra | 2 | 709 ms | 763 ms | 98 ms | 155 ms | 279 ms | 67 ms | 2290 ms | 1 (100% accepted) |

What this shows, honestly:
* **No clear TTFA win from the presets in live cloud runs.** All rows sit in
the 689-938 ms range set by endpoint (280 ms) + Deepgram finalize (~70-270 ms)
+ LLM TTFT (~140 ms) + TTS TTFB (~160 ms). The `fast` row is slower because its
second turn had a 270 ms STT finalize; single 3-turn samples are noisy. An
earlier run gave 678 / 690 / 682 / 617 ms for naive / streaming / fast / ultra,
and a standalone `ultra` rerun gave 707.7 ms over 3 turns. Another full run hit
a 45 s turn timeout, so live numbers vary run to run.
* **Speculation almost never fires with Deepgram.** `ultra` started speculative
generation on 1 of 24 live turns across our runs (0 of 10 in the first full
ablation, 0 of 3 in the standalone `ultra` rerun, 1 of 11 in the saved run).
A probe of Deepgram streaming STT
on "What's the weather in Mumbai today?" showed only two partials:
"What's the weather" at 1574 ms into the audio, then the full text at 3094 ms,
only 24 ms before the final at 3126 ms. The pipeline only speculates on a
repeated partial or one ending in punctuation, so it waits for the final.
* **Chunked/parallel TTS cuts total turn time**, not TTFA, in these runs.

So the mock benchmark isolates VOZ's scheduling gain under modeled providers
(stable partials, fixed TTFB). With live Deepgram + Groq, provider latency and
endpointing dominate, and the speculative edge is small unless the STT emits
stable partials earlier or the endpoint silence is longer.

### Mock vs live side by side

| setup                              | TTFA p50 | LLM TTFT | TTS TTFB | STT final |
|------------------------------------|---------:|---------:|---------:|----------:|
| mock orchestration (`ultra`, 4 turns) | 368 ms | 98 ms    | 127 ms   | 83 ms     |
| live cloud, first run (3 turns)    | 6108 ms  | 1919 ms  | 3274 ms  | 558 ms    |
| live cloud, pooled + `in` region, 1 warm turn | 693 ms | 148 ms | 156 ms  | 104 ms    |

The mock row shows VOZ's orchestration overhead under modeled provider
timings (368 ms). The live rows show that provider TTFB and network setup
dominate real latency. Connection reuse and the regional endpoint bring the
live path under 1 s, but the live ablation above does not show a reliable
TTFA gain from speculation with Deepgram's sparse partials.

## Fully local benchmark (zero cloud keys)

A zero-keys end-to-end benchmark is possible by wiring the adapters to local
services: `faster-whisper` for STT, Ollama at `http://localhost:11434/v1` for
the LLM (plugs into the existing OpenAI-compatible adapter with a dummy key),
and Kokoro-FastAPI at `http://localhost:8880/v1` for TTS. It will not measure
cloud network RTT, but it does give a real, non-mock hardware benchmark.
These services are not installed in this repo; install them locally and swap
the providers in `voz/bench.py`'s `run_conversation` to measure your own
machine.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pytest -q                 # 25 tests
python -m voz.bench                 # compare presets
python -m voz.bench --live          # cold vs warm provider probe (needs keys)
python -m voz.bench --live-turns 1  # live end-to-end run (needs keys)
python -m voz.bench --live-ablation # all presets, same live providers (needs keys)
python -m voz.server                # http://127.0.0.1:8765
```

The server runs fully offline with mock providers (scripted conversation,
tone audio) until you set real API keys. The demo page shows **Demo mode**
in that state and switches to **Live** once keys are set.

## Going live

Copy `.env.example` to `.env`, fill in the keys, and restart the server. VOZ
loads the project root `.env` automatically; shell environment variables win
if both are set (`.env.example` lists all of them):

- `DEEPGRAM_API_KEY` - streaming STT (and TTS if chosen)
- `OPENAI_API_KEY` - streaming LLM (any OpenAI-compatible endpoint)
- `ELEVENLABS_API_KEY` / `CARTESIA_API_KEY` - streaming TTS

Select providers with `VOZ_STT`, `VOZ_LLM`, `VOZ_TTS` (`auto` by default,
which picks a provider whose key is present). Model and voice overrides are
documented in `voz/factory.py`. Set `DEEPGRAM_REGION=in` (or
`DEEPGRAM_BASE_URL`) to use the India regional endpoint, and keep the pooled
HTTP client alive across chunks (now the default in the cloud adapters).

## Tests

- `tests/test_chunker.py` - clause/sentence splitting, abbreviations, decimals
- `tests/test_vad.py` - speech start/end, noise adaptation, short blips
- `tests/test_metrics.py` - latency aggregation and percentiles
- `tests/test_pipeline.py` - speculative acceptance, audio gating, strategy
  speed-up, speculative mismatch recovery, barge-in, overhead, silence, history

## Tuning knobs

See `voz/config.py` (`PipelineConfig`) and the named presets `naive`,
`streaming`, `fast`, `ultra`. Key fields: `vad_min_silence_ms`,
`vad_onset_ms`, `first_chunk_min_chars`, `first_chunk_max_chars`,
`chunk_max_chars`, `speculative_llm`, `speculative_tts`, `parallel_tts`,
`prompt_cache`, `allow_interrupt`.
