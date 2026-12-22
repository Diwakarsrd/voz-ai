"""Streaming voice pipeline: VAD -> STT -> LLM -> TTS, with overlap and barge-in.

Key latency ideas implemented here:

* Stages run concurrently. Audio frames go to VAD and streaming STT at once.
* Speculation: a stable-enough partial transcript starts the LLM (and
  optionally TTS prefetch) before the final transcript arrives. Playback is
  gated until the final transcript confirms the partial; on mismatch the
  speculative work is cancelled and restarted with the final text.
* Chunking: LLM tokens are cut into the first short clause as early as
  possible, then sentence-sized chunks. Each chunk starts its own TTS job.
* Ordered parallel TTS: later chunks synthesize while earlier chunks play,
  and audio is emitted strictly in chunk order.
* Barge-in: user speech cancels the active turn immediately and drops all
  pending audio for it.
"""

from __future__ import annotations

import asyncio
import difflib
import inspect
import re
import time
from typing import Any, Callable

from .chunker import ClauseChunker
from .config import PipelineConfig
from .metrics import LatencyRecorder
from .providers.base import STTEvent
from .types import (
    AudioFrame,
    AudioOutEvent,
    AssistantDoneEvent,
    ErrorEvent,
    Event,
    InterruptedEvent,
    SpeechEndEvent,
    TextDeltaEvent,
    TranscriptEvent,
    TurnEndEvent,
    TurnMetrics,
    TurnStartEvent,
)
from .vad import EnergyVAD, VADEvent

EventCallback = Callable[[Event], Any]
_NORM_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _normalize(text: str) -> str:
    return " ".join(_NORM_RE.sub(" ", text.lower()).split())


class _Turn:
    def __init__(self, turn_id: int, t_speech_start: float) -> None:
        self.id = turn_id
        self.metrics = TurnMetrics(turn_id=turn_id, t_speech_start=t_speech_start)
        self.stt_in: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.stt_task: asyncio.Task[Any] | None = None
        self.gen_task: asyncio.Task[Any] | None = None
        self.confirmed = asyncio.Event()
        self.cancelled = False
        self.done = False
        self.recorded = False
        self.spec_text: str | None = None
        self.final_text: str | None = None
        self.last_partial_norm: str = ""
        self.prompt_text = ""
        self.reply_text = ""
        self.errors: list[str] = []
        # per generation attempt
        self.chunk_queues: dict[int, asyncio.Queue[bytes | None]] = {}
        self.chunks_done = False
        self.chunk_ready = asyncio.Event()
        self.tts_tasks: list[asyncio.Task[Any]] = []
        self.writer_task: asyncio.Task[Any] | None = None
        self.sem: asyncio.Semaphore | None = None
        self.spec_tts_gate = False


class VoicePipeline:
    def __init__(
        self,
        config: PipelineConfig,
        *,
        stt: Any,
        llm: Any,
        tts: Any,
        on_event: EventCallback | None = None,
        recorder: LatencyRecorder | None = None,
    ) -> None:
        self.cfg = config
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.on_event = on_event
        self.vad = EnergyVAD(config)
        self.recorder = recorder or LatencyRecorder()
        self.history: list[dict[str, str]] = []
        self._in: asyncio.Queue[AudioFrame | None] = asyncio.Queue()
        self._loop_task: asyncio.Task[Any] | None = None
        self._turn_counter = 0
        self._active: _Turn | None = None
        self._turns: list[_Turn] = []
        self._closed = False

    # -- public API ---------------------------------------------------------
    async def start(self) -> None:
        if self._loop_task is None:
            self._closed = False
            self._loop_task = asyncio.create_task(self._loop(), name="voz-loop")

    def push_audio(self, pcm: bytes, t: float | None = None) -> None:
        """Queue a chunk of PCM16 mono audio (any frame size; 20 ms is ideal)."""
        if self._closed or not pcm:
            return
        self._in.put_nowait(
            AudioFrame(
                pcm=pcm,
                sample_rate=self.cfg.sample_rate,
                t=time.perf_counter() if t is None else t,
            )
        )

    def push_frame(self, frame: AudioFrame) -> None:
        if self._closed:
            return
        self._in.put_nowait(frame)

    async def interrupt(self) -> None:
        """Cancel the active assistant turn (barge-in from the client)."""
        turn = self._active
        if turn is not None and not turn.done:
            await self._cancel_turn(turn)

    async def ask(self, text: str) -> None:
        """Start a turn from typed text (no speech audio and no STT).

        Used by the demo page so the full LLM -> TTS -> audio path can run
        without a microphone. Timestamps are measured from the moment the
        text is submitted, so TTFA still means 'question to first audio'.
        """
        text = text.strip()
        if self._closed or not text:
            return
        prev = self._active
        if prev is not None and not prev.done and self.cfg.allow_interrupt:
            await self._cancel_turn(prev)
        self._turn_counter += 1
        now = time.perf_counter()
        turn = _Turn(self._turn_counter, now)
        turn.metrics.t_speech_end = now
        turn.metrics.t_endpoint = now
        self._active = turn
        self._turns.append(turn)
        await self._emit(TurnStartEvent(turn_id=turn.id, t=now))
        await self._emit(
            SpeechEndEvent(turn_id=turn.id, t=now, speech_end_t=now)
        )
        turn.final_text = text
        t_final = time.perf_counter()
        turn.metrics.t_transcript_final = t_final
        await self._emit(
            TranscriptEvent(turn_id=turn.id, kind="final", text=text, t=t_final)
        )
        turn.confirmed.set()
        turn.gen_task = asyncio.create_task(
            self._run_generation(turn, text, speculative=False),
            name=f"gen-{turn.id}",
        )

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._in.put_nowait(None)
        if self._loop_task is not None:
            try:
                await asyncio.wait_for(self._loop_task, timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._loop_task.cancel()
                await asyncio.gather(self._loop_task, return_exceptions=True)
            self._loop_task = None

    # -- input loop ---------------------------------------------------------
    async def _loop(self) -> None:
        try:
            while True:
                frame = await self._in.get()
                if frame is None:
                    break
                await self._process_frame(frame)
        except asyncio.CancelledError:
            raise
        finally:
            await self._shutdown()

    async def _process_frame(self, frame: AudioFrame) -> None:
        speech_started = False
        for ev in self.vad.feed(frame):
            if ev.kind == "speech_start":
                speech_started = True
                await self._on_speech_start(ev)
            elif ev.kind == "speech_end":
                await self._on_speech_end(ev)
        turn = self._active
        if (
            not speech_started
            and self.vad.in_speech
            and turn is not None
            and not turn.done
            and turn.stt_task is not None
        ):
            turn.stt_in.put_nowait(frame.pcm)

    async def _on_speech_start(self, ev: VADEvent) -> None:
        prev = self._active
        if prev is not None and not prev.done and self.cfg.allow_interrupt:
            await self._cancel_turn(prev)
        self._turn_counter += 1
        turn = _Turn(self._turn_counter, ev.t)
        self._active = turn
        self._turns.append(turn)
        await self._emit(TurnStartEvent(turn_id=turn.id, t=ev.t))
        turn.stt_task = asyncio.create_task(
            self._stt_pump(turn, ev.pre_roll), name=f"stt-{turn.id}"
        )

    async def _on_speech_end(self, ev: VADEvent) -> None:
        turn = self._active
        if turn is None or turn.done:
            return
        turn.metrics.t_speech_end = ev.speech_end_t
        turn.metrics.t_endpoint = ev.t
        await self._emit(
            SpeechEndEvent(turn_id=turn.id, t=ev.t, speech_end_t=ev.speech_end_t)
        )
        turn.stt_in.put_nowait(None)

    # -- STT ----------------------------------------------------------------
    async def _stt_pump(self, turn: _Turn, initial_audio: bytes) -> None:
        session = None
        send_task: asyncio.Task[Any] | None = None
        try:
            session = await self.stt.open()

            async def sender() -> None:
                if initial_audio:
                    await session.send_audio(initial_audio)
                while True:
                    pcm = await turn.stt_in.get()
                    if pcm is None:
                        break
                    await session.send_audio(pcm)
                await session.finish()

            send_task = asyncio.create_task(sender(), name=f"stt-send-{turn.id}")
            async for ev in session.events():
                if turn.cancelled or turn.done:
                    break
                if ev.kind == "partial":
                    await self._on_partial(turn, ev)
                elif ev.kind == "final":
                    await self._on_final(turn, ev)
                    break
                elif ev.kind == "error":
                    await self._fail_turn(turn, f"stt: {ev.text}")
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._fail_turn(turn, f"stt: {exc!r}")
        finally:
            if send_task is not None and not send_task.done():
                send_task.cancel()
            if send_task is not None:
                await asyncio.gather(send_task, return_exceptions=True)
            if session is not None:
                try:
                    await session.close()
                except Exception:
                    pass

    async def _on_partial(self, turn: _Turn, ev: STTEvent) -> None:
        if turn.cancelled or turn.done:
            return
        await self._emit(
            TranscriptEvent(turn_id=turn.id, kind="partial", text=ev.text, t=ev.t)
        )
        cfg = self.cfg
        if not cfg.speculative_llm or turn.gen_task is not None:
            return
        text = ev.text.strip()
        norm = _normalize(text)
        if len(norm) < cfg.speculative_min_chars:
            return
        # Only speculate on a partial that looks stable or sentence-final, so
        # we do not waste work (and risk a wrong answer) on a half word.
        stable = bool(norm) and norm == turn.last_partial_norm
        clause_end = bool(text) and text[-1] in ",;:—–.?!。。！？…"
        turn.last_partial_norm = norm
        if not (stable or clause_end):
            print(f"VOZ partial: {text!r} stable={stable} clause_end={clause_end} -> no spec", flush=True)
            return
        turn.spec_text = text
        print(f"VOZ partial: {text!r} stable={stable} clause_end={clause_end} -> SPEC", flush=True)
        turn.metrics.speculative = True
        turn.gen_task = asyncio.create_task(
            self._run_generation(turn, text, speculative=True),
            name=f"gen-spec-{turn.id}",
        )

    async def _on_final(self, turn: _Turn, ev: STTEvent) -> None:
        if turn.cancelled or turn.done:
            return
        final_text = ev.text.strip()
        turn.final_text = final_text
        turn.metrics.t_transcript_final = ev.t
        await self._emit(
            TranscriptEvent(turn_id=turn.id, kind="final", text=final_text, t=ev.t)
        )
        if not final_text:
            if turn.gen_task is None:
                await self._finish_turn(turn)
            return

        gen = turn.gen_task
        if gen is not None and not gen.done():
            spec_text = turn.spec_text or ""
            compatible = self._compatible(spec_text, final_text)
            turn.metrics.speculative_accepted = compatible
            if compatible:
                turn.prompt_text = final_text
                turn.metrics.prompt = final_text
                turn.confirmed.set()
                return  # keep the in-flight speculative generation
            # Mismatch: drop the speculative work and regenerate from final text.
            await self._cancel_generation(turn)
        elif turn.metrics.speculative and turn.metrics.speculative_accepted is None:
            turn.metrics.speculative_accepted = False

        turn.confirmed.set()
        turn.gen_task = asyncio.create_task(
            self._run_generation(turn, final_text, speculative=False),
            name=f"gen-{turn.id}",
        )

    def _compatible(self, partial: str, final: str) -> bool:
        a = _normalize(partial)
        b = _normalize(final)
        if not a or not b:
            return False
        if a == b:
            return True
        ratio = difflib.SequenceMatcher(None, a, b).ratio()
        return ratio >= self.cfg.speculative_similarity

    async def _cancel_generation(self, turn: _Turn) -> None:
        task = turn.gen_task
        turn.gen_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        # reset any state a new attempt will re-create
        turn.writer_task = None
        turn.tts_tasks = []

    # -- LLM -> chunker -> TTS ---------------------------------------------
    def _build_messages(self, user_text: str) -> list[dict[str, str]]:
        max_msgs = max(0, self.cfg.max_history_turns * 2)
        history = self.history[-max_msgs:] if max_msgs else []
        return [
            {"role": "system", "content": self.cfg.system_prompt},
            *history,
            {"role": "user", "content": user_text},
        ]

    async def _run_generation(self, turn: _Turn, text: str, *, speculative: bool) -> None:
        try:
            await self._generate(turn, text, speculative=speculative)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._fail_turn(turn, f"generation: {exc!r}")
            return
        if not turn.cancelled:
            await self._finish_turn(turn)

    async def _generate(self, turn: _Turn, user_text: str, *, speculative: bool) -> None:
        cfg = self.cfg
        turn.prompt_text = user_text
        turn.reply_text = ""
        turn.metrics.prompt = user_text
        turn.metrics.t_llm_start = time.perf_counter()
        turn.metrics.t_llm_first_token = None
        turn.metrics.t_first_chunk = None
        turn.metrics.t_tts_start = None
        turn.metrics.t_tts_first_byte = None
        turn.metrics.t_first_audio = None
        turn.chunk_queues = {}
        turn.chunks_done = False
        turn.chunk_ready = asyncio.Event()
        turn.tts_tasks = []
        turn.spec_tts_gate = speculative and not cfg.speculative_tts
        turn.sem = asyncio.Semaphore(max(1, cfg.parallel_tts)) if cfg.parallel_tts > 0 else None

        chunker = (
            ClauseChunker(
                fast_first=cfg.fast_first_chunk,
                first_min=cfg.first_chunk_min_chars,
                first_max=cfg.first_chunk_max_chars,
                max_chars=cfg.chunk_max_chars,
            )
            if cfg.stream_chunks
            else None
        )

        writer = asyncio.create_task(self._write_audio(turn), name=f"audio-{turn.id}")
        turn.writer_task = writer
        messages = self._build_messages(user_text)
        try:
            stream = self.llm.stream(messages, prompt_cache=cfg.prompt_cache)
            try:
                if not cfg.stream_chunks:
                    parts: list[str] = []
                    async for delta in stream:
                        if not delta:
                            continue
                        if turn.metrics.t_llm_first_token is None:
                            turn.metrics.t_llm_first_token = time.perf_counter()
                        turn.reply_text += delta
                        parts.append(delta)
                        await self._emit(TextDeltaEvent(turn_id=turn.id, text=delta))
                    self._spawn_tts(turn, "".join(parts).strip())
                else:
                    assert chunker is not None
                    async for delta in stream:
                        if not delta:
                            continue
                        if turn.metrics.t_llm_first_token is None:
                            turn.metrics.t_llm_first_token = time.perf_counter()
                        turn.reply_text += delta
                        await self._emit(TextDeltaEvent(turn_id=turn.id, text=delta))
                        for chunk in chunker.feed(delta):
                            self._spawn_tts(turn, chunk)
                    for chunk in chunker.flush():
                        self._spawn_tts(turn, chunk)
            finally:
                closer = getattr(stream, "aclose", None)
                if closer is not None:
                    try:
                        await closer()
                    except Exception:
                        pass
            turn.chunks_done = True
            turn.chunk_ready.set()
            await asyncio.gather(writer, *turn.tts_tasks, return_exceptions=True)
        finally:
            children: list[asyncio.Task[Any]] = [writer, *turn.tts_tasks]
            pending = [c for c in children if not c.done()]
            for c in pending:
                c.cancel()
            if children:
                await asyncio.gather(*children, return_exceptions=True)

    def _spawn_tts(self, turn: _Turn, text: str) -> None:
        text = text.strip()
        if not text:
            return
        idx = len(turn.chunk_queues)
        q: asyncio.Queue[bytes | None] = asyncio.Queue()
        turn.chunk_queues[idx] = q
        if turn.metrics.t_first_chunk is None:
            turn.metrics.t_first_chunk = time.perf_counter()
        turn.chunk_ready.set()
        task = asyncio.create_task(
            self._synth(turn, idx, text, q), name=f"tts-{turn.id}-{idx}"
        )
        turn.tts_tasks.append(task)

    async def _synth(self, turn: _Turn, idx: int, text: str, q: asyncio.Queue) -> None:
        try:
            if turn.spec_tts_gate:
                await turn.confirmed.wait()
            sem = turn.sem
            if sem is not None:
                await sem.acquire()
            try:
                if turn.cancelled:
                    return
                if turn.metrics.t_tts_start is None:
                    turn.metrics.t_tts_start = time.perf_counter()
                agen = self.tts.stream(text)
                try:
                    async for audio in agen:
                        if turn.cancelled or not audio:
                            continue
                        if turn.metrics.t_tts_first_byte is None:
                            turn.metrics.t_tts_first_byte = time.perf_counter()
                        await q.put(audio)
                finally:
                    closer = getattr(agen, "aclose", None)
                    if closer is not None:
                        try:
                            await closer()
                        except Exception:
                            pass
            finally:
                if sem is not None:
                    sem.release()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            turn.errors.append(f"tts[{idx}]: {exc!r}")
            await self._emit(ErrorEvent(turn_id=turn.id, message=f"tts: {exc!r}"))
        finally:
            q.put_nowait(None)

    async def _write_audio(self, turn: _Turn) -> None:
        # Never play audio for an unconfirmed speculative transcript.
        if not turn.confirmed.is_set():
            await turn.confirmed.wait()
        idx = 0
        while True:
            if turn.cancelled:
                return
            while idx not in turn.chunk_queues:
                if turn.chunks_done and idx >= len(turn.chunk_queues):
                    return
                turn.chunk_ready.clear()
                if idx in turn.chunk_queues or turn.chunks_done:
                    continue
                await turn.chunk_ready.wait()
                if turn.cancelled:
                    return
            q = turn.chunk_queues[idx]
            while True:
                pcm = await q.get()
                if pcm is None:
                    break
                if turn.cancelled:
                    return
                now = time.perf_counter()
                if turn.metrics.t_first_audio is None:
                    turn.metrics.t_first_audio = now
                await self._emit(AudioOutEvent(turn_id=turn.id, pcm=pcm, t=now))
            idx += 1

    # -- turn finish / cancel / fail ---------------------------------------
    async def _finish_turn(self, turn: _Turn) -> None:
        if turn.recorded:
            return
        turn.recorded = True
        turn.done = True
        now = time.perf_counter()
        turn.metrics.t_audio_done = now
        turn.metrics.reply = turn.reply_text.strip()
        if (
            turn.metrics.error is None
            and turn.errors
            and turn.metrics.t_first_audio is None
        ):
            turn.metrics.error = "; ".join(turn.errors)
        if (
            turn.prompt_text
            and turn.reply_text.strip()
            and not turn.cancelled
            and turn.metrics.error is None
        ):
            self.history.append({"role": "user", "content": turn.prompt_text})
            self.history.append({"role": "assistant", "content": turn.reply_text.strip()})
            max_msgs = max(0, self.cfg.max_history_turns * 2)
            if max_msgs and len(self.history) > max_msgs:
                self.history = self.history[-max_msgs:]
        self.recorder.add(turn.metrics)
        await self._emit(AssistantDoneEvent(turn_id=turn.id, t=now, text=turn.metrics.reply))
        await self._emit(
            TurnEndEvent(turn_id=turn.id, t=now, metrics=turn.metrics.breakdown())
        )

    async def _cancel_turn(self, turn: _Turn) -> None:
        if turn.done or turn.recorded:
            return
        turn.cancelled = True
        turn.done = True
        turn.metrics.interrupted = True
        turn.confirmed.set()  # unblock gated TTS/writer tasks so they can exit
        tasks: list[asyncio.Task[Any]] = []
        for task in (turn.stt_task, turn.gen_task, turn.writer_task, *turn.tts_tasks):
            if task is not None and not task.done():
                tasks.append(task)
                task.cancel()
        turn.gen_task = None
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        now = time.perf_counter()
        turn.metrics.t_audio_done = now
        turn.metrics.reply = turn.reply_text.strip()
        await self._emit(InterruptedEvent(turn_id=turn.id, t=now))
        if not turn.recorded:
            turn.recorded = True
            self.recorder.add(turn.metrics)
            await self._emit(
                TurnEndEvent(turn_id=turn.id, t=now, metrics=turn.metrics.breakdown())
            )

    async def _fail_turn(self, turn: _Turn, message: str) -> None:
        if turn.recorded:
            return
        turn.recorded = True
        turn.done = True
        turn.confirmed.set()
        turn.metrics.error = message
        turn.metrics.t_audio_done = time.perf_counter()
        await self._emit(error_event(turn.id, message))
        self.recorder.add(turn.metrics)
        await self._emit(
            TurnEndEvent(turn_id=turn.id, t=time.perf_counter(), metrics=turn.metrics.breakdown())
        )

    async def _shutdown(self) -> None:
        for turn in self._turns:
            if not turn.done and not turn.recorded:
                try:
                    await self._cancel_turn(turn)
                except Exception:
                    pass
        leftover = [
            t.stt_task
            for t in self._turns
            if t.stt_task is not None and not t.stt_task.done()
        ]
        for task in leftover:
            task.cancel()
        if leftover:
            await asyncio.gather(*leftover, return_exceptions=True)

    # -- event emission -----------------------------------------------------
    async def _emit(self, ev: Event) -> None:
        cb = self.on_event
        if cb is None:
            return
        try:
            result = cb(ev)
            if inspect.isawaitable(result):
                await result
        except Exception:
            # A broken listener must never break the audio path.
            pass


def error_event(turn_id: int, message: str) -> ErrorEvent:
    return ErrorEvent(turn_id=turn_id, message=message)
