"""Deterministic mock providers with realistic latency models.

Used by the tests and the offline benchmark. They model the parts we do not
control (network / GPU time) so the benchmark can measure the parts we do
control: orchestration, overlap, chunking, speculation and barge-in.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

from .base import STTEvent

_NORM_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _norm(text: str) -> str:
    return " ".join(_NORM_RE.sub(" ", text.lower()).split())


@dataclass
class ScriptUtterance:
    text: str
    speech_ms: int = 0  # 0 = derive from text length


# ---------------------------------------------------------------------------
# STT
# ---------------------------------------------------------------------------


class MockSTT:
    """Scripted streaming STT.

    Each ``open()`` takes the next utterance from ``script`` (cycling). While
    voiced audio arrives, partial transcripts grow at fixed fractions of the
    expected speech duration. The final transcript arrives ``finalize_ms``
    after ``finish()``.
    """

    def __init__(
        self,
        script: Sequence[str | ScriptUtterance],
        *,
        finalize_ms: float = 110.0,
        partial_fractions: Sequence[float] = (0.35, 0.6, 0.8),
        partial_word_fractions: Sequence[float] = (0.4, 0.7, 1.0),
        chars_per_sec: float = 15.0,
    ) -> None:
        self.script: list[ScriptUtterance] = []
        for item in script:
            if isinstance(item, ScriptUtterance):
                speech_ms = item.speech_ms or max(500, int(len(item.text) / chars_per_sec * 1000))
                self.script.append(ScriptUtterance(item.text, speech_ms))
            else:
                max(500, int(len(item) / chars_per_sec * 1000))
                self.script.append(
                    ScriptUtterance(item, max(500, int(len(item) / chars_per_sec * 1000)))
                )
        if not self.script:
            self.script = [ScriptUtterance("hello", 500)]
        self.finalize_ms = finalize_ms
        self.partial_fractions = tuple(partial_fractions)
        self.partial_word_fractions = tuple(partial_word_fractions)
        self._idx = 0
        self.opened = 0

    async def open(self) -> "_MockSTTSession":
        item = self.script[self._idx % len(self.script)]
        self._idx += 1
        self.opened += 1
        return _MockSTTSession(
            item,
            finalize_ms=self.finalize_ms,
            partial_fractions=self.partial_fractions,
            partial_word_fractions=self.partial_word_fractions,
        )


class _MockSTTSession:
    def __init__(
        self,
        item: ScriptUtterance,
        *,
        finalize_ms: float,
        partial_fractions: Sequence[float],
        partial_word_fractions: Sequence[float],
    ) -> None:
        self.text = item.text
        self.speech_ms = float(item.speech_ms)
        self.finalize_ms = finalize_ms
        self.partial_fractions = partial_fractions
        self.partial_word_fractions = partial_word_fractions
        self.q: asyncio.Queue[STTEvent | None] = asyncio.Queue()
        self.voiced_ms = 0.0
        self.next_partial = 0
        self.last_text = ""
        self.finishing = False
        self.closed = False
        self._finish_lock = asyncio.Lock()

    async def send_audio(self, pcm: bytes) -> None:
        if self.finishing or self.closed or not pcm:
            return
        a = np.frombuffer(pcm, dtype=np.int16)
        if a.size == 0:
            return
        rms = float(np.sqrt(np.mean(a.astype(np.float32) ** 2)))
        if rms < 1000.0:
            return  # ignore silence / pre-roll noise
        self.voiced_ms += a.size / 16000.0 * 1000.0
        total = max(1.0, self.speech_ms)
        words = self.text.split()
        while self.next_partial < len(self.partial_fractions):
            frac = self.partial_fractions[self.next_partial]
            if self.voiced_ms / total + 1e-9 < frac:
                break
            wfrac = self.partial_word_fractions[self.next_partial]
            k = max(1, min(len(words), math.ceil(len(words) * wfrac)))
            text = " ".join(words[:k])
            self.next_partial += 1
            if text != self.last_text:
                self.last_text = text
                self.q.put_nowait(STTEvent("partial", text, time.perf_counter()))

    async def finish(self) -> None:
        async with self._finish_lock:
            if self.finishing or self.closed:
                return
            self.finishing = True
        await asyncio.sleep(self.finalize_ms / 1000.0)
        if not self.closed:
            self.q.put_nowait(STTEvent("final", self.text, time.perf_counter()))
            self.q.put_nowait(None)

    async def events(self):
        while True:
            ev = await self.q.get()
            if ev is None:
                break
            yield ev

    async def close(self) -> None:
        self.closed = True
        self.q.put_nowait(None)


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------


class MockLLM:
    """Streams a scripted reply token by token with modeled TTFT."""

    def __init__(
        self,
        replies: dict[str, str] | Callable[[str], str] | None = None,
        *,
        ttft_ms: float = 160.0,
        cache_ttft_ms: float = 100.0,
        token_ms: float = 16.0,
        default_reply: str = "Sure, I can help with that. What would you like to know?",
    ) -> None:
        self.replies = replies
        self.ttft_ms = ttft_ms
        self.cache_ttft_ms = cache_ttft_ms
        self.token_ms = token_ms
        self.default_reply = default_reply
        self.calls = 0
        self.cancelled_calls = 0
        self.last_prompt = ""

    def _reply_for(self, user_text: str) -> str:
        if callable(self.replies):
            return self.replies(user_text)
        if not self.replies:
            return self.default_reply
        norm = _norm(user_text)
        best: tuple[int, str] | None = None
        for q, a in self.replies.items():
            nq = _norm(q)
            if norm == nq:
                return a
            if nq.startswith(norm) or norm.startswith(nq):
                if best is None or len(nq) > best[0]:
                    best = (len(nq), a)
        return best[1] if best else self.default_reply

    async def stream(self, messages, *, prompt_cache: bool = True):
        self.calls += 1
        user = messages[-1]["content"] if messages else ""
        self.last_prompt = user
        reply = self._reply_for(user)
        ttft = self.cache_ttft_ms if prompt_cache else self.ttft_ms
        try:
            await asyncio.sleep(ttft / 1000.0)
        except asyncio.CancelledError:
            self.cancelled_calls += 1
            raise
        tokens = re.findall(r"\S+\s*|\s+", reply)
        try:
            for i, tok in enumerate(tokens):
                if i:
                    await asyncio.sleep(self.token_ms / 1000.0)
                yield tok
        except asyncio.CancelledError:
            self.cancelled_calls += 1
            raise


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------


def tone_pcm(
    duration_ms: float,
    sample_rate: int = 16000,
    freq: float = 330.0,
    amp: float = 0.12,
) -> bytes:
    """Audible low-volume tone with the requested duration as PCM16 mono."""
    n = max(1, int(sample_rate * duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float32) / sample_rate
    return (amp * 32767.0 * np.sin(2.0 * math.pi * freq * t)).astype(np.int16).tobytes()


class MockTTS:
    """Streaming TTS model: fixed TTFB, then audio faster than real time."""

    def __init__(
        self,
        *,
        ttfb_ms: float = 130.0,
        chars_per_sec: float = 16.0,
        rtf: float = 0.15,
        piece_ms: float = 80.0,
        sample_rate: int = 16000,
        freq: float = 330.0,
    ) -> None:
        self.ttfb_ms = ttfb_ms
        self.chars_per_sec = chars_per_sec
        self.rtf = rtf
        self.piece_ms = piece_ms
        self.sample_rate = sample_rate
        self.freq = freq
        self.calls = 0
        self.cancelled_calls = 0

    async def stream(self, text: str, *, voice: str | None = None):
        self.calls += 1
        audio_ms = max(80.0, len(text) / self.chars_per_sec * 1000.0)
        try:
            await asyncio.sleep(self.ttfb_ms / 1000.0)
            while audio_ms > 0:
                piece = min(self.piece_ms, audio_ms)
                audio_ms -= piece
                yield tone_pcm(piece, self.sample_rate, self.freq)
                if audio_ms > 0 and self.rtf > 0:
                    await asyncio.sleep(piece * self.rtf / 1000.0)
        except asyncio.CancelledError:
            self.cancelled_calls += 1
            raise
