"""Protocols that STT, LLM and TTS providers must implement.

STT is per-utterance: the pipeline opens a session at speech start, streams
audio frames into it, calls ``finish()`` at the endpoint, and reads partial
and final results from ``events()``.

LLM and TTS are streaming async generators: the pipeline consumes the first
token / first audio bytes as soon as the provider yields them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Literal, Protocol, runtime_checkable

Message = dict[str, str]


@dataclass(slots=True)
class STTEvent:
    kind: Literal["partial", "final", "error"]
    text: str
    t: float = field(default_factory=time.perf_counter)


@runtime_checkable
class STTSession(Protocol):
    async def send_audio(self, pcm: bytes) -> None: ...
    async def finish(self) -> None: ...
    def events(self) -> AsyncIterator[STTEvent]: ...
    async def close(self) -> None: ...


@runtime_checkable
class STT(Protocol):
    async def open(self) -> STTSession: ...


@runtime_checkable
class LLM(Protocol):
    def stream(
        self, messages: list[Message], *, prompt_cache: bool = True
    ) -> AsyncIterator[str]: ...


@runtime_checkable
class TTS(Protocol):
    def stream(self, text: str, *, voice: str | None = None) -> AsyncIterator[bytes]: ...
