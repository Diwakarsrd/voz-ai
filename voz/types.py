"""Core data types: audio frames, pipeline events, and per-turn metrics."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
FRAME_MS = 20
BYTES_PER_SAMPLE = 2


def frame_bytes_for_ms(ms: float, sample_rate: int = SAMPLE_RATE) -> int:
    """Number of PCM16 mono bytes for ``ms`` milliseconds."""
    return int(round(sample_rate * ms / 1000.0)) * BYTES_PER_SAMPLE


@dataclass(slots=True)
class AudioFrame:
    """One frame of PCM16 little-endian mono audio."""

    pcm: bytes
    sample_rate: int = SAMPLE_RATE
    t: float = field(default_factory=time.perf_counter)

    @property
    def duration_ms(self) -> float:
        samples = len(self.pcm) / BYTES_PER_SAMPLE
        return samples / self.sample_rate * 1000.0


def pcm_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


# ---------------------------------------------------------------------------
# Events emitted by the pipeline
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Event:
    type: str = "event"
    t: float = field(default_factory=time.perf_counter)


@dataclass(slots=True)
class TurnStartEvent(Event):
    type: str = "turn_start"
    turn_id: int = 0


@dataclass(slots=True)
class SpeechEndEvent(Event):
    type: str = "speech_end"
    turn_id: int = 0
    speech_end_t: float = 0.0


@dataclass(slots=True)
class TranscriptEvent(Event):
    type: str = "transcript"
    turn_id: int = 0
    kind: str = "partial"  # "partial" | "final"
    text: str = ""


@dataclass(slots=True)
class TextDeltaEvent(Event):
    type: str = "text_delta"
    turn_id: int = 0
    text: str = ""


@dataclass(slots=True)
class AudioOutEvent(Event):
    type: str = "audio"
    turn_id: int = 0
    pcm: bytes = b""


@dataclass(slots=True)
class AssistantDoneEvent(Event):
    type: str = "assistant_done"
    turn_id: int = 0
    text: str = ""


@dataclass(slots=True)
class InterruptedEvent(Event):
    type: str = "interrupted"
    turn_id: int = 0


@dataclass(slots=True)
class TurnEndEvent(Event):
    type: str = "turn_end"
    turn_id: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ErrorEvent(Event):
    type: str = "error"
    turn_id: int = 0
    message: str = ""


def event_to_dict(ev: Event) -> dict[str, Any]:
    """JSON-safe dict for an event (PCM payload is dropped)."""
    out: dict[str, Any] = {}
    for f in fields(ev):
        if f.name == "pcm":
            continue
        out[f.name] = getattr(ev, f.name)
    return out


# ---------------------------------------------------------------------------
# Per-turn latency metrics (all units in seconds internally; *_ms properties)
# ---------------------------------------------------------------------------


@dataclass
class TurnMetrics:
    turn_id: int = 0
    t_speech_start: float | None = None
    t_speech_end: float | None = None      # true end of user speech (last voiced frame)
    t_endpoint: float | None = None        # when VAD decided the turn ended
    t_transcript_final: float | None = None
    t_llm_start: float | None = None
    t_llm_first_token: float | None = None
    t_first_chunk: float | None = None     # first speakable chunk emitted
    t_tts_start: float | None = None       # first TTS request started
    t_tts_first_byte: float | None = None  # first audio bytes received from TTS
    t_first_audio: float | None = None     # first audio bytes emitted to transport
    t_audio_done: float | None = None
    speculative: bool = False
    speculative_accepted: bool | None = None
    interrupted: bool = False
    prompt: str = ""
    reply: str = ""
    error: str | None = None

    @staticmethod
    def _delta(a: float | None, b: float | None) -> float | None:
        if a is None or b is None:
            return None
        return round((a - b) * 1000.0, 3)

    @property
    def endpoint_wait_ms(self) -> float | None:
        return self._delta(self.t_endpoint, self.t_speech_end)

    @property
    def speech_to_final_ms(self) -> float | None:
        return self._delta(self.t_transcript_final, self.t_speech_end)

    @property
    def stt_finalize_ms(self) -> float | None:
        return self._delta(self.t_transcript_final, self.t_endpoint)

    @property
    def llm_ttft_ms(self) -> float | None:
        return self._delta(self.t_llm_first_token, self.t_llm_start)

    @property
    def chunk_latency_ms(self) -> float | None:
        return self._delta(self.t_first_chunk, self.t_llm_start)

    @property
    def tts_ttfb_ms(self) -> float | None:
        return self._delta(self.t_tts_first_byte, self.t_tts_start)

    @property
    def ttfa_ms(self) -> float | None:
        """Time from end of user speech to first assistant audio."""
        return self._delta(self.t_first_audio, self.t_speech_end)

    @property
    def total_ms(self) -> float | None:
        return self._delta(self.t_audio_done, self.t_speech_end)

    def breakdown(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "ttfa_ms": self.ttfa_ms,
            "endpoint_wait_ms": self.endpoint_wait_ms,
            "stt_finalize_ms": self.stt_finalize_ms,
            "speech_to_final_ms": self.speech_to_final_ms,
            "llm_ttft_ms": self.llm_ttft_ms,
            "chunk_latency_ms": self.chunk_latency_ms,
            "tts_ttfb_ms": self.tts_ttfb_ms,
            "total_ms": self.total_ms,
            "speculative": self.speculative,
            "speculative_accepted": self.speculative_accepted,
            "interrupted": self.interrupted,
            "prompt": self.prompt,
            "reply": self.reply,
            "error": self.error,
        }
