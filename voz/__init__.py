"""VOZ: a low-latency streaming voice AI pipeline.

Stages: VAD/endpointer -> streaming STT -> fast LLM -> clause-chunked streaming TTS.
Stages overlap, audio is played in order, and barge-in cancels the active turn.
"""

from .config import PipelineConfig, PRESETS, preset
from .metrics import LatencyRecorder
from .types import (
    AudioFrame,
    TurnMetrics,
    AudioOutEvent,
    AssistantDoneEvent,
    ErrorEvent,
    Event,
    InterruptedEvent,
    SpeechEndEvent,
    TextDeltaEvent,
    TranscriptEvent,
    TurnEndEvent,
    TurnStartEvent,
)

__all__ = [
    "PipelineConfig",
    "PRESETS",
    "preset",
    "LatencyRecorder",
    "AudioFrame",
    "TurnMetrics",
    "Event",
    "TurnStartEvent",
    "SpeechEndEvent",
    "TranscriptEvent",
    "TextDeltaEvent",
    "AudioOutEvent",
    "AssistantDoneEvent",
    "InterruptedEvent",
    "TurnEndEvent",
    "ErrorEvent",
]

__version__ = "0.1.0"
