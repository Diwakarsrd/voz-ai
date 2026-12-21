"""Lightweight energy-based voice activity detector and endpointer.

Fast, dependency-light, and good enough for clean speech. The pipeline only
depends on ``feed(frame) -> list[VADEvent]``, so a neural VAD (Silero) can be
dropped in by implementing the same method.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .config import PipelineConfig
from .types import AudioFrame, FRAME_MS


@dataclass(slots=True)
class VADEvent:
    kind: Literal["speech_start", "speech_end"]
    t: float                              # processing time of the triggering frame
    pre_roll: bytes = b""                 # on start: pre-roll + onset audio
    utterance: bytes = b""                # on end: full utterance audio
    speech_end_t: float = 0.0             # on end: true end of the last voiced frame


class EnergyVAD:
    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.noise_db = cfg.vad_noise_floor_db
        self.in_speech = False
        self._onset_ms = 0.0
        self._silence_ms = 0.0
        self._last_voiced_end = 0.0
        self._utterance: list[bytes] = []
        pr_frames = max(1, int(math.ceil(cfg.vad_pre_roll_ms / FRAME_MS)) + 1)
        self._pre_roll: deque[bytes] = deque(maxlen=pr_frames)
        self._calib: list[float] = []
        self._calibrated = False
        self._calib_frames = 5  # 100 ms of audio

    def reset(self) -> None:
        self.in_speech = False
        self._onset_ms = 0.0
        self._silence_ms = 0.0
        self._last_voiced_end = 0.0
        self._utterance = []
        self._pre_roll.clear()

    @staticmethod
    def _db(pcm: bytes) -> float:
        if not pcm:
            return -120.0
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(x * x)))
        return 20.0 * math.log10(rms + 1e-9)

    def feed(self, frame: AudioFrame) -> list[VADEvent]:
        cfg = self.cfg
        events: list[VADEvent] = []
        dur_ms = frame.duration_ms
        db = self._db(frame.pcm)

        # Initial calibration: take the median of the first ~100 ms as the
        # noise floor, clamped so loud audio at start-up cannot hide speech.
        if not self._calibrated:
            self._calib.append(db)
            self._pre_roll.append(frame.pcm)
            if len(self._calib) >= self._calib_frames:
                median = float(np.median(self._calib))
                self.noise_db = max(-70.0, min(median, -30.0))
                self._calibrated = True
            return events

        threshold = max(self.noise_db + cfg.vad_energy_margin_db, cfg.vad_absolute_floor_db)
        voiced = db > threshold

        if not self.in_speech:
            if not voiced:
                self.noise_db = max(-70.0, min(-25.0, 0.92 * self.noise_db + 0.08 * db))
            self._pre_roll.append(frame.pcm)
            if voiced:
                self._onset_ms += dur_ms
                if self._onset_ms >= cfg.vad_onset_ms:
                    self.in_speech = True
                    self._utterance = list(self._pre_roll)
                    self._silence_ms = 0.0
                    self._last_voiced_end = frame.t + dur_ms / 1000.0
                    events.append(
                        VADEvent(
                            "speech_start",
                            frame.t,
                            pre_roll=b"".join(self._utterance),
                        )
                    )
                    self._pre_roll.clear()
            else:
                self._onset_ms = 0.0
            return events

        # in speech (including trailing silence)
        self._utterance.append(frame.pcm)
        if voiced:
            self._silence_ms = 0.0
            self._last_voiced_end = frame.t + dur_ms / 1000.0
        else:
            self._silence_ms += dur_ms
            if self._silence_ms >= cfg.vad_min_silence_ms:
                utterance = b"".join(self._utterance)
                end_t = frame.t + dur_ms / 1000.0
                events.append(
                    VADEvent(
                        "speech_end",
                        end_t,
                        utterance=utterance,
                        speech_end_t=self._last_voiced_end,
                    )
                )
                self.in_speech = False
                self._utterance = []
                self._onset_ms = 0.0
                self._silence_ms = 0.0
        return events
