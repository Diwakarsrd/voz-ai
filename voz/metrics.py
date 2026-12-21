"""Latency aggregation for turns."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

from .types import TurnMetrics

_METRIC_KEYS = (
    "ttfa_ms",
    "endpoint_wait_ms",
    "stt_finalize_ms",
    "speech_to_final_ms",
    "llm_ttft_ms",
    "chunk_latency_ms",
    "tts_ttfb_ms",
    "total_ms",
)


def _stat(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "min": None, "max": None}
    s = sorted(values)

    def pct(p: float) -> float:
        idx = max(0, min(len(s) - 1, math.ceil(p / 100.0 * len(s)) - 1))
        return s[idx]

    return {
        "n": len(s),
        "mean": round(sum(s) / len(s), 3),
        "p50": round(pct(50), 3),
        "p95": round(pct(95), 3),
        "p99": round(pct(99), 3),
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
    }


class LatencyRecorder:
    def __init__(self) -> None:
        self.turns: list[TurnMetrics] = []

    def add(self, metrics: TurnMetrics) -> None:
        self.turns.append(metrics)

    def clear(self) -> None:
        self.turns.clear()

    def completed(self, include_interrupted: bool = False) -> list[TurnMetrics]:
        out = []
        for m in self.turns:
            if m.error is not None:
                continue
            if m.interrupted and not include_interrupted:
                continue
            if m.t_first_audio is None:
                continue
            out.append(m)
        return out

    def summary(self, include_interrupted: bool = False) -> dict[str, Any]:
        turns = self.completed(include_interrupted=include_interrupted)
        out: dict[str, Any] = {
            "turns_total": len(self.turns),
            "turns_completed": len(turns),
            "turns_interrupted": sum(1 for m in self.turns if m.interrupted),
            "turns_error": sum(1 for m in self.turns if m.error is not None),
        }
        spec = [m for m in self.turns if m.speculative]
        if spec:
            accepted = sum(1 for m in spec if m.speculative_accepted)
            out["speculative"] = {
                "started": len(spec),
                "accepted": accepted,
                "accept_rate": round(accepted / len(spec), 3),
            }
        for key in _METRIC_KEYS:
            vals: list[float] = []
            for m in turns:
                v = getattr(m, key)
                if v is not None:
                    vals.append(float(v))
            out[key] = _stat(vals)
        return out

    def to_json(self, path: str | Path | None = None) -> str:
        payload = {
            "summary": self.summary(),
            "turns": [m.breakdown() for m in self.turns],
        }
        text = json.dumps(payload, indent=2)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text
