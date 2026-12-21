"""Raise the OS timer resolution for precise real-time audio scheduling.

On Windows the default sleep granularity is ~15.6 ms, which stretches 20 ms
audio frames. Requesting 1 ms ticks keeps frame pacing and latency numbers
accurate. No-op on other platforms.
"""

from __future__ import annotations

import ctypes
import sys

_active = False
_period = 1


def enable_high_resolution_timer(period_ms: int = 1) -> bool:
    global _active, _period
    if _active:
        return True
    _period = period_ms
    if sys.platform == "win32":
        try:
            ctypes.windll.winmm.timeBeginPeriod(period_ms)
        except Exception:
            return False
    _active = True
    return True


def disable_high_resolution_timer() -> None:
    global _active
    if not _active:
        return
    if sys.platform == "win32":
        try:
            ctypes.windll.winmm.timeEndPeriod(_period)
        except Exception:
            pass
    _active = False
