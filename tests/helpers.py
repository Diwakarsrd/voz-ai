"""Shared helpers for the VOZ tests."""

from __future__ import annotations

import asyncio
import math
import time

import numpy as np

from voz.timing import enable_high_resolution_timer
from voz.types import frame_bytes_for_ms

enable_high_resolution_timer()


def tone_pcm(
    duration_ms: float, sr: int = 16000, freq: float = 220.0, amp: float = 8000.0
) -> bytes:
    n = max(1, int(sr * duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float32) / sr
    return (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.int16).tobytes()


async def feed_pcm(
    pipeline,
    pcm: bytes,
    sr: int = 16000,
    frame_ms: int = 20,
    *,
    next_t: float | None = None,
) -> float:
    """Push PCM in real-time-paced frames (and pad the last frame)."""
    fb = frame_bytes_for_ms(frame_ms, sr)
    nxt = next_t if next_t is not None else time.perf_counter()
    for off in range(0, len(pcm), fb):
        frame = pcm[off : off + fb]
        if len(frame) < fb:
            frame = frame + b"\x00" * (fb - len(frame))
        pipeline.push_audio(frame)
        nxt += frame_ms / 1000.0
        delay = nxt - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
    return nxt


async def feed_silence_until(
    pipeline,
    event: asyncio.Event,
    sr: int = 16000,
    frame_ms: int = 20,
    *,
    timeout_s: float = 10.0,
    next_t: float | None = None,
) -> float:
    fb = frame_bytes_for_ms(frame_ms, sr)
    silent = bytes(fb)
    nxt = next_t if next_t is not None else time.perf_counter()
    deadline = time.perf_counter() + timeout_s
    while not event.is_set():
        if time.perf_counter() > deadline:
            raise TimeoutError("condition not met before timeout")
        pipeline.push_audio(silent)
        nxt += frame_ms / 1000.0
        delay = nxt - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
    return nxt


async def run_one_turn(
    pipeline, done_event: asyncio.Event, speech_ms: float = 500, *, timeout_s: float = 10.0
) -> None:
    tone = tone_pcm(speech_ms)
    nxt = await feed_pcm(pipeline, tone)
    await feed_silence_until(
        pipeline, done_event, timeout_s=timeout_s, next_t=max(nxt, time.perf_counter())
    )
