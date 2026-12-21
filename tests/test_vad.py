from voz.config import PipelineConfig
from voz.types import AudioFrame
from voz.vad import EnergyVAD

SR = 16000
FRAME_BYTES = 640  # 20 ms


def _tone_frame(amp=8000.0, freq=220.0):
    import math

    import numpy as np

    n = 320
    t = np.arange(n, dtype=np.float32) / SR
    return (amp * np.sin(2 * math.pi * freq * t)).astype(np.int16).tobytes()


def _noise_frame(amp=300.0, freq=440.0):
    return _tone_frame(amp, freq)


def test_speech_start_and_end():
    cfg = PipelineConfig()
    vad = EnergyVAD(cfg)
    t = 100.0
    events = []
    silence = bytes(FRAME_BYTES)
    for _ in range(5):  # 100 ms calibration silence
        events += vad.feed(AudioFrame(silence, t=t))
        t += 0.02
    assert events == []

    tone = _tone_frame()
    tone_start = t
    for _ in range(15):  # 300 ms of tone
        events += vad.feed(AudioFrame(tone, t=t))
        t += 0.02
    last_voiced_end = t
    starts = [e for e in events if e.kind == "speech_start"]
    assert len(starts) == 1
    assert vad.in_speech is True
    assert len(starts[0].pre_roll) > 0
    assert starts[0].t >= tone_start

    end_events = []
    for _ in range(16):  # 320 ms silence -> endpoint after 280 ms
        end_events += vad.feed(AudioFrame(silence, t=t))
        t += 0.02
    ends = [e for e in end_events if e.kind == "speech_end"]
    assert len(ends) == 1
    ev = ends[0]
    assert abs(ev.speech_end_t - last_voiced_end) < 1e-6
    assert len(ev.utterance) >= 15 * FRAME_BYTES  # all speech frames captured
    assert vad.in_speech is False


def test_silence_produces_no_events():
    vad = EnergyVAD(PipelineConfig())
    t = 0.0
    for _ in range(40):
        assert vad.feed(AudioFrame(bytes(FRAME_BYTES), t=t)) == []
        t += 0.02


def test_short_blip_is_not_speech():
    vad = EnergyVAD(PipelineConfig())
    t = 0.0
    events = []
    for _ in range(5):
        events += vad.feed(AudioFrame(bytes(FRAME_BYTES), t=t))
        t += 0.02
    for _ in range(2):  # 40 ms < 60 ms onset
        events += vad.feed(AudioFrame(_tone_frame(), t=t))
        t += 0.02
    for _ in range(30):
        events += vad.feed(AudioFrame(bytes(FRAME_BYTES), t=t))
        t += 0.02
    assert [e for e in events if e.kind == "speech_start"] == []
    assert vad.in_speech is False


def test_detects_speech_over_background_noise():
    vad = EnergyVAD(PipelineConfig())
    t = 0.0
    events = []
    noise = _noise_frame()
    silence = bytes(FRAME_BYTES)
    for _ in range(5):  # calibrate on background noise
        events += vad.feed(AudioFrame(noise, t=t))
        t += 0.02
    for _ in range(15):  # background noise only: must not trigger
        events += vad.feed(AudioFrame(noise, t=t))
        t += 0.02
    assert events == []
    for _ in range(10):  # speech over the noise
        events += vad.feed(AudioFrame(_tone_frame(), t=t))
        t += 0.02
    assert any(e.kind == "speech_start" for e in events)
    end_events = []
    for _ in range(16):
        end_events += vad.feed(AudioFrame(silence, t=t))
        t += 0.02
    assert any(e.kind == "speech_end" for e in end_events)


def test_new_speech_after_endpoint_is_detected():
    vad = EnergyVAD(PipelineConfig())
    t = 0.0
    silence = bytes(FRAME_BYTES)
    tone = _tone_frame()

    def run(kind: str, frames: int, events: list):
        nonlocal t
        pcm = tone if kind == "tone" else silence
        for _ in range(frames):
            events.extend(vad.feed(AudioFrame(pcm, t=t)))
            t += 0.02

    events: list = []
    run("silence", 5, events)
    run("tone", 10, events)
    run("silence", 18, events)
    assert sum(1 for e in events if e.kind == "speech_end") == 1
    events2: list = []
    run("tone", 10, events2)
    assert sum(1 for e in events2 if e.kind == "speech_start") == 1
