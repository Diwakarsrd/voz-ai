from voz.metrics import LatencyRecorder
from voz.types import TurnMetrics


def _turn(i: int, ttfa_ms: float, *, interrupted=False, error=None, speculative=False, accepted=None):
    m = TurnMetrics(
        turn_id=i,
        t_speech_end=10.0,
        t_endpoint=10.28,
        t_transcript_final=10.39,
        t_llm_start=10.39,
        t_llm_first_token=10.45,
        t_first_chunk=10.46,
        t_tts_start=10.46,
        t_tts_first_byte=10.52,
        t_first_audio=10.0 + ttfa_ms / 1000.0,
        t_audio_done=13.0,
        interrupted=interrupted,
        error=error,
        speculative=speculative,
        speculative_accepted=accepted,
    )
    return m


def test_breakdown_properties():
    m = _turn(1, 350.0)
    b = m.breakdown()
    assert b["ttfa_ms"] == 350.0
    assert b["endpoint_wait_ms"] == 280.0
    assert b["stt_finalize_ms"] == 110.0
    assert b["llm_ttft_ms"] == 60.0
    assert b["tts_ttfb_ms"] == 60.0
    assert b["total_ms"] == 3000.0


def test_recorder_percentiles_and_filters():
    rec = LatencyRecorder()
    for i, v in enumerate([100.0, 200.0, 300.0, 400.0, 500.0]):
        rec.add(_turn(i + 1, v, speculative=True, accepted=(i < 4)))
    rec.add(_turn(6, 999.0, interrupted=True))
    rec.add(_turn(7, 999.0, error="boom"))
    s = rec.summary()
    assert s["turns_total"] == 7
    assert s["turns_completed"] == 5
    assert s["turns_interrupted"] == 1
    assert s["turns_error"] == 1
    assert s["ttfa_ms"]["n"] == 5
    assert s["ttfa_ms"]["p50"] == 300.0
    assert s["ttfa_ms"]["p95"] == 500.0
    assert s["ttfa_ms"]["mean"] == 300.0
    assert s["ttfa_ms"]["min"] == 100.0
    assert s["ttfa_ms"]["max"] == 500.0
    assert s["speculative"]["started"] == 5
    assert s["speculative"]["accepted"] == 4
    assert s["speculative"]["accept_rate"] == 0.8


def test_empty_summary():
    s = LatencyRecorder().summary()
    assert s["turns_completed"] == 0
    assert s["ttfa_ms"]["n"] == 0
    assert s["ttfa_ms"]["p50"] is None
