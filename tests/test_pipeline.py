import asyncio
import time

from tests.helpers import feed_pcm, feed_silence_until, run_one_turn, tone_pcm
from voz.config import preset
from voz.pipeline import VoicePipeline
from voz.providers.base import STTEvent
from voz.providers.mock import MockLLM, MockSTT, MockTTS, ScriptUtterance


# ---------------------------------------------------------------------------
# Basic turn, speculative acceptance, audio gating
# ---------------------------------------------------------------------------


def test_basic_turn_speculative_accept():
    asyncio.run(_basic_turn_speculative_accept())


async def _basic_turn_speculative_accept():
    cfg = preset("ultra")
    reply = "I'm doing great, thanks. How can I help you today?"
    stt = MockSTT([ScriptUtterance("Hello, how are you today?", 500)], finalize_ms=25)
    llm = MockLLM({"Hello, how are you today?": reply}, ttft_ms=50, cache_ttft_ms=20, token_ms=1)
    tts = MockTTS(ttfb_ms=30, chars_per_sec=80, rtf=0.1)
    events: list = []
    done = asyncio.Event()

    def on_event(ev):
        events.append(ev)
        if ev.type == "turn_end":
            done.set()

    p = VoicePipeline(cfg, stt=stt, llm=llm, tts=tts, on_event=on_event)
    await p.start()
    try:
        await run_one_turn(p, done, speech_ms=500)
    finally:
        await p.close()

    types = [e.type for e in events]
    assert "turn_start" in types
    assert "speech_end" in types
    assert "assistant_done" in types
    assert "turn_end" in types
    finals = [e for e in events if e.type == "transcript" and e.kind == "final"]
    assert len(finals) == 1 and finals[0].text == "Hello, how are you today?"
    audio = [e for e in events if e.type == "audio"]
    assert audio and all(len(a.pcm) > 0 for a in audio)
    assert all(a.turn_id == 1 for a in audio)

    first_audio_idx = types.index("audio")
    final_idx = next(
        i for i, e in enumerate(events) if e.type == "transcript" and e.kind == "final"
    )
    assert first_audio_idx > final_idx, "audio must not play before the final transcript is confirmed"

    assert len(p.recorder.turns) == 1
    m = p.recorder.turns[0]
    assert m.reply == reply
    assert m.speculative is True
    assert m.speculative_accepted is True
    assert m.interrupted is False
    assert m.error is None
    assert m.ttfa_ms is not None and 150 <= m.ttfa_ms <= 600, m.breakdown()
    # every reply token was streamed
    text = "".join(e.text for e in events if e.type == "text_delta")
    assert text == reply


# ---------------------------------------------------------------------------
# Strategy comparison: speculative overlap saves real latency
# ---------------------------------------------------------------------------


async def _measure_strategy(name: str):
    cfg = preset(name)
    reply = "I'm doing great, thanks. How can I help you today?"
    script = [ScriptUtterance("Hello, how are you today?", 500)]
    stt = MockSTT(script, finalize_ms=40)
    llm = MockLLM({"Hello, how are you today?": reply}, ttft_ms=70, cache_ttft_ms=30, token_ms=2)
    tts = MockTTS(ttfb_ms=45, chars_per_sec=80, rtf=0.1)
    events: list = []
    done = asyncio.Event()

    def on_event(ev):
        events.append(ev)
        if ev.type == "turn_end":
            done.set()

    p = VoicePipeline(cfg, stt=stt, llm=llm, tts=tts, on_event=on_event)
    await p.start()
    try:
        await run_one_turn(p, done, speech_ms=500)
    finally:
        await p.close()
    return p.recorder.turns[0], events


def test_speculation_beats_streaming_latency():
    asyncio.run(_compare_speculation())


async def _compare_speculation():
    streaming, _ = await _measure_strategy("streaming")
    ultra, ultra_events = await _measure_strategy("ultra")
    assert streaming.speculative is False
    assert ultra.speculative is True
    assert ultra.speculative_accepted is True
    assert streaming.ttfa_ms is not None and ultra.ttfa_ms is not None
    # ultra hides STT finalize + LLM TTFT + first chunk + TTS TTFB behind the turn end
    assert ultra.ttfa_ms < streaming.ttfa_ms - 40, (ultra.breakdown(), streaming.breakdown())
    assert ultra.ttfa_ms <= 550, ultra.breakdown()


# ---------------------------------------------------------------------------
# Speculative mismatch must not speak the wrong answer
# ---------------------------------------------------------------------------


class _FakeSession:
    def __init__(self, partial: str, final_text: str):
        self.q: asyncio.Queue = asyncio.Queue()
        self._finish = asyncio.Event()
        self._partial = partial
        self._final = final_text
        self._closed = False
        self._task = asyncio.create_task(self._run())

    async def _run(self):
        if self._partial:
            await asyncio.sleep(0.02)
            if not self._closed:
                self.q.put_nowait(STTEvent("partial", self._partial, time.perf_counter()))
        await self._finish.wait()
        await asyncio.sleep(0.02)
        if not self._closed:
            self.q.put_nowait(STTEvent("final", self._final, time.perf_counter()))
            self.q.put_nowait(None)

    async def send_audio(self, pcm: bytes) -> None:
        pass

    async def finish(self) -> None:
        self._finish.set()

    async def events(self):
        while True:
            ev = await self.q.get()
            if ev is None:
                break
            yield ev

    async def close(self) -> None:
        self._closed = True
        self._task.cancel()
        self.q.put_nowait(None)
        await asyncio.gather(self._task, return_exceptions=True)


class _FakeSTT:
    def __init__(self, partial: str, final_text: str):
        self.partial = partial
        self.final_text = final_text

    async def open(self):
        return _FakeSession(self.partial, self.final_text)


def test_speculative_mismatch_restarts_with_final_text():
    asyncio.run(_mismatch())


async def _mismatch():
    cfg = preset("ultra")
    wrong_reply = (
        "I need a little more detail before I can answer that question properly, so please tell me more."
    )
    right_reply = "Paris is the capital of France."

    def replies(user: str) -> str:
        return right_reply if "paris" in user.lower() else wrong_reply

    stt = _FakeSTT("Tell me about,", "Tell me about Paris")
    llm = MockLLM(replies, ttft_ms=20, cache_ttft_ms=10, token_ms=40)
    tts = MockTTS(ttfb_ms=15, chars_per_sec=80, rtf=0.02)
    events: list = []
    done = asyncio.Event()

    def on_event(ev):
        events.append(ev)
        if ev.type == "turn_end":
            done.set()

    p = VoicePipeline(cfg, stt=stt, llm=llm, tts=tts, on_event=on_event)
    await p.start()
    try:
        await run_one_turn(p, done, speech_ms=400, timeout_s=8.0)
    finally:
        await p.close()

    m = p.recorder.turns[0]
    assert m.speculative is True
    assert m.speculative_accepted is False
    assert m.reply == right_reply
    assert m.error is None

    finals = [e for e in events if e.type == "transcript" and e.kind == "final"]
    assert finals and finals[0].text == "Tell me about Paris"
    audio = [e for e in events if e.type == "audio"]
    assert audio
    assert events.index(audio[0]) > events.index(finals[0])
    # the wrong speculative reply was never spoken
    spoken = "".join(e.text for e in events if e.type == "text_delta")
    assert right_reply in spoken
    assert not any(turn.reply == wrong_reply for turn in p.recorder.turns)


# ---------------------------------------------------------------------------
# Barge-in
# ---------------------------------------------------------------------------


def test_barge_in_cancels_and_recovers():
    asyncio.run(_barge_in())


async def _barge_in():
    cfg = preset("ultra")
    turns = [
        ScriptUtterance("Turn one question please.", 450),
        ScriptUtterance("Turn two question please.", 450),
    ]
    replies = {
        "Turn one question please.": (
            "This is the first reply and it keeps going long enough that the user can interrupt it "
            "in the middle. There are many more words after this point."
        ),
        "Turn two question please.": "Second reply is here. Done.",
    }
    stt = MockSTT(turns, finalize_ms=20)
    llm = MockLLM(replies, ttft_ms=20, cache_ttft_ms=10, token_ms=8)
    tts = MockTTS(ttfb_ms=20, chars_per_sec=30, rtf=0.6)
    events: list = []
    first_audio = asyncio.Event()
    done2 = asyncio.Event()

    def on_event(ev):
        events.append(ev)
        if ev.type == "audio" and ev.turn_id == 1:
            first_audio.set()
        if ev.type == "turn_end" and ev.turn_id == 2:
            done2.set()

    p = VoicePipeline(cfg, stt=stt, llm=llm, tts=tts, on_event=on_event)
    await p.start()
    try:
        nxt = await feed_pcm(p, tone_pcm(450))
        # keep sending silence until the assistant starts speaking
        nxt = await feed_silence_until(p, first_audio, timeout_s=6.0, next_t=nxt)
        # the user barges in right away
        nxt = await feed_pcm(p, tone_pcm(450), next_t=nxt)
        await feed_silence_until(p, done2, timeout_s=8.0, next_t=nxt)
    finally:
        await p.close()

    interrupted = [e for e in events if e.type == "interrupted"]
    assert len(interrupted) == 1 and interrupted[0].turn_id == 1
    idx_int = events.index(interrupted[0])
    assert not any(
        e.type == "audio" and e.turn_id == 1 for e in events[idx_int + 1 :]
    ), "stale audio was emitted after barge-in"

    done_events = [e for e in events if e.type == "assistant_done"]
    assert any(e.turn_id == 2 and e.text == replies["Turn two question please."] for e in done_events)

    by_id = {m.turn_id: m for m in p.recorder.turns}
    assert set(by_id) == {1, 2}
    assert by_id[1].interrupted is True
    assert by_id[1].t_first_audio is not None  # the user really interrupted audio
    assert by_id[2].interrupted is False
    assert by_id[2].reply == replies["Turn two question please."]


# ---------------------------------------------------------------------------
# Orchestration overhead with instant providers
# ---------------------------------------------------------------------------


def test_orchestration_overhead_is_tiny():
    asyncio.run(_overhead())


async def _overhead():
    cfg = preset("ultra").replace(vad_min_silence_ms=140)
    reply = "Okay, here is a short answer. It streams right away."
    prompt = "Give me the quick answer please."
    stt = MockSTT([ScriptUtterance(prompt, 350)], finalize_ms=0)
    llm = MockLLM({prompt: reply}, ttft_ms=0, cache_ttft_ms=0, token_ms=0)
    tts = MockTTS(ttfb_ms=0, chars_per_sec=80, rtf=0.0)
    done = asyncio.Event()

    def on_event(ev):
        if ev.type == "turn_end":
            done.set()

    p = VoicePipeline(cfg, stt=stt, llm=llm, tts=tts, on_event=on_event)
    await p.start()
    try:
        await run_one_turn(p, done, speech_ms=350)
    finally:
        await p.close()

    m = p.recorder.turns[0]
    assert m.speculative and m.speculative_accepted
    overhead = m.ttfa_ms - (m.endpoint_wait_ms or 0.0) - (m.stt_finalize_ms or 0.0)
    assert overhead < 60.0, m.breakdown()


# ---------------------------------------------------------------------------
# Silence and multi-turn history
# ---------------------------------------------------------------------------


def test_silence_creates_no_turn():
    asyncio.run(_silence_only())


async def _silence_only():
    cfg = preset("ultra")
    stt = MockSTT(["never used"], finalize_ms=5)
    llm = MockLLM()
    tts = MockTTS(ttfb_ms=5, chars_per_sec=80, rtf=0.0)
    events: list = []
    p = VoicePipeline(cfg, stt=stt, llm=llm, tts=tts, on_event=events.append)
    await p.start()
    try:
        await feed_pcm(p, bytes(16000 * 2 // 2))  # 0.5 s silence (all zero bytes)
        await asyncio.sleep(0.1)
    finally:
        await p.close()
    assert events == []
    assert p.recorder.turns == []
    assert stt.opened == 0


def test_history_is_passed_to_next_turn():
    asyncio.run(_history())


async def _history():
    cfg = preset("ultra")
    turns = [
        ScriptUtterance("First question here.", 350),
        ScriptUtterance("Second question here.", 350),
    ]
    replies = {"First question here.": "First answer is short.", "Second question here.": "Second answer is short."}

    seen_prompts: list[list[dict]] = []

    class RecordingLLM(MockLLM):
        async def stream(self, messages, *, prompt_cache=True):
            seen_prompts.append([dict(m) for m in messages])
            async for tok in super().stream(messages, prompt_cache=prompt_cache):
                yield tok

    stt = MockSTT(turns, finalize_ms=10)
    llm = RecordingLLM(replies, ttft_ms=10, cache_ttft_ms=5, token_ms=1)
    tts = MockTTS(ttfb_ms=10, chars_per_sec=80, rtf=0.0)
    done = {1: asyncio.Event(), 2: asyncio.Event()}
    ids: list[int] = []

    def on_event(ev):
        if ev.type == "turn_start":
            ids.append(ev.turn_id)
        if ev.type == "turn_end" and ev.turn_id in done:
            done[ev.turn_id].set()

    p = VoicePipeline(cfg, stt=stt, llm=llm, tts=tts, on_event=on_event)
    await p.start()
    try:
        for i in (1, 2):
            tone = tone_pcm(350)
            nxt = await feed_pcm(p, tone)
            await feed_silence_until(p, done[i], timeout_s=6.0, next_t=nxt)
            await asyncio.sleep(0.1)
    finally:
        await p.close()

    assert len(seen_prompts) >= 2
    last = seen_prompts[-1]
    assert last[0]["role"] == "system"
    assert last[-1] == {"role": "user", "content": "Second question here."}
    roles = [m["role"] for m in last]
    assert "assistant" in roles
    assert any(m["content"] == "First question here." for m in last)
    assert p.history[-1]["content"] == "Second answer is short."
