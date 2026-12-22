"""Pick providers from environment variables.

With no API keys set, VOZ runs fully offline with mock providers (the demo
server then uses a scripted conversation and plays tone audio). Set real keys
to go live:

  DEEPGRAM_API_KEY      streaming STT (and TTS if chosen) via Deepgram
  OPENAI_API_KEY        streaming LLM (any OpenAI-compatible endpoint)
  ELEVENLABS_API_KEY    streaming TTS
  CARTESIA_API_KEY      streaming TTS

Optional overrides: VOZ_STT (auto|deepgram|mock), VOZ_LLM (auto|openai|mock),
VOZ_TTS (auto|deepgram|elevenlabs|cartesia|mock), OPENAI_MODEL,
OPENAI_BASE_URL, DEEPGRAM_STT_MODEL, DEEPGRAM_TTS_MODEL, VOZ_STT_LANGUAGE,
DEEPGRAM_REGION (e.g. in -> api.in.deepgram.com), DEEPGRAM_BASE_URL,
ELEVENLABS_VOICE_ID, CARTESIA_VOICE_ID.
"""

from __future__ import annotations

import os
from pathlib import Path

from .config import PipelineConfig
from .providers.mock import MockLLM, MockSTT, MockTTS, ScriptUtterance

DEMO_SCRIPT: list[ScriptUtterance] = [
    ScriptUtterance("What's the weather in Mumbai today?", 1300),
    ScriptUtterance("Remind me to call mom at six.", 1150),
    ScriptUtterance("How do I make a cup of chai?", 1250),
    ScriptUtterance("Thanks, that's all for now.", 1000),
]

DEMO_REPLIES = {
    "What's the weather in Mumbai today?": (
        "It's 30 degrees and sunny in Mumbai right now. "
        "Light winds, so it should feel warm all afternoon."
    ),
    "Remind me to call mom at six.": (
        "Okay, I'll remind you to call mom at six this evening. Anything else?"
    ),
    "How do I make a cup of chai?": (
        "Boil water with tea leaves, sugar, and ginger. "
        "Add milk, simmer for two minutes, then strain it."
    ),
    "Thanks, that's all for now.": "You're welcome. Have a great day!",
}


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value else default


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE lines from the project root .env when it exists.

    Existing shell environment variables win, so manual overrides still work.
    """
    env_path = path or (Path(__file__).resolve().parent.parent / ".env")
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


def build_providers(cfg: PipelineConfig | None = None, *, force_mock: bool = False):
    """Return (stt, llm, tts) chosen from the environment (and .env)."""
    cfg = cfg or PipelineConfig()
    if not force_mock:
        load_dotenv()

    if force_mock:
        dg_key = openai_key = eleven_key = cartesia_key = None
    else:
        dg_key = _env("DEEPGRAM_API_KEY")
        openai_key = _env("OPENAI_API_KEY")
        eleven_key = _env("ELEVENLABS_API_KEY")
        cartesia_key = _env("CARTESIA_API_KEY")

    # --- STT ---
    stt_kind = "mock" if force_mock else (_env("VOZ_STT", "auto") or "auto").lower()
    if stt_kind == "auto":
        stt_kind = "deepgram" if dg_key else "mock"
    if stt_kind == "mock":
        stt = MockSTT(DEMO_SCRIPT)
    elif stt_kind == "deepgram":
        if not dg_key:
            raise RuntimeError("VOZ_STT=deepgram requires DEEPGRAM_API_KEY")
        from .providers.cloud import DeepgramSTT

        stt = DeepgramSTT(
            dg_key,
            model=_env("DEEPGRAM_STT_MODEL", "nova-3") or "nova-3",
            language=_env("VOZ_STT_LANGUAGE", "en-IN") or "en-IN",
            sample_rate=cfg.sample_rate,
            region=_env("DEEPGRAM_REGION"),
            base_url=_env("DEEPGRAM_BASE_URL"),
        )
    else:
        raise ValueError(f"unknown VOZ_STT={stt_kind!r}")

    # --- LLM ---
    llm_kind = "mock" if force_mock else (_env("VOZ_LLM", "auto") or "auto").lower()
    if llm_kind == "auto":
        llm_kind = "openai" if openai_key else "mock"
    if llm_kind == "mock":
        llm = MockLLM(DEMO_REPLIES)
    elif llm_kind == "openai":
        if not openai_key:
            raise RuntimeError("VOZ_LLM=openai requires OPENAI_API_KEY")
        from .providers.cloud import OpenAICompatLLM

        llm = OpenAICompatLLM(
            openai_key,
            model=_env("OPENAI_MODEL", "gpt-4o-mini") or "gpt-4o-mini",
            base_url=_env("OPENAI_BASE_URL", "https://api.openai.com/v1")
            or "https://api.openai.com/v1",
        )
    else:
        raise ValueError(f"unknown VOZ_LLM={llm_kind!r}")

    # --- TTS ---
    tts_kind = "mock" if force_mock else (_env("VOZ_TTS", "auto") or "auto").lower()
    if tts_kind == "auto":
        if dg_key:
            tts_kind = "deepgram"
        elif eleven_key:
            tts_kind = "elevenlabs"
        elif cartesia_key:
            tts_kind = "cartesia"
        else:
            tts_kind = "mock"
    if tts_kind == "mock":
        tts = MockTTS()
    elif tts_kind == "deepgram":
        if not dg_key:
            raise RuntimeError("VOZ_TTS=deepgram requires DEEPGRAM_API_KEY")
        from .providers.cloud import DeepgramTTS

        tts = DeepgramTTS(
            dg_key,
            model=_env("DEEPGRAM_TTS_MODEL", "aura-2-thalia-en") or "aura-2-thalia-en",
            sample_rate=cfg.sample_rate,
            region=_env("DEEPGRAM_REGION"),
            base_url=_env("DEEPGRAM_BASE_URL"),
        )
    elif tts_kind == "elevenlabs":
        if not eleven_key:
            raise RuntimeError("VOZ_TTS=elevenlabs requires ELEVENLABS_API_KEY")
        from .providers.cloud import ElevenLabsTTS

        tts = ElevenLabsTTS(
            eleven_key,
            voice_id=_env("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
            or "21m00Tcm4TlvDq8ikWAM",
            sample_rate=cfg.sample_rate,
        )
    elif tts_kind == "cartesia":
        if not cartesia_key:
            raise RuntimeError("VOZ_TTS=cartesia requires CARTESIA_API_KEY")
        from .providers.cloud import CartesiaTTS

        tts = CartesiaTTS(
            cartesia_key,
            voice_id=_env("CARTESIA_VOICE_ID", "a0e99841-438c-4a64-b679-ae501e7d6091")
            or "a0e99841-438c-4a64-b679-ae501e7d6091",
            sample_rate=cfg.sample_rate,
        )
    else:
        raise ValueError(f"unknown VOZ_TTS={tts_kind!r}")

    return stt, llm, tts


async def close_providers(providers) -> None:
    """Close persistent HTTP/WS clients held by providers (best effort)."""
    for p in providers:
        closer = getattr(p, "close", None)
        if closer is None:
            continue
        try:
            result = closer()
            if hasattr(result, "__await__"):
                await result
        except Exception:
            pass
