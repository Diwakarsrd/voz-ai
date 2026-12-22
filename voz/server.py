"""FastAPI WebSocket server for the VOZ pipeline.

Client -> server: binary PCM16 mono 16 kHz frames (20 ms = 640 bytes), and
JSON control messages: {"type": "interrupt"} cancels the active reply, and
{"type": "text", "text": "..."} starts a turn from typed text (no mic/STT).
Server -> client: binary PCM16 audio frames, and JSON events
(turn_start, transcript, text_delta, assistant_done, interrupted, turn_end,
error).

Run: python -m voz.server   (listens on 127.0.0.1:8765)
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from .config import PRESETS, preset
from .factory import build_providers, close_providers
from .pipeline import VoicePipeline
from .timing import enable_high_resolution_timer
from .types import AudioOutEvent, event_to_dict

_STATIC_INDEX = Path(__file__).parent / "static" / "index.html"

_PROVIDER_LABELS = {
    "MockSTT": "mock",
    "DeepgramSTT": "deepgram",
    "MockLLM": "mock",
    "OpenAICompatLLM": "openai",
    "MockTTS": "mock",
    "DeepgramTTS": "deepgram",
    "ElevenLabsTTS": "elevenlabs",
    "CartesiaTTS": "cartesia",
}


def create_app() -> FastAPI:
    enable_high_resolution_timer()
    app = FastAPI(title="VOZ", version="0.1.0")
    app.state.recent = []

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse(_STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True}

    @app.get("/api/info")
    async def info() -> dict[str, Any]:
        """Tell the demo page whether real providers are configured."""
        cfg = preset("ultra")
        payload: dict[str, Any] = {
            "presets": [p for p in ("ultra", "fast", "streaming", "naive") if p in PRESETS],
            "language": os.getenv("VOZ_STT_LANGUAGE", "en-IN"),
            "sample_rate": cfg.sample_rate,
        }
        try:
            providers = build_providers(cfg)
        except Exception as exc:
            payload.update({"mode": "error", "error": str(exc), "providers": {}})
            return payload
        try:
            labels = {
                stage: _PROVIDER_LABELS.get(type(p).__name__, "unknown")
                for stage, p in zip(("stt", "llm", "tts"), providers)
            }
        finally:
            await close_providers(providers)
        mode = "live" if any(v != "mock" for v in labels.values()) else "mock"
        payload.update({"mode": mode, "providers": labels})
        return payload

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return {"sessions": app.state.recent[-20:]}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        name = ws.query_params.get("preset", "ultra")
        try:
            cfg = preset(name)
        except ValueError:
            cfg = preset("ultra")
        try:
            stt, llm, tts = build_providers(cfg)
        except Exception as exc:
            await ws.send_text(json.dumps({"type": "error", "message": str(exc)}))
            await ws.close()
            return

        async def send_event(ev) -> None:
            if isinstance(ev, AudioOutEvent):
                await ws.send_bytes(ev.pcm)
            else:
                await ws.send_text(json.dumps(event_to_dict(ev)))

        pipeline = VoicePipeline(cfg, stt=stt, llm=llm, tts=tts, on_event=send_event)
        await pipeline.start()

        async def warm(path: tuple[Any, ...]) -> None:
            # Open keep-alive connections before the first turn, so turn 1 does
            # not pay DNS + TCP + TLS setup to the LLM and TTS providers.
            for p in path:
                fn = getattr(p, "warmup", None)
                if fn is None:
                    continue
                try:
                    await fn()
                except Exception:
                    pass

        warm_task = asyncio.create_task(warm((llm, tts)), name="voz-warm")
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                if data:
                    pipeline.push_audio(data)
                    continue
                text = msg.get("text")
                if text:
                    try:
                        cmd = json.loads(text)
                    except ValueError:
                        continue
                    if not isinstance(cmd, dict):
                        continue
                    if cmd.get("type") == "interrupt":
                        await pipeline.interrupt()
                    elif cmd.get("type") == "text" and isinstance(cmd.get("text"), str):
                        await pipeline.ask(cmd["text"])

        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            if not warm_task.done():
                warm_task.cancel()
            await asyncio.gather(warm_task, return_exceptions=True)
            try:
                await pipeline.close()
            except Exception:
                pass
            await close_providers((stt, llm, tts))
            app.state.recent.append(pipeline.recorder.summary())
            if len(app.state.recent) > 50:
                del app.state.recent[:-50]

    return app


app = create_app()


def main() -> None:
    import uvicorn

    port = int(os.getenv("VOZ_PORT", "8765"))
    uvicorn.run("voz.server:app", host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    main()
