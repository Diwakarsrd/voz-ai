"""Cloud provider adapters for live use (streaming HTTP / WebSocket).

All adapters emit PCM16 little-endian mono at 16 kHz when the provider allows
it, so the pipeline output is a single format end to end.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import AsyncIterator
from urllib.parse import urlencode

from .base import STTEvent

try:  # httpx is only needed when a cloud provider is actually used
    import httpx
except Exception:  # pragma: no cover
    httpx = None  # type: ignore[assignment]


def new_http_client(timeout_s: float | None = None) -> "httpx.AsyncClient":
    """One pooled keep-alive client, reused across requests.

    A fresh AsyncClient per request pays a new DNS + TCP + TLS handshake
    (hundreds of ms from India to the US). Reuse is the cheapest latency win.
    HTTP/2 is used when the optional ``h2`` package is installed.
    """
    if httpx is None:
        raise RuntimeError("httpx is required for cloud providers")
    limits = httpx.Limits(max_keepalive_connections=20, max_connections=50)
    timeout = (
        httpx.Timeout(timeout_s, connect=5.0)
        if timeout_s is not None
        else httpx.Timeout(None, connect=5.0)
    )
    try:
        return httpx.AsyncClient(http2=True, limits=limits, timeout=timeout)
    except Exception:
        return httpx.AsyncClient(limits=limits, timeout=timeout)


def deepgram_host(region: str | None, default_scheme: str) -> str:
    """Return the Deepgram base URL for a region (``in`` -> api.in.deepgram.com)."""
    region = (region or "").strip().lower()
    if not region or region in ("us", "default"):
        return f"{default_scheme}://api.deepgram.com"
    return f"{default_scheme}://api.{region}.deepgram.com"


# ---------------------------------------------------------------------------
# LLM: any OpenAI-compatible streaming chat completions endpoint
# (OpenAI, Groq, Gemini OpenAI-compat, vLLM, etc.)
# ---------------------------------------------------------------------------


class OpenAICompatLLM:
    """Streaming chat completions with low time-to-first-token.

    Prompt caching: keep the system prompt short and stable at the start of
    every request so providers (OpenAI, Gemini) reuse the cached prefix.
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.6,
        max_tokens: int | None = 160,
        timeout_s: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self._client = None
        self.last_headers: dict[str, str] = {}

    def _http(self):
        if self._client is None or self._client.is_closed:
            self._client = new_http_client(self.timeout_s)
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def warmup(self, prompt: str = "hi") -> float:
        """Pay DNS/TCP/TLS cost before the benchmark timer starts."""
        t0 = time.perf_counter()
        async for _ in self.stream(
            [{"role": "user", "content": prompt}], prompt_cache=False
        ):
            break
        return (time.perf_counter() - t0) * 1000.0

    async def stream(self, messages, *, prompt_cache: bool = True) -> AsyncIterator[str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        body: dict = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.temperature,
        }
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        url = f"{self.base_url}/chat/completions"
        client = self._http()
        async with client.stream("POST", url, headers=headers, json=body) as resp:
            if resp.status_code >= 400:
                raw = (await resp.aread())[:300]
                raise RuntimeError(f"LLM HTTP {resp.status_code}: {raw!r}")
            self.last_headers = {k.lower(): v for k, v in resp.headers.items()}
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    if data == "[DONE]":
                        break
                    continue
                try:
                    obj = json.loads(data)
                    delta = obj["choices"][0]["delta"].get("content")
                except (KeyError, IndexError, ValueError, TypeError):
                    continue
                if delta:
                    yield delta


# ---------------------------------------------------------------------------
# STT: Deepgram live streaming WebSocket (per utterance)
# ---------------------------------------------------------------------------


class DeepgramSTT:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = "nova-3",
        language: str = "en-IN",
        sample_rate: int = 16000,
        endpointing_ms: int = 250,
        smart_format: bool = True,
        final_timeout_s: float = 2.5,
        region: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.language = language
        self.sample_rate = sample_rate
        self.endpointing_ms = endpointing_ms
        self.smart_format = smart_format
        self.final_timeout_s = final_timeout_s
        self.base_url = (base_url or deepgram_host(region, "wss")).rstrip("/")
        self.last_connect_ms: float | None = None

    async def open(self) -> "DeepgramSTTSession":
        session = DeepgramSTTSession(self)
        await session.connect()
        return session


class DeepgramSTTSession:
    def __init__(self, cfg: DeepgramSTT) -> None:
        self.cfg = cfg
        self.ws = None
        self.q: asyncio.Queue[STTEvent | None] = asyncio.Queue()
        self._reader_task: asyncio.Task | None = None
        self._watchdog: asyncio.Task | None = None
        self._finishing = False
        self._got_final = False
        self._closed = False
        self._last_text = ""

    async def connect(self) -> None:
        import websockets

        params = {
            "model": self.cfg.model,
            "language": self.cfg.language,
            "encoding": "linear16",
            "sample_rate": str(self.cfg.sample_rate),
            "channels": "1",
            "interim_results": "true",
            "punctuate": "true",
            "smart_format": "true",
            "endpointing": str(self.cfg.endpointing_ms),
            "vad_events": "false",
        }
        url = self.cfg.base_url + "/v1/listen?" + urlencode(params)
        headers = {"Authorization": f"Token {self.cfg.api_key}"}
        t0 = time.perf_counter()
        try:
            self.ws = await websockets.connect(
                url, additional_headers=headers, max_size=2**20, open_timeout=5
            )
        except TypeError:  # older websockets releases
            self.ws = await websockets.connect(
                url, extra_headers=headers, max_size=2**20, open_timeout=5
            )
        self.cfg.last_connect_ms = (time.perf_counter() - t0) * 1000.0
        self._reader_task = asyncio.create_task(self._reader())

    async def send_audio(self, pcm: bytes) -> None:
        if self._closed or self._finishing or self.ws is None or not pcm:
            return
        try:
            await self.ws.send(pcm)
        except Exception as exc:
            self._fail(exc)

    async def finish(self) -> None:
        if self._finishing or self._closed or self.ws is None:
            return
        self._finishing = True
        try:
            await self.ws.send(json.dumps({"type": "Finalize"}))
        except Exception as exc:
            self._fail(exc)
            return
        self._watchdog = asyncio.create_task(self._final_watchdog())

    async def _final_watchdog(self) -> None:
        await asyncio.sleep(self.cfg.final_timeout_s)
        if not self._got_final and not self._closed:
            self._emit_final(self._last_text)

    def _emit_final(self, text: str) -> None:
        if self._got_final:
            return
        self._got_final = True
        text = text.strip()
        if text:
            self.q.put_nowait(STTEvent("final", text, time.perf_counter()))
        self.q.put_nowait(None)

    def _fail(self, exc: BaseException) -> None:
        if self._got_final or self._closed:
            return
        self._got_final = True
        self.q.put_nowait(STTEvent("error", repr(exc), time.perf_counter()))
        self.q.put_nowait(None)

    async def _reader(self) -> None:
        try:
            async for raw in self.ws:
                if self._closed:
                    break
                if isinstance(raw, (bytes, bytearray)):
                    continue
                try:
                    data = json.loads(raw)
                except ValueError:
                    continue
                if data.get("type") not in (None, "Results"):
                    continue
                try:
                    alt = data["channel"]["alternatives"][0]
                    text = (alt.get("transcript") or "").strip()
                except (KeyError, IndexError, TypeError):
                    continue
                if not text:
                    continue
                is_final = bool(data.get("is_final"))
                speech_final = bool(data.get("speech_final"))
                if self._finishing and (is_final or speech_final):
                    self._emit_final(text)
                    return
                if text != self._last_text:
                    self._last_text = text
                    self.q.put_nowait(STTEvent("partial", text, time.perf_counter()))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._fail(exc)
        finally:
            if not self._got_final and not self._closed:
                self._fail(RuntimeError("STT connection closed"))

    async def events(self):
        while True:
            ev = await self.q.get()
            if ev is None:
                break
            yield ev

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.q.put_nowait(None)
        for task in (self._watchdog, self._reader_task):
            if task is not None and not task.done():
                task.cancel()
        if self._watchdog is not None or self._reader_task is not None:
            await asyncio.gather(
                *[t for t in (self._watchdog, self._reader_task) if t is not None],
                return_exceptions=True,
            )
        if self.ws is not None:
            try:
                await self.ws.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# TTS: streaming HTTP PCM providers
# ---------------------------------------------------------------------------


async def _stream_pcm(
    url: str,
    headers: dict,
    body: dict,
    name: str,
    *,
    client=None,
) -> AsyncIterator[bytes]:
    if client is None:
        client = new_http_client()
        close_after = True
    else:
        close_after = False
    try:
        async with client.stream("POST", url, headers=headers, json=body) as resp:
            if resp.status_code >= 400:
                raw = (await resp.aread())[:300]
                raise RuntimeError(f"{name} TTS HTTP {resp.status_code}: {raw!r}")
            async for chunk in resp.aiter_bytes():
                if chunk:
                    yield chunk
    finally:
        if close_after:
            await client.aclose()


class _PooledTTS:
    """Keeps one HTTP client so repeated chunks reuse TCP/TLS."""

    def __init__(self) -> None:
        self._client = None

    def _http(self):
        if self._client is None or self._client.is_closed:
            self._client = new_http_client()
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def warmup(self, text: str = "Hello.") -> float:
        t0 = time.perf_counter()
        async for _ in self.stream(text):  # type: ignore[attr-defined]
            break
        return (time.perf_counter() - t0) * 1000.0


class DeepgramTTS(_PooledTTS):
    def __init__(
        self,
        api_key: str,
        *,
        model: str = "aura-2-thalia-en",
        sample_rate: int = 16000,
        region: str | None = None,
        base_url: str | None = None,
    ) -> None:
        super().__init__()
        self.api_key = api_key
        self.model = model
        self.sample_rate = sample_rate
        self.base_url = (base_url or deepgram_host(region, "https")).rstrip("/")

    async def stream(self, text: str, *, voice: str | None = None) -> AsyncIterator[bytes]:
        model = voice or self.model
        url = (
            self.base_url
            + "/v1/speak?"
            + urlencode(
                {
                    "model": model,
                    "encoding": "linear16",
                    "sample_rate": str(self.sample_rate),
                    "container": "none",
                }
            )
        )
        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": "application/json",
        }
        async for chunk in _stream_pcm(
            url, headers, {"text": text}, "deepgram", client=self._http()
        ):
            yield chunk


class ElevenLabsTTS(_PooledTTS):
    def __init__(
        self,
        api_key: str,
        *,
        voice_id: str = "21m00Tcm4TlvDq8ikWAM",
        model_id: str = "eleven_flash_v2_5",
        sample_rate: int = 16000,
    ) -> None:
        super().__init__()
        self.api_key = api_key
        self.voice_id = voice_id
        self.model_id = model_id
        self.sample_rate = sample_rate

    async def stream(self, text: str, *, voice: str | None = None) -> AsyncIterator[bytes]:
        vid = voice or self.voice_id
        url = (
            f"https://api.elevenlabs.io/v1/text-to-speech/{vid}/stream?"
            + urlencode(
                {
                    "output_format": f"pcm_{self.sample_rate}",
                    "optimize_streaming_latency": "3",
                }
            )
        )
        headers = {"xi-api-key": self.api_key, "Content-Type": "application/json"}
        body = {"text": text, "model_id": self.model_id}
        async for chunk in _stream_pcm(
            url, headers, body, "elevenlabs", client=self._http()
        ):
            yield chunk


class CartesiaTTS(_PooledTTS):
    def __init__(
        self,
        api_key: str,
        *,
        voice_id: str = "a0e99841-438c-4a64-b679-ae501e7d6091",
        model_id: str = "sonic-2",
        sample_rate: int = 16000,
        language: str = "en",
    ) -> None:
        super().__init__()
        self.api_key = api_key
        self.voice_id = voice_id
        self.model_id = model_id
        self.sample_rate = sample_rate
        self.language = language

    async def stream(self, text: str, *, voice: str | None = None) -> AsyncIterator[bytes]:
        headers = {
            "X-API-Key": self.api_key,
            "Cartesia-Version": "2024-06-10",
            "Content-Type": "application/json",
        }
        body = {
            "model_id": self.model_id,
            "transcript": text,
            "voice": {"mode": "id", "id": voice or self.voice_id},
            "output_format": {
                "container": "raw",
                "encoding": "pcm_s16le",
                "sample_rate": self.sample_rate,
            },
            "language": self.language,
        }
        async for chunk in _stream_pcm(
            "https://api.cartesia.ai/tts/bytes",
            headers,
            body,
            "cartesia",
            client=self._http(),
        ):
            yield chunk
