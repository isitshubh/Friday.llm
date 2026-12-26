"""Multi-provider LLM router: local GGUF (llama-server) + cloud APIs, hot-swappable."""
from __future__ import annotations

import json
import os
from typing import Any, AsyncIterator

import httpx

from .config import PROVIDER_NAMES, PROVIDER_ORDER, active_provider, mock_enabled
from .gguf import llama_server_hint, resolve_gguf
from .paths import Paths


class ProviderError(Exception):
    """User-facing error from a model provider (missing key, HTTP error, timeout...)."""


# --------------------------------------------------------------------------- helpers
def messages_have_image(messages: list[dict]) -> bool:
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list) and any(p.get("type") == "image" for p in content):
            return True
    return False


def last_user_text(messages: list[dict]) -> str:
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(str(p.get("text", "")) for p in content if p.get("type") == "text")
    return ""


def last_message_has_image(messages: list[dict]) -> bool:
    if not messages:
        return False
    content = messages[-1].get("content")
    return isinstance(content, list) and any(p.get("type") == "image" for p in content)


def _error_message(err: Any) -> str:
    if isinstance(err, dict):
        return str(err.get("message") or err.get("type") or err)
    return str(err)


def to_openai_messages(messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            parts: list[dict] = []
            for part in content:
                kind = part.get("type")
                if kind == "text":
                    parts.append({"type": "text", "text": str(part.get("text", ""))})
                elif kind == "image":
                    media = part.get("media_type", "image/jpeg")
                    parts.append(
                        {"type": "image_url", "image_url": {"url": f"data:{media};base64,{part.get('data', '')}"}}
                    )
            out.append({"role": msg.get("role", "user"), "content": parts})
        else:
            out.append({"role": msg.get("role", "user"), "content": "" if content is None else str(content)})
    return out


def to_anthropic_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    """Convert internal messages to Anthropic's system + alternating messages format."""
    system_parts: list[str] = []
    out: list[dict] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if role == "system":
            if isinstance(content, list):
                system_parts.append("\n".join(str(p.get("text", "")) for p in content if p.get("type") == "text"))
            else:
                system_parts.append("" if content is None else str(content))
            continue
        blocks: list[dict] = []
        if isinstance(content, list):
            for part in content:
                kind = part.get("type")
                if kind == "text":
                    blocks.append({"type": "text", "text": str(part.get("text", ""))})
                elif kind == "image":
                    blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": part.get("media_type", "image/jpeg"),
                                "data": part.get("data", ""),
                            },
                        }
                    )
        else:
            blocks.append({"type": "text", "text": "" if content is None else str(content)})
        if not blocks:
            blocks = [{"type": "text", "text": " "}]
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})
    if not out:
        out.append({"role": "user", "content": [{"type": "text", "text": "(continue)"}]})
    if out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": [{"type": "text", "text": "(continue)"}]})
    return "\n\n".join(p for p in system_parts if p), out


class LLMRouter:
    """Builds provider-specific requests and streams text deltas."""

    def __init__(
        self,
        cfg: dict,
        paths: Paths,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.cfg = cfg
        self.paths = paths
        self._client = client
        self._transport = transport
        self._owns_client = client is None

    # ------------------------------------------------------------------ clients
    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            kwargs: dict[str, Any] = {}
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.AsyncClient(**kwargs)
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    # ------------------------------------------------------------------ metadata
    def provider_ids(self) -> list[str]:
        ids = [pid for pid in PROVIDER_ORDER if pid in self.cfg.get("providers", {})]
        if mock_enabled(self.cfg) or self.cfg.get("providers", {}).get("mock", {}).get("enabled"):
            ids.append("mock")
        return ids

    def provider_name(self, pid: str) -> str:
        return PROVIDER_NAMES.get(pid, pid)

    def provider_cfg(self, pid: str) -> dict:
        return self.cfg.get("providers", {}).get(pid, {})

    def api_key(self, pid: str) -> str:
        env = self.provider_cfg(pid).get("api_key_env") or ""
        return os.environ.get(env, "").strip() if env else ""

    def active_provider(self) -> str:
        return active_provider(self.cfg)

    def model_for(self, pid: str) -> str:
        if pid == "mock":
            return str(self.provider_cfg("mock").get("model") or "mock-1")
        if pid == "gguf":
            res = resolve_gguf(
                self.paths,
                self.provider_cfg("gguf").get("model", "auto"),
                self.cfg.get("gguf", {}).get("mmproj", "auto"),
            )
            return res.stem if res.ok else "no-model"
        return str(self.provider_cfg(pid).get("model") or "unknown")

    def current(self) -> tuple[str, str]:
        pid = self.active_provider()
        return pid, self.model_for(pid)

    def supports_vision(self, pid: str) -> bool:
        if pid == "gguf":
            res = resolve_gguf(
                self.paths,
                self.provider_cfg("gguf").get("model", "auto"),
                self.cfg.get("gguf", {}).get("mmproj", "auto"),
            )
            return res.ok and res.projector_path is not None
        return bool(self.provider_cfg(pid).get("vision"))

    # ------------------------------------------------------------------ requests
    def _endpoint(self, pid: str) -> str:
        base = str(self.provider_cfg(pid).get("base_url") or "").strip().rstrip("/")
        if not base:
            raise ProviderError(f"{self.provider_name(pid)} base_url is not configured.")
        return base

    def _require_key(self, pid: str) -> str:
        env = self.provider_cfg(pid).get("api_key_env") or ""
        if not env:
            return ""
        key = os.environ.get(env, "").strip()
        if not key:
            raise ProviderError(
                f"{env} is not set — {self.provider_name(pid)} is unavailable. "
                f"Export {env}=... and restart, or hot-swap to another provider."
            )
        return key

    def build_request(
        self,
        pid: str,
        messages: list[dict],
        model: str | None = None,
        stream: bool = True,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict:
        p = self.provider_cfg(pid)
        if not p:
            raise ProviderError(f"Unknown provider: {pid}")
        kind = p.get("kind", "openai")
        model = model or self.model_for(pid)
        max_tokens = int(max_tokens if max_tokens is not None else self.cfg["caps"].get("llm_max_tokens", 600))
        temperature = float(
            temperature if temperature is not None else self.cfg["caps"].get("temperature", 0.4)
        )
        base = self._endpoint(pid)

        if kind == "anthropic":
            key = self._require_key(pid)
            system, converted = to_anthropic_messages(messages)
            body: dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "messages": converted,
                "stream": stream,
                "temperature": temperature,
            }
            if system:
                body["system"] = system
            headers = {
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
                "accept": "text/event-stream" if stream else "application/json",
            }
            return {"method": "POST", "url": f"{base}/messages", "headers": headers, "json": body}

        # OpenAI-compatible chat completions (OpenAI, Qwen, Groq, Grok, DeepSeek, llama-server)
        if pid == "gguf":
            key = self.api_key(pid)
        else:
            key = self._require_key(pid)
        body = {
            "model": model,
            "messages": to_openai_messages(messages),
            "stream": stream,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {"content-type": "application/json", "accept": "text/event-stream" if stream else "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return {"method": "POST", "url": f"{base}/chat/completions", "headers": headers, "json": body}

    def _timeout_for(self, pid: str) -> httpx.Timeout:
        llm = self.cfg.get("llm", {})
        connect = float(llm.get("connect_timeout", 5.0))
        read = float(llm.get("local_read_timeout", 240.0) if pid == "gguf" else llm.get("read_timeout", 90.0))
        return httpx.Timeout(connect=connect, read=read, write=30.0, pool=10.0)

    # ------------------------------------------------------------- error helpers
    def _http_error(self, pid: str, status: int, raw: bytes, model: str) -> str:
        label = self.provider_name(pid)
        detail = ""
        try:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
            if isinstance(obj, dict):
                detail = _error_message(obj.get("error") or obj.get("message") or obj)
            else:
                detail = str(obj)
        except ValueError:
            detail = raw.decode("utf-8", errors="replace").strip()
        detail = detail[:300] if detail else "no details"
        msg = f"{label} ({model}) returned HTTP {status}: {detail}"
        if pid == "gguf" and status in (401, 403):
            msg += " — llama-server may require an API key (set FRIDAY_GGUF_API_KEY)."
        if status == 404 and pid == "gguf":
            msg += " — check that providers.gguf.base_url ends with /v1 and llama-server is running."
        return msg

    def _timeout_error(self, pid: str, model: str) -> str:
        label = self.provider_name(pid)
        read = self._timeout_for(pid).read
        if pid == "gguf":
            return (
                f"GGUF model '{model}' timed out after {read:g}s. The model may be too large for this device; "
                "lower caps.context_window / caps.llm_max_tokens or use a smaller quantized model."
            )
        return f"{label} ({model}) timed out after {read:g}s waiting for a response. Try again or hot-swap provider."

    def _connect_error(self, pid: str, exc: Exception) -> str:
        if pid == "gguf":
            base = self.provider_cfg("gguf").get("base_url", "")
            hint = llama_server_hint(self.paths, self.cfg) or "llama-server -m llm.local/<model>.gguf --port 8080"
            return (
                f"GGUF server is not reachable at {base} ({type(exc).__name__}). "
                f"Start it with: {hint}  — or check llm.local/ and the base_url/port."
            )
        base = self.provider_cfg(pid).get("base_url", "")
        return f"Could not reach {self.provider_name(pid)} at {base} ({type(exc).__name__}: {exc}). Check your network."

    # ------------------------------------------------------------------- stream
    async def stream(
        self,
        pid: str,
        messages: list[dict],
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[str]:
        model = model or self.model_for(pid)
        if pid == "mock":
            from .mock_provider import mock_stream

            async for chunk in mock_stream(messages, self.cfg):
                yield chunk
            return
        if pid not in self.cfg.get("providers", {}):
            raise ProviderError(f"Unknown provider: {pid}")
        p = self.provider_cfg(pid)
        label = self.provider_name(pid)
        has_image = messages_have_image(messages)
        if pid == "gguf":
            res = resolve_gguf(self.paths, p.get("model", "auto"), self.cfg.get("gguf", {}).get("mmproj", "auto"))
            if not res.ok:
                raise ProviderError(res.error)
            model = res.stem
            if has_image and res.projector_path is None:
                raise ProviderError(
                    "GGUF vision needs a companion projector: put an mmproj file in llm.local/ "
                    "(name it mmproj-<model>.gguf) and start llama-server with --mmproj <file>. "
                    "Text-only GGUF chat still works. Alternatively switch to OpenAI, Claude, Qwen or Grok."
                )
        elif has_image and not self.supports_vision(pid):
            raise ProviderError(
                f"{label} ({model}) does not accept image input in this configuration. "
                "Switch to GGUF+mmproj, OpenAI, Claude, Qwen or Grok (Vision Watcher persona recommended)."
            )
        if has_image and not last_message_has_image(messages):
            # Only the current turn's image is sent; older images are never re-uploaded.
            raise ProviderError("Internal error: image content is not attached to the latest user message.")

        req = self.build_request(
            pid, messages, model=model,
            stream=True, max_tokens=max_tokens, temperature=temperature,
        )
        kind = p.get("kind", "openai")
        client = self._get_client()
        timeout = self._timeout_for(pid)
        try:
            async with client.stream(
                req["method"], req["url"], headers=req["headers"], json=req["json"], timeout=timeout
            ) as resp:
                if resp.status_code >= 400:
                    raw = await resp.aread()
                    raise ProviderError(self._http_error(pid, resp.status_code, raw, model))
                ctype = resp.headers.get("content-type", "").lower()
                if "text/event-stream" not in ctype:
                    raw = await resp.aread()
                    try:
                        obj = json.loads(raw)
                    except ValueError as exc:
                        raise ProviderError(
                            f"{label} returned a non-streaming, non-JSON response: "
                            f"{raw[:200].decode('utf-8', errors='replace')}"
                        ) from exc
                    for piece in self._extract_full(kind, obj, label):
                        yield piece
                    return
                if kind == "anthropic":
                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if not data or data == "[DONE]":
                            continue
                        try:
                            obj = json.loads(data)
                        except ValueError:
                            continue
                        typ = obj.get("type")
                        if typ == "error":
                            raise ProviderError(f"{label} stream error: {_error_message(obj.get('error'))}")
                        if typ == "content_block_delta":
                            delta = obj.get("delta") or {}
                            if delta.get("type") == "text_delta" and delta.get("text"):
                                yield str(delta["text"])
                        elif typ == "message_stop":
                            break
                else:
                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            obj = json.loads(data)
                        except ValueError:
                            continue
                        if isinstance(obj, dict) and obj.get("error"):
                            raise ProviderError(f"{label} stream error: {_error_message(obj['error'])}")
                        choices = obj.get("choices") if isinstance(obj, dict) else None
                        if not choices:
                            continue
                        delta = (choices[0] or {}).get("delta") or {}
                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            yield content
                        elif isinstance(content, list):
                            for part in content:
                                if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                                    yield str(part["text"])
        except ProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderError(self._timeout_error(pid, model)) from exc
        except httpx.ConnectError as exc:
            raise ProviderError(self._connect_error(pid, exc)) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"{label} connection error: {type(exc).__name__}: {exc}") from exc

    @staticmethod
    def _extract_full(kind: str, obj: Any, label: str) -> list[str]:
        if not isinstance(obj, dict):
            return []
        if obj.get("error"):
            raise ProviderError(f"{label} error: {_error_message(obj['error'])}")
        pieces: list[str] = []
        if kind == "anthropic":
            for block in obj.get("content") or []:
                if isinstance(block, dict) and block.get("type") == "text":
                    pieces.append(str(block.get("text", "")))
            return pieces
        choices = obj.get("choices") or []
        if choices:
            message = (choices[0] or {}).get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                pieces.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        pieces.append(str(part.get("text", "")))
        return pieces
