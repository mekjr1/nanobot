"""OpenAI-compatible HTTP API server for persistent nanobot sessions.

Provides /v1/chat/completions, /v1/models, and /v1/capabilities endpoints.
Each request routes to a persistent nanobot session keyed by an optional
client-supplied session_id (or the fixed default session when omitted).
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json as _json
import time
import uuid
from typing import Any

from aiohttp import web
from loguru import logger

from nanobot.config.paths import get_media_dir
from nanobot.utils.helpers import safe_filename
from nanobot.utils.media_decode import (
    MAX_FILE_SIZE,
)
from nanobot.utils.media_decode import (
    FileSizeExceeded as _FileSizeExceeded,
)
from nanobot.utils.media_decode import (
    save_base64_data_url as _save_base64_data_url,
)
from nanobot.utils.runtime import EMPTY_FINAL_RESPONSE_MESSAGE

__all__ = (
    "MAX_FILE_SIZE",
    "MODEL_ALIAS",
    "SESSION_ID_HEADER",
    "_FileSizeExceeded",
    "_save_base64_data_url",
    "create_app",
    "handle_chat_completions",
    "handle_capabilities",
)


API_SESSION_KEY = "api:default"
API_CHAT_ID = "default"
# Stable model alias accepted as equivalent to the configured model name.
# OpenLive (and similar integrators) use this fixed id as an offline
# fallback before live model discovery via GET /v1/models completes.
MODEL_ALIAS = "nanobot"
# Response header carrying the normalized (secret-free) session id so external
# integrations (e.g. OpenLive) can correlate replies with nanobot sessions.
SESSION_ID_HEADER = "X-Nanobot-Session-Id"
_AGENT_LOOP_KEY = web.AppKey[Any]("agent_loop")
_MODEL_NAME_KEY = web.AppKey[str]("model_name")
_REQUEST_TIMEOUT_KEY = web.AppKey[float]("request_timeout")
_SESSION_LOCKS_KEY = web.AppKey[dict]("session_locks")
_API_KEY_CONFIGURED_KEY = web.AppKey[bool]("api_key_configured")
_MISSING = object()


def _app_value(
    app: Any,
    key: web.AppKey[Any],
    legacy_key: str,
    default: Any = _MISSING,
) -> Any:
    """Read typed aiohttp state while accepting lightweight dict test doubles."""
    try:
        return app[key]
    except KeyError:
        if default is _MISSING:
            return app[legacy_key]
        return app.get(legacy_key, default)


# ---------------------------------------------------------------------------
# Response helpers
# ---------------------------------------------------------------------------


def _error_json(status: int, message: str, err_type: str = "invalid_request_error") -> web.Response:
    return web.json_response(
        {"error": {"message": message, "type": err_type, "code": status}},
        status=status,
    )


def _usage_payload(usage: dict[str, int] | None) -> dict[str, int]:
    """Normalize a raw usage dict to the OpenAI prompt/completion/total shape."""
    prompt = (usage or {}).get("prompt_tokens", 0)
    completion = (usage or {}).get("completion_tokens", 0)
    total = (usage or {}).get("total_tokens", 0) or prompt + completion
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }


def _chat_completion_response(
    content: str,
    model: str,
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": _usage_payload(usage),
    }


def _normalize_session_id(session_id: str | None) -> str:
    """Return the client-facing session id, defaulting to the fixed session name.

    This value never includes the internal ``api:`` key prefix, so it is safe
    to echo back to external callers (e.g. via ``SESSION_ID_HEADER``). Callers
    must pass an already-validated id (see ``_validate_session_id``).
    """
    return session_id.strip() if session_id and session_id.strip() else API_CHAT_ID


_MAX_SESSION_ID_BYTES = 128


def _validate_session_id(session_id: Any) -> str | None:
    """Validate and normalize an optional client-supplied session_id.

    The result is embedded in the internal ``api:<id>`` lock/session key and
    echoed back verbatim via ``SESSION_ID_HEADER``, so it must be constrained
    before use: reject non-string values, trim surrounding whitespace, cap
    the length at ``_MAX_SESSION_ID_BYTES`` *UTF-8 bytes* (not characters, so
    Unicode session ids remain supported while the on-the-wire/storage size
    stays bounded), reject values that cannot be encoded as UTF-8 (e.g. lone
    surrogates), and reject ASCII control characters (including CR/LF, which
    could otherwise enable response-header injection). Returns ``None`` when
    no usable id was supplied, so the caller falls back to the fixed default
    session.
    """
    if session_id is None:
        return None
    if not isinstance(session_id, str):
        raise ValueError("session_id must be a string")
    trimmed = session_id.strip()
    if not trimmed:
        return None
    try:
        encoded_len = len(trimmed.encode("utf-8"))
    except UnicodeEncodeError as e:
        raise ValueError("session_id must be valid UTF-8") from e
    if encoded_len > _MAX_SESSION_ID_BYTES:
        raise ValueError(f"session_id must be {_MAX_SESSION_ID_BYTES} UTF-8 bytes or fewer")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in trimmed):
        raise ValueError("session_id must not contain control characters")
    return trimmed


def _response_text(value: Any) -> str:
    """Normalize process_direct output to plain assistant text."""
    if value is None:
        return ""
    if hasattr(value, "content"):
        return str(getattr(value, "content") or "")
    return str(value)

# ---------------------------------------------------------------------------
# SSE helpers
# ---------------------------------------------------------------------------


def _sse_chunk(delta: str, model: str, chunk_id: str, finish_reason: str | None = None) -> bytes:
    """Format a single OpenAI-compatible SSE chunk."""
    payload = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"content": delta} if delta else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {_json.dumps(payload)}\n\n".encode()


def _sse_usage_chunk(model: str, chunk_id: str, usage: dict[str, int] | None) -> bytes:
    """Format a final usage-only chunk for ``stream_options.include_usage``.

    Mirrors the OpenAI wire contract: an empty ``choices`` list and a populated
    ``usage`` object, sent after the finish-reason chunk and before ``[DONE]``.
    """
    payload = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [],
        "usage": _usage_payload(usage),
    }
    return f"data: {_json.dumps(payload)}\n\n".encode()


_SSE_DONE = b"data: [DONE]\n\n"

# ---------------------------------------------------------------------------
# Upload helpers
# ---------------------------------------------------------------------------


def _parse_json_content(body: dict) -> tuple[str, list[str]]:
    """Parse JSON request body. Returns (text, media_paths)."""
    messages = body.get("messages")
    if not isinstance(messages, list) or len(messages) != 1:
        raise ValueError("Only a single user message is supported")
    message = messages[0]
    if not isinstance(message, dict) or message.get("role") != "user":
        raise ValueError("Only a single user message is supported")

    user_content = message.get("content", "")
    media_dir = get_media_dir("api")
    media_paths: list[str] = []

    if isinstance(user_content, list):
        text_parts: list[str] = []
        for part in user_content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                text_parts.append(part.get("text", ""))
            elif part.get("type") == "image_url":
                url = part.get("image_url", {}).get("url", "")
                if url.startswith("data:"):
                    saved = _save_base64_data_url(url, media_dir)
                    if saved:
                        media_paths.append(saved)
                elif url:
                    raise ValueError(
                        "Remote image URLs are not supported. "
                        "Use base64 data URLs or upload files via multipart/form-data."
                    )
        text = " ".join(text_parts)
    elif isinstance(user_content, str):
        text = user_content
    else:
        raise ValueError("Invalid content format")

    return text, media_paths


async def _parse_multipart(request: web.Request) -> tuple[str, list[str], str | None, str | None]:
    """Parse multipart/form-data. Returns (text, media_paths, session_id, model)."""
    media_dir = get_media_dir("api")
    reader = await request.multipart()
    text = ""
    session_id = None
    model = None
    media_paths: list[str] = []

    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name == "message":
            text = (await part.read()).decode("utf-8")
        elif part.name == "session_id":
            session_id = (await part.read()).decode("utf-8").strip()
        elif part.name == "model":
            model = (await part.read()).decode("utf-8").strip()
        elif part.name == "files":
            raw = await part.read()
            if len(raw) > MAX_FILE_SIZE:
                raise _FileSizeExceeded(
                    f"File '{part.filename}' exceeds {MAX_FILE_SIZE // (1024 * 1024)}MB limit"
                )
            base = safe_filename(part.filename or "upload.bin")
            filename = f"{uuid.uuid4().hex[:12]}_{base}"
            dest = media_dir / filename
            dest.write_bytes(raw)
            media_paths.append(str(dest))

    if not text:
        text = "请分析上传的文件"

    return text, media_paths, session_id, model


# ---------------------------------------------------------------------------
# Route handlers
# ---------------------------------------------------------------------------


async def handle_chat_completions(request: web.Request) -> web.Response:
    """POST /v1/chat/completions — supports JSON and multipart/form-data."""
    content_type = request.content_type or ""
    if not isinstance(content_type, str):
        content_type = ""

    agent_loop = _app_value(request.app, _AGENT_LOOP_KEY, "agent_loop")
    timeout_s: float = _app_value(
        request.app,
        _REQUEST_TIMEOUT_KEY,
        "request_timeout",
        120.0,
    )
    model_name: str = _app_value(request.app, _MODEL_NAME_KEY, "model_name", "nanobot")

    stream = False
    include_usage = False
    try:
        if content_type.startswith("multipart/"):
            text, media_paths, session_id, requested_model = await _parse_multipart(request)
        else:
            try:
                body = await request.json()
            except Exception:
                return _error_json(400, "Invalid JSON body")
            stream = body.get("stream", False)
            stream_options = body.get("stream_options") or {}
            include_usage = bool(
                isinstance(stream_options, dict) and stream_options.get("include_usage")
            )
            requested_model = body.get("model")
            text, media_paths = _parse_json_content(body)
            session_id = body.get("session_id")
        session_id = _validate_session_id(session_id)
    except ValueError as e:
        return _error_json(400, str(e))
    except _FileSizeExceeded as e:
        return _error_json(413, str(e), err_type="invalid_request_error")
    except Exception:
        logger.exception("Error parsing upload")
        return _error_json(413, "File too large or invalid upload")

    if requested_model and requested_model != model_name and requested_model != MODEL_ALIAS:
        return _error_json(400, f"Only configured model '{model_name}' is available")

    session_key = f"api:{session_id}" if session_id else API_SESSION_KEY
    normalized_session_id = _normalize_session_id(session_id)
    session_locks: dict[str, asyncio.Lock] = _app_value(
        request.app,
        _SESSION_LOCKS_KEY,
        "session_locks",
    )
    session_lock = session_locks.setdefault(session_key, asyncio.Lock())

    logger.info(
        "API request session_key={} media={} text={} stream={}",
        session_key, len(media_paths), text[:80], stream,
    )
    # -- streaming path --
    if stream:
        resp = web.StreamResponse()
        resp.content_type = "text/event-stream"
        resp.headers["Cache-Control"] = "no-cache"
        resp.headers["Connection"] = "keep-alive"
        resp.headers[SESSION_ID_HEADER] = normalized_session_id
        await resp.prepare(request)

        chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        stream_failed = False
        emitted_content = False
        # Request-local usage sink: allocated fresh per call so concurrent
        # requests (different sessions) can never observe each other's
        # token usage, unlike the shared `agent_loop._last_usage` attribute.
        usage_sink: dict[str, int] = {}

        async def _on_stream(token: str) -> None:
            nonlocal emitted_content
            if token:
                emitted_content = True
            await queue.put(token)

        async def _on_stream_end(*_a: Any, **_kw: Any) -> None:
            # Agent stream-end callbacks mark generation segment boundaries.
            # Tool-backed requests may continue after a segment ends, so the
            # HTTP SSE stream is closed only when process_direct returns.
            return None

        async def _run() -> None:
            nonlocal stream_failed
            try:
                async with session_lock:
                    response = await asyncio.wait_for(
                        agent_loop.process_direct(
                            content=text,
                            media=media_paths if media_paths else None,
                            session_key=session_key,
                            channel="api",
                            chat_id=API_CHAT_ID,
                            on_stream=_on_stream,
                            on_stream_end=_on_stream_end,
                            usage_sink=usage_sink,
                        ),
                        timeout=timeout_s,
                    )
                    if not emitted_content:
                        response_text = _response_text(response)
                        if response_text.strip():
                            await queue.put(response_text)
            except Exception:
                stream_failed = True
                logger.exception("Streaming error for session {}", session_key)
            finally:
                await queue.put(None)

        task = asyncio.create_task(_run())
        try:
            while True:
                token = await queue.get()
                if token is None:
                    break
                await resp.write(_sse_chunk(token, model_name, chunk_id))
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

        if not stream_failed:
            await resp.write(_sse_chunk("", model_name, chunk_id, finish_reason="stop"))
            if include_usage and usage_sink:
                await resp.write(_sse_usage_chunk(model_name, chunk_id, usage_sink))
            await resp.write(_SSE_DONE)
        return resp

    # -- non-streaming path (original logic) --
    fallback = EMPTY_FINAL_RESPONSE_MESSAGE
    # Request-local usage sink: allocated fresh per call so concurrent
    # requests (different sessions) can never observe each other's token
    # usage, unlike the shared `agent_loop._last_usage` attribute.
    usage_sink: dict[str, int] = {}

    try:
        async with session_lock:
            try:
                response = await asyncio.wait_for(
                    agent_loop.process_direct(
                        content=text,
                        media=media_paths if media_paths else None,
                        session_key=session_key,
                        channel="api",
                        chat_id=API_CHAT_ID,
                        usage_sink=usage_sink,
                    ),
                    timeout=timeout_s,
                )
                response_text = _response_text(response)

                if not response_text or not response_text.strip():
                    logger.warning("Empty response for session {}, retrying", session_key)
                    retry_response = await asyncio.wait_for(
                        agent_loop.process_direct(
                            content=text,
                            media=media_paths if media_paths else None,
                            session_key=session_key,
                            channel="api",
                            chat_id=API_CHAT_ID,
                            persist_user_message=False,
                            usage_sink=usage_sink,
                        ),
                        timeout=timeout_s,
                    )
                    response_text = _response_text(retry_response)
                    if not response_text or not response_text.strip():
                        logger.warning("Empty response after retry, using fallback")
                        response_text = fallback

            except asyncio.TimeoutError:
                return _error_json(504, f"Request timed out after {timeout_s}s")
            except Exception:
                logger.exception("Error processing request for session {}", session_key)
                return _error_json(500, "Internal server error", err_type="server_error")
    except Exception:
        logger.exception("Unexpected API lock error for session {}", session_key)
        return _error_json(500, "Internal server error", err_type="server_error")

    return web.json_response(
        _chat_completion_response(response_text, model_name, usage_sink),
        headers={SESSION_ID_HEADER: normalized_session_id},
    )


async def handle_models(request: web.Request) -> web.Response:
    """GET /v1/models"""
    model_name = _app_value(request.app, _MODEL_NAME_KEY, "model_name", "nanobot")
    data = [
        {
            "id": model_name,
            "object": "model",
            "created": 0,
            "owned_by": "nanobot",
        }
    ]
    if MODEL_ALIAS != model_name:
        # Advertise the stable alias too so integrators (e.g. OpenLive) that
        # discover models via this endpoint see it alongside the real name.
        data.append(
            {
                "id": MODEL_ALIAS,
                "object": "model",
                "created": 0,
                "owned_by": "nanobot",
            }
        )
    return web.json_response({"object": "list", "data": data})


async def handle_health(request: web.Request) -> web.Response:
    """GET /health"""
    return web.json_response({"status": "ok"})


async def handle_capabilities(request: web.Request) -> web.Response:
    """GET /v1/capabilities — machine-readable contract for integrators (e.g. OpenLive).

    Describes the invariants that distinguish this API from a generic
    OpenAI-compatible endpoint: nanobot owns session history and tools, so
    callers must send exactly one user message per request. Client-defined
    tool definitions are unsupported — nanobot manages its own tool registry,
    and any such field is ignored rather than validated or executed. No
    secrets are included; the
    ``auth.configured`` flag only reports whether a Bearer key is required.
    """
    model_name = _app_value(request.app, _MODEL_NAME_KEY, "model_name", "nanobot")
    api_key_configured = bool(_app_value(request.app, _API_KEY_CONFIGURED_KEY, "api_key_configured", False))
    return web.json_response(
        {
            "object": "nanobot.capabilities",
            "version": 1,
            "model": {
                "name": model_name,
                "fixed": True,
                "aliases": [MODEL_ALIAS],
                "note": (
                    "The 'model' field in requests is optional; if set, it must match "
                    f"this name or the stable alias '{MODEL_ALIAS}'."
                ),
            },
            "session": {
                "managed_by": "nanobot",
                "supports_session_id": True,
                "default_session_id": API_CHAT_ID,
                "header": SESSION_ID_HEADER,
            },
            "chat_completions": {
                "path": "/v1/chat/completions",
                "single_user_message_required": True,
                "history_managed_by_agent": True,
                "tools_managed_by_agent": True,
                "accepts_arbitrary_history": False,
                "client_tools_supported": False,
                "client_tools_note": (
                    "Nanobot manages its own tool registry; a top-level 'tools' field "
                    "in the request body is not supported and is ignored, not executed."
                ),
                "streaming": {
                    "supported": True,
                    "protocol": "sse",
                    "terminator": "[DONE]",
                    "include_usage_supported": True,
                },
                "images": {
                    "supported": True,
                    "formats": ["base64_data_url", "multipart_form_data"],
                    "remote_urls_supported": False,
                },
            },
            "auth": {
                "configured": api_key_configured,
            },
        }
    )


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(
    agent_loop,
    model_name: str = "nanobot",
    request_timeout: float = 120.0,
    api_key: str = "",
) -> web.Application:
    """Create the aiohttp application.

    Args:
        agent_loop: An initialized AgentLoop instance.
        model_name: Model name reported in responses.
        request_timeout: Per-request timeout in seconds.
        api_key: Optional API key for Bearer-token authentication on API routes.
    """
    app = web.Application(client_max_size=20 * 1024 * 1024)  # 20MB for base64 images
    app[_AGENT_LOOP_KEY] = agent_loop
    app[_MODEL_NAME_KEY] = model_name
    app[_REQUEST_TIMEOUT_KEY] = request_timeout
    app[_SESSION_LOCKS_KEY] = {}  # per-user locks, keyed by session_key
    app[_API_KEY_CONFIGURED_KEY] = bool(api_key)

    @web.middleware
    async def auth_middleware(request: web.Request, handler) -> web.StreamResponse:
        # Allow unauthenticated health checks.
        if request.path == "/health":
            return await handler(request)
        if not api_key:
            return await handler(request)
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return _error_json(401, "Missing Authorization header. Use: Bearer <api_key>")
        if not hmac.compare_digest(auth[len("Bearer "):], api_key):
            return _error_json(401, "Invalid API key")
        return await handler(request)

    app.middlewares.append(auth_middleware)

    app.router.add_post("/v1/chat/completions", handle_chat_completions)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/v1/capabilities", handle_capabilities)
    app.router.add_get("/health", handle_health)
    return app
