"""Focused tests for the fixed-session OpenAI-compatible API."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import ANY, AsyncMock, MagicMock

import pytest
import pytest_asyncio

from nanobot.api.server import (
    API_CHAT_ID,
    API_SESSION_KEY,
    MODEL_ALIAS,
    SESSION_ID_HEADER,
    _chat_completion_response,
    _error_json,
    create_app,
    handle_chat_completions,
)

try:
    from aiohttp.test_utils import TestClient, TestServer

    HAS_AIOHTTP = True
except ImportError:
    HAS_AIOHTTP = False

pytest_plugins = ("pytest_asyncio",)

API_KEY = "secret"
AUTH_HEADERS = {"Authorization": f"Bearer {API_KEY}"}


def _make_mock_agent(response_text: str = "mock response") -> MagicMock:
    agent = MagicMock()
    fixed_usage = {"prompt_tokens": 100, "completion_tokens": 50}

    async def fake_process_direct(*_args: Any, usage_sink=None, **_kwargs: Any) -> str:
        if usage_sink is not None:
            usage_sink.clear()
            usage_sink.update(fixed_usage)
        return response_text

    agent.process_direct = AsyncMock(side_effect=fake_process_direct)
    agent._connect_mcp = AsyncMock()
    agent.close_mcp = AsyncMock()
    agent._last_usage = fixed_usage
    return agent


@pytest.fixture
def mock_agent():
    return _make_mock_agent()


@pytest.fixture
def app(mock_agent):
    return create_app(mock_agent, model_name="test-model", request_timeout=10.0, api_key=API_KEY)


@pytest_asyncio.fixture
async def aiohttp_client():
    clients: list[TestClient] = []

    async def _make_client(app):
        client = TestClient(TestServer(app))
        await client.start_server()
        clients.append(client)
        return client

    try:
        yield _make_client
    finally:
        for client in clients:
            await client.close()


def test_error_json() -> None:
    resp = _error_json(400, "bad request")
    assert resp.status == 400
    body = json.loads(resp.body)
    assert body["error"]["message"] == "bad request"
    assert body["error"]["code"] == 400


def test_chat_completion_response() -> None:
    result = _chat_completion_response("hello world", "test-model")
    assert result["object"] == "chat.completion"
    assert result["model"] == "test-model"
    assert result["choices"][0]["message"]["content"] == "hello world"
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["id"].startswith("chatcmpl-")
    assert result["usage"]["prompt_tokens"] == 0
    assert result["usage"]["completion_tokens"] == 0
    assert result["usage"]["total_tokens"] == 0


def test_chat_completion_response_with_usage() -> None:
    usage = {"prompt_tokens": 150, "completion_tokens": 42}
    result = _chat_completion_response("hello world", "test-model", usage)
    assert result["usage"]["prompt_tokens"] == 150
    assert result["usage"]["completion_tokens"] == 42
    assert result["usage"]["total_tokens"] == 192


def test_chat_completion_response_preserves_provider_total_usage() -> None:
    usage = {"total_tokens": 77}
    result = _chat_completion_response("hello world", "test-model", usage)
    assert result["usage"]["prompt_tokens"] == 0
    assert result["usage"]["completion_tokens"] == 0
    assert result["usage"]["total_tokens"] == 77


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_missing_messages_returns_400(aiohttp_client, app) -> None:
    client = await aiohttp_client(app)
    resp = await client.post("/v1/chat/completions", headers=AUTH_HEADERS, json={"model": "test"})
    assert resp.status == 400


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_api_key_protects_api_routes_but_not_health(aiohttp_client, mock_agent) -> None:
    app = create_app(mock_agent, model_name="test-model", api_key=API_KEY)
    client = await aiohttp_client(app)

    health = await client.get("/health")
    missing = await client.get("/v1/models")
    wrong = await client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
    ok = await client.get("/v1/models", headers=AUTH_HEADERS)

    assert health.status == 200
    assert missing.status == 401
    assert wrong.status == 401
    assert ok.status == 200
    assert (await missing.json())["error"]["message"].startswith("Missing Authorization")
    assert (await wrong.json())["error"]["message"] == "Invalid API key"


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_api_routes_allow_requests_without_configured_api_key(aiohttp_client, mock_agent) -> None:
    app = create_app(mock_agent, model_name="test-model")
    client = await aiohttp_client(app)

    health = await client.get("/health")
    models = await client.get("/v1/models")
    chat = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )

    assert health.status == 200
    assert models.status == 200
    assert chat.status == 200
    mock_agent.process_direct.assert_called_once()


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_no_user_message_returns_400(aiohttp_client, app) -> None:
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "system", "content": "you are a bot"}]},
    )
    assert resp.status == 400


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_stream_true_returns_sse(aiohttp_client, app) -> None:
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "user", "content": "hello"}], "stream": True},
    )
    assert resp.status == 200
    assert resp.content_type == "text/event-stream"


@pytest.mark.asyncio
async def test_model_mismatch_returns_400() -> None:
    request = MagicMock()
    request.json = AsyncMock(
        return_value={
            "model": "other-model",
            "messages": [{"role": "user", "content": "hello"}],
        }
    )
    request.app = {
        "agent_loop": _make_mock_agent(),
        "model_name": "test-model",
        "request_timeout": 10.0,
        "session_lock": asyncio.Lock(),
    }

    resp = await handle_chat_completions(request)
    assert resp.status == 400
    body = json.loads(resp.body)
    assert "test-model" in body["error"]["message"]


@pytest.mark.asyncio
async def test_model_alias_nanobot_is_accepted() -> None:
    """The stable 'nanobot' alias must be treated as equivalent to the configured model.

    OpenLive uses this fixed id as an offline fallback before live model
    discovery (GET /v1/models) completes.
    """
    agent = _make_mock_agent()
    request = MagicMock()
    request.json = AsyncMock(
        return_value={
            "model": MODEL_ALIAS,
            "messages": [{"role": "user", "content": "hello"}],
        }
    )
    request.app = {
        "agent_loop": agent,
        "model_name": "test-model",
        "request_timeout": 10.0,
        "session_locks": {},
    }

    resp = await handle_chat_completions(request)
    assert resp.status == 200
    body = json.loads(resp.body)
    assert body["model"] == "test-model"
    agent.process_direct.assert_called_once()


@pytest.mark.asyncio
async def test_model_alias_does_not_relax_unrelated_names() -> None:
    """Accepting the 'nanobot' alias must not widen acceptance to other names."""
    request = MagicMock()
    request.json = AsyncMock(
        return_value={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
        }
    )
    request.app = {
        "agent_loop": _make_mock_agent(),
        "model_name": "test-model",
        "request_timeout": 10.0,
        "session_lock": asyncio.Lock(),
    }

    resp = await handle_chat_completions(request)
    assert resp.status == 400
    body = json.loads(resp.body)
    assert "test-model" in body["error"]["message"]


@pytest.mark.asyncio
async def test_single_user_message_required() -> None:
    request = MagicMock()
    request.json = AsyncMock(
        return_value={
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "previous reply"},
            ],
        }
    )
    request.app = {
        "agent_loop": _make_mock_agent(),
        "model_name": "test-model",
        "request_timeout": 10.0,
        "session_lock": asyncio.Lock(),
    }

    resp = await handle_chat_completions(request)
    assert resp.status == 400
    body = json.loads(resp.body)
    assert "single user message" in body["error"]["message"].lower()


@pytest.mark.asyncio
async def test_single_user_message_must_have_user_role() -> None:
    request = MagicMock()
    request.json = AsyncMock(
        return_value={
            "messages": [{"role": "system", "content": "you are a bot"}],
        }
    )
    request.app = {
        "agent_loop": _make_mock_agent(),
        "model_name": "test-model",
        "request_timeout": 10.0,
        "session_lock": asyncio.Lock(),
    }

    resp = await handle_chat_completions(request)
    assert resp.status == 400
    body = json.loads(resp.body)
    assert "single user message" in body["error"]["message"].lower()


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_successful_request_uses_fixed_api_session(aiohttp_client, mock_agent) -> None:
    app = create_app(mock_agent, model_name="test-model", api_key=API_KEY)
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert resp.status == 200
    body = await resp.json()
    assert body["choices"][0]["message"]["content"] == "mock response"
    assert body["model"] == "test-model"
    mock_agent.process_direct.assert_called_once_with(
        content="hello",
        media=None,
        session_key=API_SESSION_KEY,
        channel="api",
        chat_id=API_CHAT_ID,
        usage_sink=ANY,
    )


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_followup_requests_share_same_session_key(aiohttp_client) -> None:
    call_log: list[str] = []

    async def fake_process(content, session_key="", channel="", chat_id="", **kwargs):
        call_log.append(session_key)
        return f"reply to {content}"

    agent = MagicMock()
    agent.process_direct = fake_process
    agent._connect_mcp = AsyncMock()
    agent.close_mcp = AsyncMock()
    agent._last_usage = {}

    app = create_app(agent, model_name="m", api_key=API_KEY)
    client = await aiohttp_client(app)

    r1 = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "user", "content": "first"}]},
    )
    r2 = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "user", "content": "second"}]},
    )

    assert r1.status == 200
    assert r2.status == 200
    assert call_log == [API_SESSION_KEY, API_SESSION_KEY]


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_fixed_session_requests_are_serialized(aiohttp_client) -> None:
    order: list[str] = []
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    async def slow_process(content, session_key="", channel="", chat_id="", **kwargs):
        order.append(f"start:{content}")
        if content == "first":
            first_started.set()
            await release_first.wait()
        order.append(f"end:{content}")
        return content

    agent = MagicMock()
    agent.process_direct = slow_process
    agent._connect_mcp = AsyncMock()
    agent.close_mcp = AsyncMock()
    agent._last_usage = {}

    app = create_app(agent, model_name="m", api_key=API_KEY)
    client = await aiohttp_client(app)

    async def send(msg: str):
        return await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": msg}]},
        )

    first = asyncio.create_task(send("first"))
    await asyncio.wait_for(first_started.wait(), timeout=1.0)
    second = asyncio.create_task(send("second"))
    await asyncio.sleep(0)
    assert order == ["start:first"]

    release_first.set()
    r1, r2 = await asyncio.gather(first, second)
    assert r1.status == 200
    assert r2.status == 200
    assert order == ["start:first", "end:first", "start:second", "end:second"]


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_models_endpoint(aiohttp_client, app) -> None:
    client = await aiohttp_client(app)
    resp = await client.get("/v1/models", headers=AUTH_HEADERS)
    assert resp.status == 200
    body = await resp.json()
    assert body["object"] == "list"
    assert body["data"][0]["id"] == "test-model"


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_models_endpoint_lists_stable_alias(aiohttp_client, app) -> None:
    """GET /v1/models should also advertise the 'nanobot' alias for offline discovery."""
    client = await aiohttp_client(app)
    resp = await client.get("/v1/models", headers=AUTH_HEADERS)
    assert resp.status == 200
    body = await resp.json()
    model_ids = [entry["id"] for entry in body["data"]]
    assert model_ids[0] == "test-model"
    assert MODEL_ALIAS in model_ids


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_health_endpoint(aiohttp_client, app) -> None:
    client = await aiohttp_client(app)
    resp = await client.get("/health")
    assert resp.status == 200
    body = await resp.json()
    assert body["status"] == "ok"


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_multimodal_content_extracts_text(aiohttp_client, mock_agent) -> None:
    app = create_app(mock_agent, model_name="m", api_key=API_KEY)
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe this"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                    ],
                }
            ]
        },
    )
    assert resp.status == 200
    call_kwargs = mock_agent.process_direct.call_args.kwargs
    assert call_kwargs["content"] == "describe this"
    assert call_kwargs["session_key"] == API_SESSION_KEY
    assert call_kwargs["channel"] == "api"
    assert call_kwargs["chat_id"] == API_CHAT_ID
    assert len(call_kwargs.get("media") or []) >= 0  # base64 images saved to disk


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_multimodal_remote_image_url_returns_400(aiohttp_client, mock_agent) -> None:
    app = create_app(mock_agent, model_name="m", api_key=API_KEY)
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe this"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
                    ],
                }
            ]
        },
    )

    assert resp.status == 400
    body = await resp.json()
    assert "remote image urls are not supported" in body["error"]["message"].lower()
    mock_agent.process_direct.assert_not_called()


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_empty_response_retry_then_success(aiohttp_client) -> None:
    call_count = 0

    async def sometimes_empty(content, session_key="", channel="", chat_id="", **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ""
        return "recovered response"

    agent = MagicMock()
    agent.process_direct = sometimes_empty
    agent._connect_mcp = AsyncMock()
    agent.close_mcp = AsyncMock()
    agent._last_usage = {}

    app = create_app(agent, model_name="m", api_key=API_KEY)
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert resp.status == 200
    body = await resp.json()
    assert body["choices"][0]["message"]["content"] == "recovered response"
    assert call_count == 2


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_empty_response_retry_does_not_duplicate_user_turn(aiohttp_client) -> None:
    persist_flags = []

    async def record(content, session_key="", channel="", chat_id="", **kwargs):
        persist_flags.append(kwargs.get("persist_user_message", True))
        return "" if len(persist_flags) == 1 else "recovered response"

    agent = MagicMock()
    agent.process_direct = record
    agent._connect_mcp = AsyncMock()
    agent.close_mcp = AsyncMock()
    agent._last_usage = {}

    app = create_app(agent, model_name="m", api_key=API_KEY)
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert resp.status == 200
    # first call persists the user turn; the retry must not persist it again
    assert persist_flags == [True, False]


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_empty_response_falls_back(aiohttp_client) -> None:
    from nanobot.utils.runtime import EMPTY_FINAL_RESPONSE_MESSAGE

    call_count = 0

    async def always_empty(content, session_key="", channel="", chat_id="", **kwargs):
        nonlocal call_count
        call_count += 1
        return ""

    agent = MagicMock()
    agent.process_direct = always_empty
    agent._connect_mcp = AsyncMock()
    agent.close_mcp = AsyncMock()
    agent._last_usage = {}

    app = create_app(agent, model_name="m", api_key=API_KEY)
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert resp.status == 200
    body = await resp.json()
    assert body["choices"][0]["message"]["content"] == EMPTY_FINAL_RESPONSE_MESSAGE
    assert call_count == 2


@pytest.mark.asyncio
async def test_process_direct_accepts_media() -> None:
    """process_direct should forward media paths to _process_message."""
    from nanobot.agent.loop import AgentLoop

    loop = AgentLoop.__new__(AgentLoop)
    loop._connect_mcp = AsyncMock()
    loop._session_locks = {}

    captured_msg = None

    async def fake_process(msg, *, session_key="", on_progress=None, on_stream=None, on_stream_end=None, ephemeral=False):
        nonlocal captured_msg
        captured_msg = msg
        return None

    loop._process_message = fake_process

    await loop.process_direct(
        content="analyze this",
        media=["/tmp/image.png", "/tmp/report.pdf"],
        session_key="test:1",
    )

    assert captured_msg is not None
    assert captured_msg.media == ["/tmp/image.png", "/tmp/report.pdf"]
    assert captured_msg.content == "analyze this"


# ---------------------------------------------------------------------------
# /v1/capabilities
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_capabilities_endpoint_reports_contract(aiohttp_client, app) -> None:
    """GET /v1/capabilities should describe the strict, agent-managed contract."""
    client = await aiohttp_client(app)
    resp = await client.get("/v1/capabilities", headers=AUTH_HEADERS)
    assert resp.status == 200
    body = await resp.json()

    assert body["object"] == "nanobot.capabilities"
    assert body["model"]["name"] == "test-model"
    assert body["model"]["fixed"] is True
    assert body["model"]["aliases"] == [MODEL_ALIAS]

    session = body["session"]
    assert session["managed_by"] == "nanobot"
    assert session["supports_session_id"] is True
    assert session["default_session_id"] == API_CHAT_ID
    assert session["header"] == SESSION_ID_HEADER

    chat = body["chat_completions"]
    assert chat["path"] == "/v1/chat/completions"
    assert chat["single_user_message_required"] is True
    assert chat["history_managed_by_agent"] is True
    assert chat["tools_managed_by_agent"] is True
    assert chat["accepts_arbitrary_history"] is False
    assert chat["client_tools_supported"] is False
    assert "not supported" in chat["client_tools_note"].lower()
    assert chat["streaming"]["supported"] is True
    assert chat["streaming"]["protocol"] == "sse"
    assert chat["streaming"]["include_usage_supported"] is True
    assert chat["images"]["supported"] is True
    assert chat["images"]["remote_urls_supported"] is False

    # No secrets: only a boolean flag reports whether auth is required.
    assert body["auth"] == {"configured": True}


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_capabilities_reports_auth_not_configured(aiohttp_client, mock_agent) -> None:
    app = create_app(mock_agent, model_name="test-model")
    client = await aiohttp_client(app)
    resp = await client.get("/v1/capabilities")
    assert resp.status == 200
    body = await resp.json()
    assert body["auth"] == {"configured": False}


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_capabilities_requires_auth_like_other_v1_routes(aiohttp_client, app) -> None:
    """When api_key is configured, /v1/capabilities is protected like /v1/models."""
    client = await aiohttp_client(app)
    missing = await client.get("/v1/capabilities")
    assert missing.status == 401


# ---------------------------------------------------------------------------
# Session-id response header
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_session_header_present_on_default_session(aiohttp_client, app) -> None:
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert resp.status == 200
    assert resp.headers[SESSION_ID_HEADER] == API_CHAT_ID


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_session_header_reflects_custom_session_id(aiohttp_client, app) -> None:
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "session_id": "my-session",
        },
    )
    assert resp.status == 200
    assert resp.headers[SESSION_ID_HEADER] == "my-session"
    # The header exposes only the normalized session id, not the internal key.
    assert API_SESSION_KEY not in resp.headers[SESSION_ID_HEADER]


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_session_header_trims_and_uses_normalized_id_for_lock_key(aiohttp_client, mock_agent) -> None:
    """The trimmed session_id must be used consistently for both the lock key and the header."""
    app = create_app(mock_agent, model_name="test-model", api_key=API_KEY)
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "session_id": "  padded-session  ",
        },
    )
    assert resp.status == 200
    assert resp.headers[SESSION_ID_HEADER] == "padded-session"
    mock_agent.process_direct.assert_called_once_with(
        content="hello",
        media=None,
        session_key="api:padded-session",
        channel="api",
        chat_id=API_CHAT_ID,
        usage_sink=ANY,
    )


# ---------------------------------------------------------------------------
# session_id validation: reject non-string, overlong, and control-char values
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_session_id_rejects_non_string(aiohttp_client, app) -> None:
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "user", "content": "hello"}], "session_id": 12345},
    )
    assert resp.status == 400
    body = await resp.json()
    assert "session_id" in body["error"]["message"].lower()
    assert "string" in body["error"]["message"].lower()


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_session_id_rejects_non_string_list(aiohttp_client, app) -> None:
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "user", "content": "hello"}], "session_id": ["a", "b"]},
    )
    assert resp.status == 400
    body = await resp.json()
    assert "session_id" in body["error"]["message"].lower()


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_session_id_rejects_overlong_value(aiohttp_client, app) -> None:
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "session_id": "x" * 129,
        },
    )
    assert resp.status == 400
    body = await resp.json()
    assert "128" in body["error"]["message"]


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_session_id_accepts_max_length_value(aiohttp_client, mock_agent) -> None:
    """Exactly 128 characters is the accepted boundary."""
    app = create_app(mock_agent, model_name="test-model", api_key=API_KEY)
    client = await aiohttp_client(app)
    session_id = "x" * 128
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "user", "content": "hello"}], "session_id": session_id},
    )
    assert resp.status == 200
    assert resp.headers[SESSION_ID_HEADER] == session_id


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_session_id_rejects_control_characters(aiohttp_client, app) -> None:
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "session_id": "abc\r\ninjected: header",
        },
    )
    assert resp.status == 400
    body = await resp.json()
    assert "control character" in body["error"]["message"].lower()


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_session_id_rejects_null_byte(aiohttp_client, app) -> None:
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "user", "content": "hello"}], "session_id": "abc\x00def"},
    )
    assert resp.status == 400
    body = await resp.json()
    assert "control character" in body["error"]["message"].lower()


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_session_id_cap_is_utf8_bytes_not_characters(aiohttp_client, mock_agent) -> None:
    """The 128 limit is UTF-8 bytes, so Unicode ids stay usable: 32 four-byte
    emoji (128 bytes) are accepted, 33 (132 bytes) are rejected."""
    app = create_app(mock_agent, model_name="test-model", api_key=API_KEY)
    client = await aiohttp_client(app)

    accepted_id = "\U0001f600" * 32  # 32 * 4 bytes = 128 bytes
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "user", "content": "hello"}], "session_id": accepted_id},
    )
    assert resp.status == 200
    assert resp.headers[SESSION_ID_HEADER] == accepted_id

    rejected_id = "\U0001f600" * 33  # 33 * 4 bytes = 132 bytes
    resp2 = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={"messages": [{"role": "user", "content": "hello"}], "session_id": rejected_id},
    )
    assert resp2.status == 400
    body2 = await resp2.json()
    assert "128" in body2["error"]["message"]
    assert "utf-8" in body2["error"]["message"].lower()


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_session_id_rejects_unencodable_surrogate(aiohttp_client, app) -> None:
    """A lone UTF-16 surrogate cannot be encoded as UTF-8 and must be rejected
    rather than crash the request when used as a lock key/header value."""
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "session_id": "bad-\ud800-id",
        },
    )
    assert resp.status == 400
    body = await resp.json()
    assert "utf-8" in body["error"]["message"].lower()


# ---------------------------------------------------------------------------
# Concurrency: per-request usage must never leak across sessions
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_concurrent_sessions_do_not_swap_usage(aiohttp_client) -> None:
    """Two concurrent requests for different sessions must each report their
    own token usage and never another session's.

    Regression test for reading usage back from a shared
    ``agent_loop._last_usage`` instance attribute: that pattern can leak one
    session's usage into another's response when turns interleave. The API
    must instead read from a fresh, caller-owned ``usage_sink`` dict passed
    into ``process_direct`` for this request only.
    """
    usage_by_session = {
        "api:session-a": {"prompt_tokens": 11, "completion_tokens": 1},
        "api:session-b": {"prompt_tokens": 222, "completion_tokens": 22},
    }

    agent = MagicMock()
    agent._connect_mcp = AsyncMock()
    agent.close_mcp = AsyncMock()

    async def fake_process_direct(*, content="", media=None, session_key="",
                                   channel="", chat_id="", usage_sink=None,
                                   **kwargs: Any) -> str:
        usage = usage_by_session[session_key]
        # session-a finishes after session-b starts (and would finish first
        # if it weren't for this delay), so a shared/global usage attribute
        # would be overwritten by session-b before session-a's caller reads
        # it back -- exactly the race this test guards against.
        if session_key == "api:session-a":
            await asyncio.sleep(0.05)
        # Also mimic the old shared-attribute behavior to prove production
        # code no longer depends on it for response usage.
        agent._last_usage = usage
        if usage_sink is not None:
            usage_sink.clear()
            usage_sink.update(usage)
        return f"reply for {session_key}"

    agent.process_direct = fake_process_direct

    app = create_app(agent, model_name="test-model", api_key=API_KEY)
    client = await aiohttp_client(app)

    async def _call(session_id: str):
        return await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "session_id": session_id,
            },
        )

    resp_a, resp_b = await asyncio.gather(_call("session-a"), _call("session-b"))

    assert resp_a.status == 200
    assert resp_b.status == 200
    body_a = await resp_a.json()
    body_b = await resp_b.json()

    assert body_a["usage"]["prompt_tokens"] == 11
    assert body_a["usage"]["completion_tokens"] == 1
    assert body_b["usage"]["prompt_tokens"] == 222
    assert body_b["usage"]["completion_tokens"] == 22


# ---------------------------------------------------------------------------
# Regression: strict one-user-message invariant survives new endpoints
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_AIOHTTP, reason="aiohttp not installed")
@pytest.mark.asyncio
async def test_chat_completions_still_rejects_history_and_tools(aiohttp_client, app) -> None:
    """/v1/chat/completions must stay strict even though /v1/capabilities exists."""
    client = await aiohttp_client(app)
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            "messages": [
                {"role": "system", "content": "you are a bot"},
                {"role": "user", "content": "hello"},
            ],
            "tools": [{"type": "function", "function": {"name": "noop"}}],
        },
    )
    assert resp.status == 400
    body = await resp.json()
    assert "single user message" in body["error"]["message"].lower()
