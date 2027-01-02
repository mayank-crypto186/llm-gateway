import asyncio
import json
import time
import types
from contextlib import asynccontextmanager
from decimal import Decimal

import httpx
import pytest
import pytest_asyncio
import respx

from app.config import settings
from app.provider_keys import KeyPool, load_provider_keys
from app.security import hash_api_key
from tools.fake_provider.main import create_app as fake_provider_app
from app.main import app, require_api_key
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.breaker import BreakerConfig, InMemoryBreakerStore, State
from app.router import build_router, load_router
from app.routing import build_routing
from app.pricing import build_prices, load_prices
from app import pricing
from datetime import date
from app.cache import ExactCache
from tests.helpers.fake_redis import FakeRedis

GROQ_BASE = "https://api.groq.com/openai/v1"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_PATH = "/v1beta/models/gemini-e2e"
SSE_HEADERS = {"content-type": "text/event-stream"}

_503 = {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}}

E2E_ROUTES = {
    "models": {"gemini-e2e": "gemini", "llama-e2e": "groq"},
    "groups": {
        "e2e-chain": [
            {"provider": "gemini", "model": "gemini-e2e"},
            {"provider": "groq", "model": "llama-e2e"},
        ],
        "e2e-groq-first": [
            {"provider": "groq", "model": "llama-e2e"},
            {"provider": "gemini", "model": "gemini-e2e"},
        ],
    },
}

E2E_ROUTING = {
    "routes": {
        "auto-e2e": {
            "default": "strong",
            "tiers": {"cheap": "llama-e2e", "strong": "gemini-e2e"},
            "rules": [
                {"name": "short", "tier": "cheap", "when": {"max_chars": 50, "contains_none": ["code"]}}
            ],
        },
        "auto-chain": {
            "default": "strong",
            "tiers": {"cheap": "e2e-groq-first", "strong": "e2e-chain"},
            "rules": [{"name": "always-cheap", "tier": "cheap", "when": {"min_chars": 0}}],
        },
    }
}

E2E_PRICES = {
    "models": {
        "gemini-e2e": {
            "provider": "gemini",
            "input": 1.0,
            "cached_input": 0.10,
            "output": 4.0,
            "as_of": "2026-12-01",
            "source": "https://example.com/pricing",
        },
        "llama-e2e": {
            "provider": "groq",
            "input": 0.5,
            "cached_input": 0.25,
            "output": 1.0,
            "as_of": "2026-12-01",
            "source": "https://example.com/pricing",
        },
    }
}

# ---------- app/client setup ----------
class RecordingUsageLogger:
    def __init__(self):
        self.records = []

    def log(self, record):
        self.records.append(record)
        return True


@asynccontextmanager
async def make_client(authenticated: bool):
    """Run the real app in-process, with providers pointed at mocked upstreams.

    The lifespan (and so the database) is not started; providers are set up
    directly. When `authenticated` is True the API-key check is bypassed,
    since key validation is covered by the auth tests.
    """
    app.state.providers = {
        "groq": GroqProvider(
            api_key="test-groq-key",
            base_url=GROQ_BASE,
        ),
        "gemini": GeminiProvider(
            api_key="test-gemini-key",
            base_url=GEMINI_BASE,
        ),
    }

    app.state.router = build_router(E2E_ROUTES, {"groq", "gemini"})
    app.state.routing = build_routing(E2E_ROUTING, app.state.router)
    app.state.prices = build_prices(E2E_PRICES, {"groq", "gemini"})
    app.state.usage_logger = RecordingUsageLogger()
    app.state.cache = None
    app.state.breaker_store = InMemoryBreakerStore()

    if authenticated:
        app.dependency_overrides[require_api_key] = lambda: types.SimpleNamespace(id="key-e2e")

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            yield client

    finally:
        app.state.routing = None
        app.state.usage_logger = None
        app.state.cache = None
        app.dependency_overrides.clear()
        for provider in app.state.providers.values():
            await provider.aclose()

@pytest.fixture
def breaker_settings(monkeypatch):
    monkeypatch.setattr(settings, "breaker_enabled", True)
    monkeypatch.setattr(settings, "breaker_failure_threshold", 3)
    monkeypatch.setattr(settings, "breaker_cooldown_seconds", 30.0)
    monkeypatch.setattr(settings, "breaker_probe_lease_seconds", 90.0)
    monkeypatch.setattr(settings, "retry_max_retries", 2)


@pytest_asyncio.fixture
async def client(breaker_settings):
    async with make_client(authenticated=True) as c:
        yield c


@pytest_asyncio.fixture
async def anon_client(breaker_settings):
    async with make_client(authenticated=False) as c:
        yield c


# ---------- upstream payload helpers ----------
def messages(text: str = "hi") -> list[dict]:
    return [{"role": "user", "content": text}]


def gemini_chat_body(text: str = "Hello!") -> dict:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 2,
            "totalTokenCount": 7,
        },
    }


def gemini_event(text=None, finish=None) -> str:
    cand = {}
    if text is not None:
        cand["content"] = {"role": "model", "parts": [{"text": text}]}
    if finish:
        cand["finishReason"] = finish
    return json.dumps({"candidates": [cand]})


def groq_chat_body(text: str = "Hello from Groq!") -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "llama-e2e",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
    }


def groq_event(content=None, finish=None) -> str:
    delta = {} if content is None else {"content": content}
    return json.dumps(
        {
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "llama-e2e",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
    )


def sse_body(*events: str) -> bytes:
    return "".join(f"data: {e}\n\n" for e in events).encode()


def parse_sse(text: str) -> list[str]:
    return [b[len("data: "):] for b in text.split("\n\n") if b.startswith("data: ")]


def stream_text(events: list[str]) -> str:
    out = ""
    for e in events:
        if e == "[DONE]":
            continue
        for choice in json.loads(e).get("choices", []):
            out += choice["delta"].get("content") or ""
    return out


# ---------- auth ----------
@pytest.mark.asyncio
async def test_chat_requires_api_key(anon_client):
    resp = await anon_client.post(
        "/v1/chat/completions", json={"model": "gemini-e2e", "messages": messages()}
    )
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "missing_api_key"


# ---------- non-streaming, routed by model name ----------
@pytest.mark.asyncio
@respx.mock
async def test_non_streaming_routes_to_gemini(client):
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "gemini-e2e", "messages": messages()}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["content"] == "Hello!"
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["usage"]["total_tokens"] == 7
    assert route.called


@pytest.mark.asyncio
@respx.mock
async def test_non_streaming_routes_to_groq(client):
    route = respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=groq_chat_body())
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "llama-e2e", "messages": messages()}
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "Hello from Groq!"
    assert route.called


# ---------- streaming ----------
@pytest.mark.asyncio
@respx.mock
async def test_streaming_gemini_end_to_end(client):
    body = sse_body(gemini_event("Hel"), gemini_event("lo", "STOP"))
    respx.route(method="POST", path=f"{GEMINI_PATH}:streamGenerateContent").mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "gemini-e2e", "messages": messages(), "stream": True},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(resp.text)
    assert events[-1] == "[DONE]"
    assert stream_text(events) == "Hello"
    last_chunk = json.loads(events[-2])
    assert last_chunk["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
@respx.mock
async def test_streaming_groq_end_to_end(client):
    body = sse_body(
        groq_event("Hel"), groq_event("lo"), groq_event(None, "stop"), "[DONE]"
    )
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "llama-e2e", "messages": messages(), "stream": True},
    )
    assert resp.status_code == 200
    events = parse_sse(resp.text)
    assert events[-1] == "[DONE]"
    assert stream_text(events) == "Hello"


@pytest.mark.asyncio
@respx.mock
async def test_stream_that_ends_early_reports_error_without_done(client):
    # Provider sends some text, then closes without a finish reason.
    body = sse_body(gemini_event("Hel"))
    respx.route(method="POST", path=f"{GEMINI_PATH}:streamGenerateContent").mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "gemini-e2e", "messages": messages(), "stream": True},
    )
    assert resp.status_code == 200  # headers were already sent
    events = parse_sse(resp.text)
    assert "[DONE]" not in events
    assert json.loads(events[-1])["error"]["code"] == "stream_truncated"


# ---------- errors ----------
@pytest.mark.asyncio
@respx.mock
async def test_provider_503_before_stream_returns_json_error(client):
    respx.route(method="POST", path=f"{GEMINI_PATH}:streamGenerateContent").mock(
        return_value=httpx.Response(503, json=_503)
    )
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "gemini-e2e", "messages": messages(), "stream": True},
    )
    assert resp.status_code == 502
    assert resp.headers["content-type"].startswith("application/json")
    assert resp.json()["error"]["code"] == "provider_error"


@pytest.mark.asyncio
async def test_unsupported_message_role_returns_400(client):
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "gemini-e2e",
            "messages": [{"role": "tool", "content": "x"}],
        },
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "unsupported_message_role"


@pytest.mark.asyncio
async def test_missing_model_is_rejected(client):
    resp = await client.post("/v1/chat/completions", json={"messages": messages()})
    # Person B's error handlers may map validation errors to 400 or 422.
    assert resp.status_code in (400, 422)


# ---------- retries ----------
@pytest.mark.asyncio
@respx.mock
async def test_non_streaming_request_is_retried_after_a_503(client):
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        side_effect=[
            httpx.Response(503, json=_503),
            httpx.Response(200, json=gemini_chat_body("Recovered")),
        ]
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "gemini-e2e", "messages": messages()}
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "Recovered"
    assert route.call_count == 2


@pytest.mark.asyncio
@respx.mock
async def test_client_errors_are_not_retried(client):
    err = {"error": {"code": 400, "message": "bad request", "status": "INVALID_ARGUMENT"}}
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(400, json=err)
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "gemini-e2e", "messages": messages()}
    )
    assert resp.status_code == 400
    assert route.call_count == 1


@pytest.mark.asyncio
@respx.mock
async def test_gives_up_after_the_configured_number_of_retries(client, monkeypatch):
    monkeypatch.setattr(settings, "retry_max_retries", 1)
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(503, json=_503)
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "gemini-e2e", "messages": messages()}
    )
    assert resp.status_code == 502
    assert resp.json()["error"]["code"] == "provider_error"
    assert route.call_count == 2  # first attempt + 1 retry


@pytest.mark.asyncio
@respx.mock
async def test_stream_is_retried_before_the_first_chunk(client):
    body = sse_body(gemini_event("Hel"), gemini_event("lo", "STOP"))
    route = respx.route(
        method="POST", path=f"{GEMINI_PATH}:streamGenerateContent"
    ).mock(
        side_effect=[
            httpx.Response(503, json=_503),
            httpx.Response(200, content=body, headers=SSE_HEADERS),
        ]
    )
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "gemini-e2e", "messages": messages(), "stream": True},
    )
    assert resp.status_code == 200
    events = parse_sse(resp.text)
    assert stream_text(events) == "Hello"
    assert events[-1] == "[DONE]"
    assert route.call_count == 2


# ---------- fallback ----------
@pytest.mark.asyncio
@respx.mock
async def test_group_falls_back_to_the_next_provider(client):
    gemini = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(503, json=_503)
    )
    groq = respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=groq_chat_body("From the fallback"))
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "e2e-chain", "messages": messages()}
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "From the fallback"
    assert resp.headers["x-gateway-provider"] == "groq"
    assert resp.headers["x-gateway-fallbacks"] == "1"
    assert gemini.call_count == settings.retry_max_retries + 1  # retried first
    assert groq.call_count == 1


@pytest.mark.asyncio
@respx.mock
async def test_client_error_in_a_group_does_not_fall_back(client):
    err = {"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}}
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(400, json=err)
    )
    groq = respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=groq_chat_body())
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "e2e-chain", "messages": messages()}
    )
    assert resp.status_code == 400
    assert not groq.called


@pytest.mark.asyncio
@respx.mock
async def test_all_providers_failing_returns_the_last_error(client):
    gemini = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(503, json=_503)
    )
    groq = respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(503, json={"error": {"message": "down"}})
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "e2e-chain", "messages": messages()}
    )
    assert resp.status_code == 502
    body = resp.json()["error"]
    assert body["code"] == "provider_error"
    assert body["provider"] == "groq"  # the last provider tried
    assert gemini.called and groq.called


@pytest.mark.asyncio
@respx.mock
async def test_stream_falls_back_before_the_first_chunk(client):
    gemini = respx.route(
        method="POST", path=f"{GEMINI_PATH}:streamGenerateContent"
    ).mock(return_value=httpx.Response(503, json=_503))
    body = sse_body(
        groq_event("Hel"), groq_event("lo"), groq_event(None, "stop"), "[DONE]"
    )
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "e2e-chain", "messages": messages(), "stream": True},
    )
    assert resp.status_code == 200
    assert resp.headers["x-gateway-provider"] == "groq"
    assert resp.headers["x-gateway-fallbacks"] == "1"
    events = parse_sse(resp.text)
    assert stream_text(events) == "Hello"
    assert events[-1] == "[DONE]"
    assert gemini.called


@pytest.mark.asyncio
@respx.mock
async def test_unknown_model_is_404_and_reaches_no_provider(client):
    gemini = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body())
    )
    groq = respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=groq_chat_body())
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "no-such-model", "messages": messages()}
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "model_not_found"
    assert not gemini.called and not groq.called


@pytest.mark.asyncio
@respx.mock
async def test_direct_model_still_works_with_no_fallbacks(client):
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Direct"))
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "gemini-e2e", "messages": messages()}
    )
    assert resp.status_code == 200
    assert resp.headers["x-gateway-provider"] == "gemini"
    assert resp.headers["x-gateway-fallbacks"] == "0"

@pytest.mark.asyncio
async def test_models_matches_routing_config(client):
    resp = await client.get("/v1/models")

    assert resp.status_code == 200

    data = resp.json()
    assert data["object"] == "list"

    ids = [model["id"] for model in data["data"]]

    assert ids == app.state.router.names()
    assert set(ids) == {
        "gemini-e2e",
        "llama-e2e",
        "e2e-chain",
        "e2e-groq-first",
    }

    for model_id in ids:
        assert app.state.router.resolve(model_id)
@pytest.mark.asyncio
@respx.mock
async def test_stream_fallback_on_truncated_before_first_chunk(client):
    gemini = respx.route(
        method="POST",
        path=f"{GEMINI_PATH}:streamGenerateContent",
    ).mock(
        return_value=httpx.Response(
            200,
            content=b"",
            headers=SSE_HEADERS,
        )
    )

    body = sse_body(
        groq_event("Recovered"),
        groq_event(None, "stop"),
        "[DONE]",
    )

    groq = respx.post(
        f"{GROQ_BASE}/chat/completions"
    ).mock(
        return_value=httpx.Response(
            200,
            content=body,
            headers=SSE_HEADERS,
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "e2e-chain",
            "messages": messages(),
            "stream": True,
        },
    )

    assert resp.status_code == 200
    assert resp.headers["x-gateway-provider"] == "groq"
    assert resp.headers["x-gateway-model"] == "llama-e2e"
    assert resp.headers["x-gateway-fallbacks"] == "1"

    events = parse_sse(resp.text)

    assert stream_text(events) == "Recovered"
    assert events[-1] == "[DONE]"
    assert gemini.call_count == 1
    assert groq.call_count == 1
@pytest.mark.asyncio
@respx.mock
async def test_stream_does_not_fall_back_after_first_chunk(client):
    gemini = respx.route(
        method="POST",
        path=f"{GEMINI_PATH}:streamGenerateContent",
    ).mock(
        return_value=httpx.Response(
            200,
            content=sse_body(gemini_event("Partial")),
            headers=SSE_HEADERS,
        )
    )

    groq = respx.post(
        f"{GROQ_BASE}/chat/completions"
    ).mock(
        return_value=httpx.Response(
            200,
            content=sse_body(
                groq_event("Fallback"),
                groq_event(None, "stop"),
                "[DONE]",
            ),
            headers=SSE_HEADERS,
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "e2e-chain",
            "messages": messages(),
            "stream": True,
        },
    )

    assert resp.status_code == 200
    assert resp.headers["x-gateway-provider"] == "gemini"
    assert resp.headers["x-gateway-fallbacks"] == "0"

    events = parse_sse(resp.text)

    assert stream_text(events) == "Partial"
    assert "[DONE]" not in events
    assert json.loads(events[-1])["error"]["code"] == "stream_truncated"

    assert gemini.call_count == 1
    assert not groq.called
@pytest.mark.asyncio
@respx.mock
async def test_all_streaming_targets_fail(client):
    gemini = respx.route(
        method="POST",
        path=f"{GEMINI_PATH}:streamGenerateContent",
    ).mock(
        return_value=httpx.Response(
            200,
            content=b"",
            headers=SSE_HEADERS,
        )
    )

    groq = respx.post(
        f"{GROQ_BASE}/chat/completions"
    ).mock(
        return_value=httpx.Response(
            200,
            content=sse_body("[DONE]"),
            headers=SSE_HEADERS,
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "e2e-chain",
            "messages": messages(),
            "stream": True,
        },
    )

    assert resp.status_code == 502
    assert resp.headers["content-type"].startswith("application/json")

    error = resp.json()["error"]

    assert error["code"] == "empty_response"
    assert error["provider"] == "groq"
    assert gemini.call_count == 1
    assert groq.call_count == 1

# ---------- circuit breaker ----------
@pytest.mark.asyncio
@respx.mock
async def test_open_circuit_skips_the_provider_then_recovers(client, monkeypatch):
    monkeypatch.setattr(settings, "retry_max_retries", 2)
    calls = {"gemini": 0}

    def gemini_reply(request):
        calls["gemini"] += 1
        if calls["gemini"] <= 3:
            return httpx.Response(503, json=_503)
        return httpx.Response(200, json=gemini_chat_body("Back"))

    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        side_effect=gemini_reply
    )
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=groq_chat_body("From Groq"))
    )
    body = {"model": "e2e-chain", "messages": messages()}

    first = await client.post("/v1/chat/completions", json=body)
    assert first.headers["x-gateway-provider"] == "groq"
    assert calls["gemini"] == 3  # three attempts opened the circuit

    second = await client.post("/v1/chat/completions", json=body)
    assert second.headers["x-gateway-provider"] == "groq"
    assert calls["gemini"] == 3  # skipped without calling Gemini

    monkeypatch.setattr(settings, "breaker_cooldown_seconds", 0.001)
    await asyncio.sleep(0.01)
    third = await client.post("/v1/chat/completions", json=body)
    assert third.headers["x-gateway-provider"] == "gemini"
    assert third.headers["x-gateway-fallbacks"] == "0"
    assert third.json()["choices"][0]["message"]["content"] == "Back"
    assert calls["gemini"] == 4  # one probe, which closed the circuit
    snapshot = await app.state.breaker_store.snapshot(
        "gemini", BreakerConfig.from_settings(), time.time()
    )
    assert snapshot.state is State.CLOSED
    assert snapshot.consecutive_failures == 0


@pytest.mark.asyncio
@respx.mock
async def test_open_circuit_returns_503_with_retry_after(client, monkeypatch):
    monkeypatch.setattr(settings, "retry_max_retries", 2)
    gemini = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(503, json=_503)
    )
    body = {"model": "gemini-e2e", "messages": messages()}

    first = await client.post("/v1/chat/completions", json=body)
    assert first.status_code == 502
    assert first.json()["error"]["code"] == "provider_error"
    assert gemini.call_count == 3

    second = await client.post("/v1/chat/completions", json=body)
    assert second.status_code == 503
    error = second.json()["error"]
    assert error["code"] == "provider_circuit_open"
    assert error["provider"] == "gemini"
    assert int(second.headers["retry-after"]) >= 1
    assert gemini.call_count == 3  # no further call to the provider


@pytest.mark.asyncio
@respx.mock
async def test_open_circuit_is_skipped_for_streaming_requests(client, monkeypatch):
    monkeypatch.setattr(settings, "retry_max_retries", 2)
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(503, json=_503)
    )
    gemini_stream = respx.route(
        method="POST", path=f"{GEMINI_PATH}:streamGenerateContent"
    ).mock(
        return_value=httpx.Response(
            200,
            content=sse_body(gemini_event("Hel"), gemini_event("lo", "STOP")),
            headers=SSE_HEADERS,
        )
    )
    groq_body = sse_body(
        groq_event("Hel"), groq_event("lo"), groq_event(None, "stop"), "[DONE]"
    )
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, content=groq_body, headers=SSE_HEADERS)
    )

    # Three failed calls open the Gemini circuit (it is one breaker per provider).
    await client.post(
        "/v1/chat/completions", json={"model": "gemini-e2e", "messages": messages()}
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "e2e-chain", "messages": messages(), "stream": True},
    )
    assert resp.status_code == 200
    assert resp.headers["x-gateway-provider"] == "groq"
    assert resp.headers["x-gateway-fallbacks"] == "1"
    assert stream_text(parse_sse(resp.text)) == "Hello"
    assert not gemini_stream.called  # skipped without a request


@pytest.mark.asyncio
@respx.mock
async def test_client_errors_do_not_trip_the_circuit(client):
    for _ in range(6):
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "gemini-e2e", "messages": [{"role": "tool", "content": "x"}]},
        )
        assert resp.status_code == 400
    snapshot = await app.state.breaker_store.snapshot(
        "gemini", BreakerConfig.from_settings(), time.time()
    )
    assert snapshot.state is State.CLOSED
    assert snapshot.consecutive_failures == 0

# ---------- mid-stream failures, end to end ----------
def stream_then_fail(first: bytes, error: Exception):
    async def body():
        yield first
        raise error

    return body()


@pytest.mark.parametrize(
    "error_cls, code",
    [
        (httpx.ReadTimeout, "provider_timeout"),
        (httpx.RemoteProtocolError, "provider_unreachable"),
    ],
)
@pytest.mark.asyncio
@respx.mock
async def test_failure_after_the_first_chunk_is_reported_not_retried(client, error_cls, code):
    body = stream_then_fail(sse_body(gemini_event("Hel")), error_cls("mid-stream failure"))
    gemini = respx.route(
        method="POST", path=f"{GEMINI_PATH}:streamGenerateContent"
    ).mock(return_value=httpx.Response(200, content=body, headers=SSE_HEADERS))
    groq = respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=groq_chat_body())
    )
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "e2e-chain", "messages": messages(), "stream": True},
    )
    assert resp.status_code == 200  # headers were already sent
    assert resp.headers["x-gateway-provider"] == "gemini"
    assert resp.headers["x-gateway-fallbacks"] == "0"
    events = parse_sse(resp.text)
    assert "[DONE]" not in events
    assert stream_text(events[:-1]) == "Hel"  # the text delivered before the failure
    assert json.loads(events[-1])["error"]["code"] == code
    assert gemini.call_count == 1  # not retried
    assert not groq.called  # not redirected


@pytest.mark.asyncio
@respx.mock
async def test_garbled_data_after_the_first_chunk_is_reported(client):
    body = sse_body(gemini_event("Hel")) + b"data: {not json\n\n"
    gemini = respx.route(
        method="POST", path=f"{GEMINI_PATH}:streamGenerateContent"
    ).mock(return_value=httpx.Response(200, content=body, headers=SSE_HEADERS))
    groq = respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=groq_chat_body())
    )
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "e2e-chain", "messages": messages(), "stream": True},
    )
    assert resp.status_code == 200
    events = parse_sse(resp.text)
    assert "[DONE]" not in events
    assert json.loads(events[-1])["error"]["code"] == "invalid_stream_data"
    assert gemini.call_count == 1
    assert not groq.called

# ---------- token usage ----------
@pytest.mark.asyncio
@respx.mock
async def test_provider_reported_usage_is_kept_and_labelled(client):
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "gemini-e2e", "messages": messages()}
    )
    assert resp.status_code == 200
    assert resp.json()["usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "total_tokens": 7,
    }
    assert resp.headers["x-gateway-usage-source"] == "provider"


@pytest.mark.asyncio
@respx.mock
async def test_missing_provider_usage_is_estimated_and_labelled(client):
    body = gemini_chat_body("Hello there friend")
    del body["usageMetadata"]
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=body)
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "gemini-e2e", "messages": messages("hi")}
    )
    assert resp.status_code == 200
    # heuristic (the suite disables tiktoken): prompt 3+1+1+3 = 8, completion 18 bytes -> 5
    assert resp.json()["usage"] == {
        "prompt_tokens": 8,
        "completion_tokens": 5,
        "total_tokens": 13,
    }
    assert resp.headers["x-gateway-usage-source"] == "estimated"

# ---------- cost ----------
@pytest.mark.asyncio
@respx.mock
async def test_priced_response_carries_the_cost(client):
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "gemini-e2e", "messages": messages()}
    )
    assert resp.status_code == 200
    # usage is 5 prompt + 2 completion tokens: 5 * 1.0 / 1e6 + 2 * 4.0 / 1e6
    assert resp.headers["x-gateway-cost-usd"] == "0.0000130000"
    assert resp.headers["x-gateway-usage-source"] == "provider"


@pytest.mark.asyncio
@respx.mock
async def test_cost_uses_the_price_of_the_target_that_answered(client):
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(503, json=_503)
    )
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=groq_chat_body())
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "e2e-chain", "messages": messages()}
    )
    assert resp.status_code == 200
    assert resp.headers["x-gateway-provider"] == "groq"
    # usage is 4 prompt + 3 completion tokens at groq's price: 4 * 0.5 / 1e6 + 3 * 1.0 / 1e6
    assert resp.headers["x-gateway-cost-usd"] == "0.0000050000"


@pytest.mark.asyncio
@respx.mock
async def test_a_model_without_a_price_has_no_cost_header(client):
    app.state.prices = build_prices(
        {"models": {"gemini-e2e": E2E_PRICES["models"]["gemini-e2e"]}}, {"groq", "gemini"}
    )
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=groq_chat_body())
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "llama-e2e", "messages": messages()}
    )
    assert resp.status_code == 200
    assert "x-gateway-cost-usd" not in resp.headers  # unknown price: no cost, not "0"


@pytest.mark.asyncio
@respx.mock
async def test_requests_still_work_without_a_price_table(client):
    app.state.prices = None
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body())
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "gemini-e2e", "messages": messages()}
    )
    assert resp.status_code == 200
    assert "x-gateway-cost-usd" not in resp.headers


# ---------- cached-token cost integration ----------


def mock_cached_usage_response(
    provider,
    cached_tokens,
):
    if provider == "gemini":
        body = gemini_chat_body()

        body["usageMetadata"] = {
            "promptTokenCount": 100,
            "candidatesTokenCount": 20,
            "totalTokenCount": 120,
        }

        if cached_tokens is not None:
            body["usageMetadata"][
                "cachedContentTokenCount"
            ] = cached_tokens

        route = respx.route(
            method="POST",
            path=f"{GEMINI_PATH}:generateContent",
        ).mock(
            return_value=httpx.Response(
                200,
                json=body,
            )
        )

        return "gemini-e2e", route

    body = groq_chat_body()

    body["usage"] = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
    }

    if cached_tokens is not None:
        body["usage"]["prompt_tokens_details"] = {
            "cached_tokens": cached_tokens
        }

    route = respx.post(
        f"{GROQ_BASE}/chat/completions"
    ).mock(
        return_value=httpx.Response(
            200,
            json=body,
        )
    )

    return "llama-e2e", route


@pytest.mark.parametrize(
    "provider, cached_tokens, expected_cost",
    [
        ("gemini", None, "0.0001800000"),
        ("gemini", 0, "0.0001800000"),
        ("gemini", 40, "0.0001440000"),
        ("groq", None, "0.0000700000"),
        ("groq", 0, "0.0000700000"),
        ("groq", 40, "0.0000600000"),
    ],
)
@pytest.mark.asyncio
@respx.mock
async def test_cached_token_cost_end_to_end(
    client,
    provider,
    cached_tokens,
    expected_cost,
):
    model, route = mock_cached_usage_response(
        provider,
        cached_tokens,
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": model,
            "messages": messages(),
        },
    )

    assert resp.status_code == 200

    assert (
        resp.headers["x-gateway-provider"]
        == provider
    )

    assert (
        resp.headers["x-gateway-usage-source"]
        == "provider"
    )

    assert (
        resp.headers["x-gateway-cost-usd"]
        == expected_cost
    )

    usage = resp.json()["usage"]

    assert usage["prompt_tokens"] == 100
    assert usage["completion_tokens"] == 20
    assert usage["total_tokens"] == 120

    if cached_tokens is None:
        assert (
            "prompt_tokens_details"
            not in usage
        )

    else:
        assert (
            usage["prompt_tokens_details"]
            == {"cached_tokens": cached_tokens}
        )

    assert route.call_count == 1


# ---------- malformed cached-token metadata ----------


@pytest.mark.parametrize(
    "provider",
    ["gemini", "groq"],
)
@pytest.mark.parametrize(
    "cached_tokens",
    [-1, 101, True, 2.5],
)
@pytest.mark.asyncio
@respx.mock
async def test_invalid_cached_token_metadata_returns_502(
    client,
    provider,
    cached_tokens,
):
    model, route = mock_cached_usage_response(
        provider,
        cached_tokens,
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": model,
            "messages": messages(),
        },
    )

    assert resp.status_code == 502

    assert (
        resp.json()["error"]["code"]
        == "provider_error"
    )

    assert (
        "x-gateway-cost-usd"
        not in resp.headers
    )

    assert route.call_count == 1


# ---------- cached cost after provider fallback ----------


@pytest.mark.asyncio
@respx.mock
async def test_cached_token_cost_uses_fallback_provider(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "retry_max_retries",
        0,
    )

    gemini = respx.route(
        method="POST",
        path=f"{GEMINI_PATH}:generateContent",
    ).mock(
        return_value=httpx.Response(
            503,
            json=_503,
        )
    )

    _, groq = mock_cached_usage_response(
        "groq",
        40,
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "e2e-chain",
            "messages": messages(),
        },
    )

    assert resp.status_code == 200

    assert (
        resp.headers["x-gateway-provider"]
        == "groq"
    )

    assert (
        resp.headers["x-gateway-model"]
        == "llama-e2e"
    )

    assert (
        resp.headers["x-gateway-fallbacks"]
        == "1"
    )

    assert (
        resp.headers["x-gateway-cost-usd"]
        == "0.0000600000"
    )

    assert (
        resp.json()["usage"]["prompt_tokens_details"]
        == {"cached_tokens": 40}
    )

    assert gemini.call_count == 1
    assert groq.call_count == 1


# ---------- missing cached-input price ----------


@pytest.mark.asyncio
@respx.mock
async def test_cache_hit_without_cached_price_omits_cost(
    client,
    monkeypatch,
):
    groq_price = {
        key: value
        for key, value in E2E_PRICES["models"][
            "llama-e2e"
        ].items()
        if key != "cached_input"
    }

    monkeypatch.setattr(
        app.state,
        "prices",
        build_prices(
            {
                "models": {
                    "llama-e2e": groq_price
                }
            },
            {"gemini", "groq"},
        ),
    )

    model, route = mock_cached_usage_response(
        "groq",
        40,
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": model,
            "messages": messages(),
        },
    )

    assert resp.status_code == 200

    assert (
        "x-gateway-cost-usd"
        not in resp.headers
    )

    assert (
        resp.json()["usage"]["prompt_tokens_details"]
        == {"cached_tokens": 40}
    )

    assert route.call_count == 1


# ---------- removed model compatibility ----------


@pytest.mark.parametrize(
    "removed_model",
    [
        "gemini-3.7-flash",
        "llama-3.1-8b-instant",
    ],
)
@pytest.mark.asyncio
@respx.mock
async def test_removed_model_returns_404(
    client,
    monkeypatch,
    removed_model,
):
    monkeypatch.setattr(
        settings,
        "model_routes_path",
        "",
    )

    monkeypatch.setattr(
        app.state,
        "router",
        load_router(
            {"gemini", "groq"}
        ),
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": removed_model,
            "messages": messages(),
        },
    )

    assert resp.status_code == 404

    assert (
        resp.json()["error"]["code"]
        == "model_not_found"
    )

    assert len(respx.calls) == 0


@pytest.mark.asyncio
async def test_shipped_model_listing_excludes_removed_models(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "model_routes_path",
        "",
    )

    monkeypatch.setattr(
        app.state,
        "router",
        load_router(
            {"gemini", "groq"}
        ),
    )

    resp = await client.get(
        "/v1/models"
    )

    assert resp.status_code == 200

    ids = {
        model["id"]
        for model in resp.json()["data"]
    }

    assert ids == {
        "default",
        "cheap-first",
        "gemini-3.6-flash",
        "gemini-3.8-flash",
        "openai/gpt-oss-20b",
    }

    assert "gemini-3.7-flash" not in ids
    assert "llama-3.1-8b-instant" not in ids

    for model_id in ids:
        assert app.state.router.resolve(
            model_id
        )


# ---------- scheduled pricing end to end ----------


@pytest.mark.asyncio
@respx.mock
async def test_scheduled_gemini_price_change_end_to_end(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "model_routes_path",
        "",
    )

    monkeypatch.setattr(
        settings,
        "prices_path",
        "",
    )

    monkeypatch.setattr(
        app.state,
        "router",
        load_router(
            {"gemini", "groq"}
        ),
    )

    monkeypatch.setattr(
        app.state,
        "prices",
        load_prices(
            {"gemini", "groq"}
        ),
    )

    body = gemini_chat_body()

    body["usageMetadata"] = {
        "promptTokenCount": 100,
        "cachedContentTokenCount": 40,
        "candidatesTokenCount": 20,
        "totalTokenCount": 120,
    }

    route = respx.route(
        method="POST",
        path=(
            "/v1beta/models/"
            "gemini-3.6-flash:generateContent"
        ),
    ).mock(
        return_value=httpx.Response(
            200,
            json=body,
        )
    )

    payload = {
        "model": "gemini-3.6-flash",
        "messages": messages(),
    }

    monkeypatch.setattr(
        pricing,
        "_utc_today",
        lambda: date(2026, 12, 31),
    )

    before = await client.post(
        "/v1/chat/completions",
        json=payload,
    )

    assert before.status_code == 200

    assert (
        before.headers["x-gateway-cost-usd"]
        == "0.0001230000"
    )

    monkeypatch.setattr(
        pricing,
        "_utc_today",
        lambda: date(2027, 1, 1),
    )

    after = await client.post(
        "/v1/chat/completions",
        json=payload,
    )

    assert after.status_code == 200

    assert (
        after.headers["x-gateway-cost-usd"]
        == "0.0002460000"
    )

    assert (
        before.json()["usage"]
        == after.json()["usage"]
    )

    assert route.call_count == 2


# ---------- usage logging ----------
def logged():
    return app.state.usage_logger.records


@pytest.mark.asyncio
@respx.mock
async def test_a_successful_request_logs_one_usage_record(client):
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "gemini-e2e", "messages": messages()}
    )
    assert resp.status_code == 200
    (record,) = logged()
    assert (record.key_id, record.requested_model) == ("key-e2e", "gemini-e2e")
    assert (record.provider, record.model, record.status) == ("gemini", "gemini-e2e", "ok")
    assert (record.streamed, record.fallbacks, record.error_code) == (False, 0, None)
    assert (record.prompt_tokens, record.completion_tokens, record.total_tokens) == (5, 2, 7)
    assert record.usage_source == "provider"
    assert record.cost_usd == Decimal("0.000013")  # 5 * 1.0 / 1e6 + 2 * 4.0 / 1e6
    assert record.latency_ms >= 0
    assert record.request_id == resp.headers["x-request-id"]


@pytest.mark.asyncio
@respx.mock
async def test_a_fallback_is_logged_with_the_provider_that_answered(client):
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(503, json=_503)
    )
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=groq_chat_body())
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "e2e-chain", "messages": messages()}
    )
    assert resp.status_code == 200
    (record,) = logged()
    assert (record.requested_model, record.provider, record.model) == (
        "e2e-chain",
        "groq",
        "llama-e2e",
    )
    assert (record.status, record.fallbacks) == ("ok", 1)
    assert record.cost_usd == Decimal("0.000005")  # 4 * 0.5 / 1e6 + 3 * 1.0 / 1e6


@pytest.mark.asyncio
@respx.mock
async def test_a_provider_failure_is_logged_as_an_error(client):
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(503, json=_503)
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "gemini-e2e", "messages": messages()}
    )
    assert resp.status_code == 502
    (record,) = logged()
    assert (record.status, record.error_code, record.provider) == ("error", "provider_error", "gemini")
    assert (record.prompt_tokens, record.completion_tokens) == (0, 0)
    assert (record.usage_source, record.cost_usd) == (None, None)


@pytest.mark.asyncio
async def test_an_unknown_model_is_logged_as_an_error(client):
    resp = await client.post(
        "/v1/chat/completions", json={"model": "no-such-model", "messages": messages()}
    )
    assert resp.status_code == 404
    (record,) = logged()
    assert (record.status, record.error_code) == ("error", "model_not_found")
    assert (record.requested_model, record.provider) == ("no-such-model", None)


@pytest.mark.asyncio
async def test_a_rejected_message_role_is_logged_as_an_error(client):
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "gemini-e2e", "messages": [{"role": "tool", "content": "x"}]},
    )
    assert resp.status_code == 400
    (record,) = logged()
    assert (record.status, record.error_code) == ("error", "unsupported_message_role")


@pytest.mark.asyncio
@respx.mock
async def test_a_stream_logs_the_providers_usage_and_never_sends_it(client):
    final = json.dumps(
        {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "lo"}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 6,
                "candidatesTokenCount": 8,
                "totalTokenCount": 40,
            },
        }
    )
    respx.route(method="POST", path=f"{GEMINI_PATH}:streamGenerateContent").mock(
        return_value=httpx.Response(
            200, content=sse_body(gemini_event("Hel"), final), headers=SSE_HEADERS
        )
    )
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "gemini-e2e", "messages": messages(), "stream": True},
    )
    assert resp.status_code == 200
    assert stream_text(parse_sse(resp.text)) == "Hello"
    assert '"usage"' not in resp.text
    (record,) = logged()
    assert (record.status, record.streamed, record.usage_source) == ("ok", True, "provider")
    assert (record.prompt_tokens, record.completion_tokens, record.total_tokens) == (6, 34, 40)
    assert record.cost_usd == Decimal("0.000142")  # 6 * 1.0 / 1e6 + 34 * 4.0 / 1e6


@pytest.mark.asyncio
@respx.mock
async def test_a_stream_without_provider_usage_is_estimated(client):
    respx.route(method="POST", path=f"{GEMINI_PATH}:streamGenerateContent").mock(
        return_value=httpx.Response(
            200,
            content=sse_body(gemini_event("Hel"), gemini_event("lo", "STOP")),
            headers=SSE_HEADERS,
        )
    )
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "gemini-e2e", "messages": messages("hi"), "stream": True},
    )
    assert resp.status_code == 200
    (record,) = logged()
    assert (record.status, record.usage_source) == ("ok", "estimated")
    # heuristic: prompt 3 + 1 + 1 + 3 = 8; "Hello" is 5 bytes -> 2 tokens
    assert (record.prompt_tokens, record.completion_tokens, record.total_tokens) == (8, 2, 10)


@pytest.mark.asyncio
@respx.mock
async def test_a_stream_cut_mid_way_is_logged_as_an_error_with_partial_usage(client):
    respx.route(method="POST", path=f"{GEMINI_PATH}:streamGenerateContent").mock(
        return_value=httpx.Response(
            200, content=sse_body(gemini_event("Hel")), headers=SSE_HEADERS
        )
    )
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "gemini-e2e", "messages": messages(), "stream": True},
    )
    assert resp.status_code == 200
    (record,) = logged()
    assert (record.status, record.error_code, record.streamed) == ("error", "stream_truncated", True)
    assert record.usage_source == "estimated"
    assert record.completion_tokens == 1  # "Hel" is 3 bytes


@pytest.mark.asyncio
@respx.mock
async def test_a_stream_that_fails_before_the_first_chunk_is_logged_once(client):
    respx.route(method="POST", path=f"{GEMINI_PATH}:streamGenerateContent").mock(
        return_value=httpx.Response(503, json=_503)
    )
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "gemini-e2e", "messages": messages(), "stream": True},
    )
    assert resp.status_code == 502
    (record,) = logged()
    assert (record.status, record.streamed, record.error_code) == ("error", True, "provider_error")


@pytest.mark.asyncio
@respx.mock
async def test_a_failing_usage_logger_never_breaks_a_request(client):
    class Broken:
        def log(self, record):
            raise RuntimeError("logger exploded")

    app.state.usage_logger = Broken()
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body())
    )
    resp = await client.post(
        "/v1/chat/completions", json={"model": "gemini-e2e", "messages": messages()}
    )
    assert resp.status_code == 200

# ---------- exact-match cache ----------
def use_cache(clock=None, **overrides) -> FakeRedis:
    redis = FakeRedis()
    options = dict(
        ttl=60, max_ttl=86_400, max_entry_bytes=100_000, timeout=1.0,
        scope="key", max_temperature=0.0, allow_opt_in=True,
    )
    options.update(overrides)
    if clock is not None:
        options["clock"] = clock
    app.state.cache = ExactCache(redis, **options)
    return redis


def cacheable(text="hi", model="gemini-e2e"):
    return {"model": model, "messages": messages(text), "temperature": 0}


@pytest.mark.parametrize("throttled", [False, True], ids=["round-robin", "429"])
async def test_exact_cache_rotation_demo(fake_pool, monkeypatch, throttled):
    """Run with pytest -s for a credential-free cache and rotation trace."""
    for i, customer in enumerate(("A", "B"), 1):
        fake_pool.add_key(customer)
        fake_pool.rows[hash_api_key(customer)]["id"] = f"00000000-0000-4000-8000-{i:012d}"
    calls = []

    async def observe(response):
        auth = response.request.headers["authorization"]
        calls.append(({"Bearer demo-one": 1, "Bearer demo-two": 2}[auth], response.status_code))

    fake = fake_provider_app()
    if throttled:
        fake.state.fake_provider.behavior.script = ["429", "ok"]
        fake.state.fake_provider.behavior.retry_after = 60
    monkeypatch.setattr(settings, "retry_max_retries", 1)
    pool = KeyPool("groq", load_provider_keys("groq", "demo-one,demo-two"),
                   strategy="round_robin", clock=lambda: 100.0)
    # Keep the real authentication dependency. Only the database lookup is fake.
    async with make_client(authenticated=False) as gateway:
        monkeypatch.setattr(app.state, "db_pool", fake_pool, raising=False)
        monkeypatch.setattr(app.state, "semantic", None, raising=False)
        use_cache(clock=lambda: 100.0)
        await app.state.providers["groq"].aclose()
        app.state.providers["groq"] = GroqProvider(
            base_url="http://fake/v1", key_pool=pool,
            client=httpx.AsyncClient(transport=httpx.ASGITransport(app=fake),
                                     event_hooks={"response": [observe]}),
        )
        prompt = "How do I reset my password?"
        first = [(1, 429), (2, 200)] if throttled else [(1, 200)]
        for customer, text, expected, attempts in [
            ("A", prompt, "MISS", first),
            ("A", prompt, "HIT", []),
            ("A", "How do I reset my passcode?", "MISS", [(2, 200)]),
            ("B", prompt, "MISS", [(2 if throttled else 1, 200)]),
        ]:
            before = len(calls)
            response = await gateway.post(CHAT, json=cacheable(text, "llama-e2e"),
                                          headers={"Authorization": f"Bearer {customer}"})
            assert response.status_code == 200
            status = response.headers["x-gateway-cache"]
            record = logged()[-1]
            assert status == expected and calls[before:] == attempts
            assert response.headers["x-gateway-cache-ttl"] == "60"
            match = response.headers.get("x-gateway-cache-match")
            assert record.key_id == fake_pool.rows[hash_api_key(customer)]["id"]
            assert record.cache_hit == (status == "HIT")
            assert record.cost_usd == Decimal(response.headers["x-gateway-cost-usd"])
            if record.cache_hit:
                assert match == "exact"
                assert record.cost_usd == 0
            else:
                assert match is None
                assert record.cost_usd > 0
            print(customer, text, "X-Gateway-Cache:", status, "match:", match,
                  "TTL:", response.headers["x-gateway-cache-ttl"],
                  "cost:", response.headers["x-gateway-cost-usd"], "attempts:", calls[before:])
        assert len(logged()) == 4
        assert pool.stats()["groq-1"]["rate_limited"] == int(throttled)


@pytest.mark.asyncio
@respx.mock
async def test_a_repeated_request_is_served_from_the_cache(client):
    redis = use_cache()
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    first = await client.post("/v1/chat/completions", json=cacheable())
    second = await client.post("/v1/chat/completions", json=cacheable())

    assert first.status_code == second.status_code == 200
    assert first.headers["x-gateway-cache"] == "MISS"
    assert second.headers["x-gateway-cache"] == "HIT"
    assert route.call_count == 1  # the second answer never reached the provider
    assert second.json()["choices"] == first.json()["choices"]
    assert second.json()["usage"] == first.json()["usage"]
    assert second.json()["id"] != first.json()["id"]
    assert first.headers["x-gateway-cost-usd"] == "0.0000130000"
    assert second.headers["x-gateway-cost-usd"] == "0.0000000000"
    assert second.headers["x-gateway-provider"] == "gemini"
    assert second.headers["x-gateway-usage-source"] == "provider"
    assert "age" in second.headers
    assert len(redis.data) == 1


@pytest.mark.asyncio
@respx.mock
async def test_hits_are_logged_as_free_cache_hits(client):
    use_cache()
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    await client.post("/v1/chat/completions", json=cacheable())
    await client.post("/v1/chat/completions", json=cacheable())

    miss, hit = logged()
    assert (miss.cache_hit, miss.cost_usd) == (False, Decimal("0.000013"))
    assert (hit.cache_hit, hit.cost_usd, hit.status) == (True, Decimal(0), "ok")
    assert (hit.prompt_tokens, hit.completion_tokens, hit.total_tokens) == (5, 2, 7)
    assert (hit.provider, hit.model, hit.usage_source, hit.fallbacks) == (
        "gemini",
        "gemini-e2e",
        "provider",
        0,
    )


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize(
    "body",
    [
        {"model": "gemini-e2e", "messages": messages("hi")},  # no temperature
        {"model": "gemini-e2e", "messages": messages("hi"), "temperature": 0.7},
    ],
)
async def test_requests_that_are_not_deterministic_bypass_the_cache(client, body):
    redis = use_cache()
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    first = await client.post("/v1/chat/completions", json=body)
    second = await client.post("/v1/chat/completions", json=body)
    assert first.headers["x-gateway-cache"] == second.headers["x-gateway-cache"] == "BYPASS"
    assert route.call_count == 2
    assert redis.calls == []


@pytest.mark.asyncio
@respx.mock
async def test_streaming_requests_are_never_cached(client):
    redis = use_cache()
    body = sse_body(gemini_event("Hel"), gemini_event("lo", "STOP"))
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:streamGenerateContent").mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    request = {**cacheable(), "stream": True}
    for _ in range(2):
        resp = await client.post("/v1/chat/completions", json=request)
        assert resp.status_code == 200
        assert "x-gateway-cache" not in resp.headers
    assert route.call_count == 2
    assert redis.calls == []


@pytest.mark.asyncio
@respx.mock
async def test_errors_are_never_cached(client, monkeypatch):
    monkeypatch.setattr(settings, "retry_max_retries", 0)
    use_cache()
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        side_effect=[
            httpx.Response(503, json=_503),
            httpx.Response(200, json=gemini_chat_body("Recovered")),
        ]
    )
    failed = await client.post("/v1/chat/completions", json=cacheable())
    assert failed.status_code == 502
    second = await client.post("/v1/chat/completions", json=cacheable())
    third = await client.post("/v1/chat/completions", json=cacheable())
    assert second.headers["x-gateway-cache"] == "MISS"
    assert third.headers["x-gateway-cache"] == "HIT"
    assert third.json()["choices"][0]["message"]["content"] == "Recovered"
    assert route.call_count == 2


@pytest.mark.asyncio
@respx.mock
async def test_truncated_answers_are_not_cached(client):
    redis = use_cache()
    body = gemini_chat_body("Cut off")
    body["candidates"][0]["finishReason"] = "MAX_TOKENS"
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=body)
    )
    first = await client.post("/v1/chat/completions", json=cacheable())
    second = await client.post("/v1/chat/completions", json=cacheable())
    assert first.json()["choices"][0]["finish_reason"] == "length"
    assert first.headers["x-gateway-cache"] == second.headers["x-gateway-cache"] == "MISS"
    assert route.call_count == 2
    assert redis.data == {}


@pytest.mark.asyncio
@respx.mock
async def test_different_requests_have_separate_entries(client):
    redis = use_cache()
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    a1 = await client.post("/v1/chat/completions", json=cacheable("a"))
    b1 = await client.post("/v1/chat/completions", json=cacheable("b"))
    a2 = await client.post("/v1/chat/completions", json=cacheable("a"))
    assert (a1.headers["x-gateway-cache"], b1.headers["x-gateway-cache"]) == ("MISS", "MISS")
    assert a2.headers["x-gateway-cache"] == "HIT"
    assert len(redis.data) == 2 and route.call_count == 2


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("scope, second_status", [("key", "MISS"), ("global", "HIT")])
async def test_the_scope_decides_whether_keys_share_entries(client, scope, second_status):
    use_cache(scope=scope)
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    first = await client.post("/v1/chat/completions", json=cacheable())
    assert first.headers["x-gateway-cache"] == "MISS"
    app.dependency_overrides[require_api_key] = lambda: types.SimpleNamespace(id="other-key")
    second = await client.post("/v1/chat/completions", json=cacheable())
    assert second.headers["x-gateway-cache"] == second_status


@pytest.mark.asyncio
@respx.mock
async def test_fallback_response_is_not_cached_and_primary_can_recover(client, monkeypatch):
    monkeypatch.setattr(settings, "retry_max_retries", 0)
    redis = use_cache()

    gemini = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        side_effect=[
            httpx.Response(503, json=_503),
            httpx.Response(200, json=gemini_chat_body("Primary recovered")),
        ]
    )
    groq = respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=groq_chat_body("From the fallback"))
    )
    body = cacheable(model="e2e-chain")

    first = await client.post("/v1/chat/completions", json=body)
    assert first.status_code == 200
    assert first.headers["x-gateway-cache"] == "MISS"
    assert first.headers["x-gateway-provider"] == "groq"
    assert first.headers["x-gateway-fallbacks"] == "1"
    assert first.json()["choices"][0]["message"]["content"] == "From the fallback"
    assert len(redis.data) == 0

    second = await client.post("/v1/chat/completions", json=body)
    assert second.status_code == 200
    assert second.headers["x-gateway-cache"] == "MISS"
    assert second.headers["x-gateway-provider"] == "gemini"
    assert second.headers["x-gateway-fallbacks"] == "0"
    assert second.json()["choices"][0]["message"]["content"] == "Primary recovered"
    assert len(redis.data) == 1

    third = await client.post("/v1/chat/completions", json=body)
    assert third.status_code == 200
    assert third.headers["x-gateway-cache"] == "HIT"
    assert third.headers["x-gateway-provider"] == "gemini"
    assert third.json()["choices"][0]["message"]["content"] == "Primary recovered"
    assert third.headers["x-gateway-cost-usd"] == "0.0000000000"
    assert (gemini.call_count, groq.call_count) == (2, 1)

    fallback, primary, hit = logged()
    assert (fallback.cache_hit, fallback.fallbacks, fallback.provider) == (False, 1, "groq")
    assert (primary.cache_hit, primary.fallbacks, primary.provider) == (False, 0, "gemini")
    assert (hit.cache_hit, hit.fallbacks, hit.provider) == (True, 0, "gemini")
    assert hit.cost_usd == Decimal(0)


@pytest.mark.asyncio
@respx.mock
async def test_a_broken_cache_never_breaks_a_request(client):
    redis = use_cache()
    redis.error = ConnectionError("redis is down")
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    resp = await client.post("/v1/chat/completions", json=cacheable())
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "Hello!"
    assert resp.headers["x-gateway-cache"] == "BYPASS"
    (record,) = logged()
    assert record.cache_hit is False and record.status == "ok"


@pytest.mark.asyncio
@respx.mock
async def test_without_a_cache_nothing_changes(client):
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    resp = await client.post("/v1/chat/completions", json=cacheable())
    assert resp.status_code == 200
    assert "x-gateway-cache" not in resp.headers

class FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


# ---------- cache rules ----------
CHAT = "/v1/chat/completions"
CC = "X-Gateway-Cache-Control"


def answers(*texts):
    return [httpx.Response(200, json=gemini_chat_body(text)) for text in texts]


@pytest.mark.asyncio
@respx.mock
async def test_opt_in_caches_a_request_that_has_no_temperature(client):
    use_cache()
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    body = {"model": "gemini-e2e", "messages": messages("hi")}  # no temperature
    plain = await client.post(CHAT, json=body)
    assert plain.headers["x-gateway-cache"] == "BYPASS"
    assert plain.headers["x-gateway-cache-reason"] == "no_temperature"

    first = await client.post(CHAT, json=body, headers={CC: "opt-in"})
    second = await client.post(CHAT, json=body, headers={CC: "opt-in"})
    assert first.headers["x-gateway-cache"] == "MISS"
    assert second.headers["x-gateway-cache"] == "HIT"
    assert route.call_count == 2  # the plain request, and the first opted-in one


@pytest.mark.asyncio
@respx.mock
async def test_opt_in_can_be_switched_off(client):
    use_cache(allow_opt_in=False)
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    body = {"model": "gemini-e2e", "messages": messages("hi")}
    resp = await client.post(CHAT, json=body, headers={CC: "opt-in"})
    assert resp.headers["x-gateway-cache"] == "BYPASS"
    assert resp.headers["x-gateway-cache-reason"] == "opt_in_disabled"


@pytest.mark.asyncio
@respx.mock
async def test_no_store_neither_reads_nor_writes(client):
    use_cache()
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        side_effect=answers("A", "B")
    )
    first = await client.post(CHAT, json=cacheable())
    skipped = await client.post(CHAT, json=cacheable(), headers={CC: "no-store"})
    assert first.headers["x-gateway-cache"] == "MISS"
    assert skipped.headers["x-gateway-cache"] == "BYPASS"
    assert skipped.headers["x-gateway-cache-reason"] == "no_store"
    assert skipped.json()["choices"][0]["message"]["content"] == "B"  # a fresh answer, not stored
    third = await client.post(CHAT, json=cacheable())
    assert third.headers["x-gateway-cache"] == "HIT"
    assert third.json()["choices"][0]["message"]["content"] == "A"  # the stored answer is unchanged
    assert route.call_count == 2


@pytest.mark.asyncio
@respx.mock
async def test_no_cache_gets_a_fresh_answer_and_refreshes_the_entry(client):
    use_cache()
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        side_effect=answers("A", "B")
    )
    await client.post(CHAT, json=cacheable())
    refreshed = await client.post(CHAT, json=cacheable(), headers={CC: "no-cache"})
    assert refreshed.headers["x-gateway-cache"] == "REFRESH"
    assert refreshed.headers["x-gateway-cache-ttl"] == "60"
    assert refreshed.json()["choices"][0]["message"]["content"] == "B"
    after = await client.post(CHAT, json=cacheable())
    assert after.headers["x-gateway-cache"] == "HIT"
    assert after.json()["choices"][0]["message"]["content"] == "B"
    assert route.call_count == 2
    cache_hits = [r.cache_hit for r in logged()]
    assert cache_hits == [False, False, True]  # a refresh is a normal, paid request


@pytest.mark.asyncio
@respx.mock
async def test_max_age_rejects_entries_that_are_too_old(client):
    clock = FakeClock()
    use_cache(clock=clock)
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        side_effect=answers("A", "B")
    )
    await client.post(CHAT, json=cacheable())
    clock.advance(30)
    too_old = await client.post(CHAT, json=cacheable(), headers={CC: "max-age=10"})
    assert too_old.headers["x-gateway-cache"] == "MISS"
    assert too_old.json()["choices"][0]["message"]["content"] == "B"
    fresh_enough = await client.post(CHAT, json=cacheable(), headers={CC: "max-age=60"})
    assert fresh_enough.headers["x-gateway-cache"] == "HIT"
    assert fresh_enough.json()["choices"][0]["message"]["content"] == "B"  # the entry was replaced
    assert route.call_count == 2


@pytest.mark.asyncio
@respx.mock
async def test_a_per_request_ttl_is_applied_and_capped(client):
    redis = use_cache(max_ttl=3600)
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    short = await client.post(CHAT, json=cacheable("a"), headers={CC: "ttl=120"})
    capped = await client.post(CHAT, json=cacheable("b"), headers={CC: "ttl=999999"})
    assert short.headers["x-gateway-cache-ttl"] == "120"
    assert capped.headers["x-gateway-cache-ttl"] == "3600"
    assert sorted(redis.ttls.values()) == [120, 3600]


@pytest.mark.asyncio
@respx.mock
async def test_a_hit_reports_its_age_and_remaining_ttl(client):
    clock = FakeClock()
    use_cache(clock=clock)
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    first = await client.post(CHAT, json=cacheable())
    assert first.headers["x-gateway-cache-ttl"] == "60"
    clock.advance(25)
    hit = await client.post(CHAT, json=cacheable())
    assert (hit.headers["age"], hit.headers["x-gateway-cache-ttl"]) == ("25", "35")


@pytest.mark.asyncio
@respx.mock
async def test_a_malformed_header_is_a_400_and_reaches_no_provider(client):
    use_cache()
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    resp = await client.post(CHAT, json=cacheable(), headers={CC: "max-age=abc"})
    assert resp.status_code == 400
    error = resp.json()["error"]
    assert (error["code"], error["type"]) == ("invalid_cache_control", "invalid_request_error")
    assert "abc" not in error["message"]
    assert not route.called
    (record,) = logged()
    assert (record.status, record.error_code) == ("error", "invalid_cache_control")


@pytest.mark.asyncio
@respx.mock
async def test_the_header_is_ignored_when_the_cache_is_disabled(client):
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    resp = await client.post(CHAT, json=cacheable(), headers={CC: "max-age=abc"})
    assert resp.status_code == 200
    assert "x-gateway-cache" not in resp.headers


@pytest.mark.asyncio
@respx.mock
async def test_unknown_directives_are_ignored(client):
    use_cache()
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Hello!"))
    )
    resp = await client.post(CHAT, json=cacheable(), headers={CC: "some-future-directive=1"})
    assert resp.status_code == 200
    assert resp.headers["x-gateway-cache"] == "MISS"

@pytest.mark.asyncio
@respx.mock
async def test_semantic_hit_uses_existing_accounting_and_exact_has_priority(client, monkeypatch):
    from uuid import uuid4
    from app.semantic import SemanticHook
    from tests.helpers.semantic_stub import SemanticStub

    use_cache()
    backend = SemanticStub()
    monkeypatch.setattr(app.state, "semantic", SemanticHook(backend), raising=False)
    key = str(uuid4())
    app.dependency_overrides[require_api_key] = lambda: types.SimpleNamespace(id=key)
    route = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("Shared answer"))
    )
    a = cacheable("first question")
    b = cacheable("same question")
    first = await client.post(CHAT, json=a)
    same = await client.post(CHAT, json=a)
    paraphrase = await client.post(CHAT, json=b)
    assert first.status_code == same.status_code == paraphrase.status_code == 200
    assert first.headers["x-gateway-cache"] == "MISS"
    assert same.headers["x-gateway-cache-match"] == "exact"
    assert paraphrase.headers["x-gateway-cache"] == "HIT"
    assert paraphrase.headers["x-gateway-cache-match"] == "semantic"
    assert float(paraphrase.headers["x-gateway-cache-similarity"]) == 0.98
    assert paraphrase.headers["x-gateway-cost-usd"] == "0.0000000000"
    assert route.call_count == 1
    assert logged()[-1].cache_hit is True
    assert logged()[-1].cost_usd == Decimal(0)
    fresh = await client.post(CHAT, json=b, headers={CC: "no-semantic"})
    assert fresh.headers["x-gateway-cache"] == "MISS"
    assert route.call_count == 2


@pytest.mark.asyncio
@respx.mock
async def test_semantic_hook_never_indexes_fallback(client, monkeypatch):
    from uuid import uuid4
    from app.semantic import SemanticHook
    from tests.helpers.semantic_stub import SemanticStub

    monkeypatch.setattr(settings, "retry_max_retries", 0)
    redis = use_cache()
    backend = SemanticStub()
    monkeypatch.setattr(app.state, "semantic", SemanticHook(backend), raising=False)
    key = str(uuid4())
    app.dependency_overrides[require_api_key] = lambda: types.SimpleNamespace(id=key)
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(503, json=_503)
    )
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=groq_chat_body("Fallback"))
    )
    result = await client.post(CHAT, json=cacheable("first question", model="e2e-chain"))
    assert result.status_code == 200
    assert result.headers["x-gateway-fallbacks"] == "1"
    assert not redis.data
    assert not backend.rows

# ---------- routing rules ----------
def routed(text, model="auto-e2e", **extra):
    return {"model": model, "messages": messages(text), **extra}


def mock_both(gemini_text="strong answer", groq_text="cheap answer"):
    gemini = respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body(gemini_text))
    )
    groq = respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=groq_chat_body(groq_text))
    )
    return gemini, groq


@pytest.mark.asyncio
@respx.mock
async def test_a_short_simple_prompt_goes_to_the_cheap_tier(client):
    gemini, groq = mock_both()
    resp = await client.post(CHAT, json=routed("What is the capital of France?"))
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "cheap answer"
    assert (resp.headers["x-gateway-route-tier"], resp.headers["x-gateway-route-rule"]) == ("cheap", "short")
    assert (resp.headers["x-gateway-provider"], resp.headers["x-gateway-model"]) == ("groq", "llama-e2e")
    assert resp.headers["x-gateway-cost-usd"] == "0.0000050000"  # 4 * 0.5 / 1e6 + 3 * 1.0 / 1e6
    assert groq.call_count == 1 and not gemini.called


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize(
    "text, rule",
    [
        ("Please write some code for me", "default"),  # a keyword sends it to the strong tier
        ("a long question " * 5, "default"),  # too long for the short rule
    ],
)
async def test_everything_else_goes_to_the_strong_tier(client, text, rule):
    gemini, groq = mock_both()
    resp = await client.post(CHAT, json=routed(text))
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "strong answer"
    assert (resp.headers["x-gateway-route-tier"], resp.headers["x-gateway-route-rule"]) == ("strong", rule)
    assert resp.headers["x-gateway-provider"] == "gemini"
    assert resp.headers["x-gateway-cost-usd"] == "0.0000130000"  # 5 * 1.0 / 1e6 + 2 * 4.0 / 1e6
    assert gemini.call_count == 1 and not groq.called


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize(
    "text, override, tier, provider",
    [
        ("What is the capital of France?", "strong", "strong", "gemini"),
        ("Please write some code for me", "cheap", "cheap", "groq"),
        ("What is the capital of France?", " STRONG ", "strong", "gemini"),
    ],
)
async def test_the_route_header_overrides_the_rules(client, text, override, tier, provider):
    mock_both()
    resp = await client.post(CHAT, json=routed(text), headers={"X-Gateway-Route": override})
    assert resp.status_code == 200
    assert (resp.headers["x-gateway-route-tier"], resp.headers["x-gateway-route-rule"]) == (tier, "override")
    assert resp.headers["x-gateway-provider"] == provider


@pytest.mark.asyncio
@respx.mock
async def test_an_unknown_tier_is_a_400_that_lists_the_valid_ones(client):
    gemini, groq = mock_both()
    resp = await client.post(CHAT, json=routed("hi"), headers={"X-Gateway-Route": "nonsense-tier"})
    assert resp.status_code == 400
    error = resp.json()["error"]
    assert (error["code"], error["type"]) == ("invalid_route_override", "invalid_request_error")
    assert "cheap" in error["message"] and "strong" in error["message"]
    assert "nonsense" not in error["message"]
    assert not gemini.called and not groq.called
    (record,) = logged()
    assert (record.status, record.error_code, record.route_tier) == ("error", "invalid_route_override", None)


@pytest.mark.asyncio
@respx.mock
async def test_a_model_named_directly_is_not_routed(client):
    gemini, groq = mock_both()
    resp = await client.post(
        CHAT,
        json={"model": "gemini-e2e", "messages": messages("hi")},
        headers={"X-Gateway-Route": "cheap"},
    )
    assert resp.status_code == 200
    assert resp.headers["x-gateway-provider"] == "gemini" and not groq.called
    assert "x-gateway-route-tier" not in resp.headers
    (record,) = logged()
    assert (record.route_tier, record.route_rule) == (None, None)


@pytest.mark.asyncio
@respx.mock
async def test_routing_can_be_switched_off(client, monkeypatch):
    monkeypatch.setattr(settings, "routing_enabled", False)
    mock_both()
    resp = await client.post(CHAT, json=routed("hi"), headers={"X-Gateway-Route": "cheap"})
    assert (resp.headers["x-gateway-route-tier"], resp.headers["x-gateway-route-rule"]) == ("strong", "disabled")
    assert resp.headers["x-gateway-provider"] == "gemini"


@pytest.mark.asyncio
@respx.mock
async def test_the_override_can_be_switched_off(client, monkeypatch):
    monkeypatch.setattr(settings, "routing_allow_override", False)
    mock_both()
    resp = await client.post(CHAT, json=routed("hi"), headers={"X-Gateway-Route": "strong"})
    assert resp.status_code == 200
    assert (resp.headers["x-gateway-route-tier"], resp.headers["x-gateway-route-rule"]) == ("cheap", "short")
    bad = await client.post(CHAT, json=routed("hi"), headers={"X-Gateway-Route": "nonsense"})
    assert bad.status_code == 200  # ignored entirely, not validated


@pytest.mark.asyncio
@respx.mock
async def test_the_decision_is_recorded_in_the_usage_log(client):
    mock_both()
    await client.post(CHAT, json=routed("What is the capital of France?"))
    await client.post(CHAT, json=routed("Please write some code for me"))
    cheap, strong = logged()
    assert (cheap.route_tier, cheap.route_rule, cheap.provider) == ("cheap", "short", "groq")
    assert (strong.route_tier, strong.route_rule, strong.provider) == ("strong", "default", "gemini")
    assert (cheap.requested_model, strong.requested_model) == ("auto-e2e", "auto-e2e")
    assert cheap.cost_usd < strong.cost_usd  # the point of routing


@pytest.mark.asyncio
@respx.mock
async def test_fallback_still_works_inside_a_tier(client):
    respx.post(f"{GROQ_BASE}/chat/completions").mock(return_value=httpx.Response(503, json=_503))
    respx.route(method="POST", path=f"{GEMINI_PATH}:generateContent").mock(
        return_value=httpx.Response(200, json=gemini_chat_body("fallback answer"))
    )
    resp = await client.post(CHAT, json=routed("hi", model="auto-chain"))
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "fallback answer"
    assert (resp.headers["x-gateway-route-tier"], resp.headers["x-gateway-route-rule"]) == ("cheap", "always-cheap")
    assert (resp.headers["x-gateway-provider"], resp.headers["x-gateway-fallbacks"]) == ("gemini", "1")


@pytest.mark.asyncio
@respx.mock
async def test_streaming_requests_are_routed_too(client):
    body = sse_body(gemini_event("Hel"), gemini_event("lo", "STOP"))
    respx.route(method="POST", path=f"{GEMINI_PATH}:streamGenerateContent").mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    resp = await client.post(CHAT, json=routed("Please write some code for me", stream=True))
    assert resp.status_code == 200
    assert (resp.headers["x-gateway-route-tier"], resp.headers["x-gateway-route-rule"]) == ("strong", "default")
    (record,) = logged()
    assert (record.streamed, record.route_tier) == (True, "strong")


@pytest.mark.asyncio
@respx.mock
async def test_the_cache_keeps_tiers_apart(client):
    use_cache()
    gemini, groq = mock_both()
    body = {**routed("What is the capital of France?"), "temperature": 0}
    strong = {"X-Gateway-Route": "strong"}

    cheap_first = await client.post(CHAT, json=body)
    strong_forced = await client.post(CHAT, json=body, headers=strong)
    assert cheap_first.headers["x-gateway-cache"] == "MISS"
    assert strong_forced.headers["x-gateway-cache"] == "MISS"  # not served the cheap answer
    assert strong_forced.json()["choices"][0]["message"]["content"] == "strong answer"

    cheap_again = await client.post(CHAT, json=body)
    strong_again = await client.post(CHAT, json=body, headers=strong)
    assert cheap_again.headers["x-gateway-cache"] == "HIT"
    assert cheap_again.json()["choices"][0]["message"]["content"] == "cheap answer"
    assert cheap_again.headers["x-gateway-route-tier"] == "cheap"  # route headers on hits too
    assert strong_again.headers["x-gateway-cache"] == "HIT"
    assert strong_again.json()["choices"][0]["message"]["content"] == "strong answer"
    assert (groq.call_count, gemini.call_count) == (1, 1)

@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("stream", [False, True])
async def test_routing_without_usage_logger_or_cache(client, monkeypatch, stream):
    monkeypatch.setattr(app.state, "usage_logger", None)
    monkeypatch.setattr(app.state, "cache", None)
    monkeypatch.setattr(app.state, "budget_tracker", None, raising=False)
    if stream:
        respx.route(method="POST", path=f"{GEMINI_PATH}:streamGenerateContent").mock(
            return_value=httpx.Response(200, content=sse_body(gemini_event("Hi", "STOP")), headers=SSE_HEADERS)
        )
    else:
        mock_both()
    response = await client.post(CHAT, json=routed("write code", stream=stream))
    assert response.status_code == 200
    assert response.headers["x-gateway-route-tier"] == "strong"
    assert response.headers["x-gateway-route-rule"] == "default"


@pytest.mark.asyncio
@respx.mock
async def test_semantic_cache_tiers_are_isolated(client, monkeypatch):
    from uuid import uuid4
    from app.semantic import SemanticHook
    from tests.helpers.semantic_stub import SemanticStub

    use_cache()
    backend = SemanticStub()
    monkeypatch.setattr(app.state, "semantic", SemanticHook(backend), raising=False)
    key = str(uuid4())
    app.dependency_overrides[require_api_key] = lambda: types.SimpleNamespace(id=key)
    gemini, groq = mock_both()
    a = routed("first question", temperature=0)
    b = routed("same question", temperature=0)
    strong = {"X-Gateway-Route": "strong"}

    first = await client.post(CHAT, json=a)
    forced = await client.post(CHAT, json=b, headers=strong)
    cheap_hit = await client.post(CHAT, json=b)
    strong_hit = await client.post(CHAT, json=a, headers=strong)
    assert [r.status_code for r in (first, forced, cheap_hit, strong_hit)] == [200] * 4
    assert [r.headers["x-gateway-cache"] for r in (first, forced, cheap_hit, strong_hit)] == [
        "MISS", "MISS", "HIT", "HIT"
    ]
    assert [r.headers.get("x-gateway-cache-match") for r in (cheap_hit, strong_hit)] == ["semantic", "semantic"]
    assert cheap_hit.json()["choices"][0]["message"]["content"] == "cheap answer"
    assert strong_hit.json()["choices"][0]["message"]["content"] == "strong answer"
    assert (groq.call_count, gemini.call_count) == (1, 1)
    assert len(backend.rows) == 2
    assert [r.route_tier for r in logged()] == ["cheap", "strong", "cheap", "strong"]
    assert [r.route_rule for r in logged()] == ["short", "override", "short", "override"]
    assert all(r.requested_model == "auto-e2e" for r in logged())
