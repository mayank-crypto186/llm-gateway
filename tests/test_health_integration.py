
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
import httpx
import pytest
import pytest_asyncio
import respx
from fastapi import FastAPI
from app import main
from app.routing import build_routing
from app.main import app, require_api_key
from app.breaker import InMemoryBreakerStore
from app.provider_health import HealthTracker
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.router import build_router
from app.config import settings


GROQ_BASE = "https://api.groq.com/openai/v1"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_PATH = "/v1beta/models/gemini-e2e"

E2E_ROUTES = {
    "models": {
        "gemini-e2e": "gemini",
        "llama-e2e": "groq",
    },
    "groups": {
        "e2e-chain": [
            {"provider": "gemini", "model": "gemini-e2e"},
            {"provider": "groq", "model": "llama-e2e"},
        ]
    },
}

_503 = {
    "error": {
        "code": 503,
        "message": "high demand",
        "status": "UNAVAILABLE",
    }
}


def messages():
    return [{"role": "user", "content": "hi"}]


def gemini_chat_body():
    return {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": "Hello!"}],
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 2,
            "totalTokenCount": 7,
        },
    }


def gemini_event(text=None, finish=None):
    candidate = {}

    if text is not None:
        candidate["content"] = {
            "role": "model",
            "parts": [{"text": text}],
        }

    if finish:
        candidate["finishReason"] = finish

    return json.dumps({"candidates": [candidate]})


def sse_body(*events):
    return "".join(
        f"data: {event}\n\n" for event in events
    ).encode()


def get_provider_health(provider):
    snapshot = app.state.health.snapshot()

    for item in snapshot["data"]:
        if item["provider"] == provider:
            return item

    return None


@asynccontextmanager
async def make_client():
    previous_health = getattr(app.state, "health", None)

    app.state.health = HealthTracker()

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

    app.state.router = build_router(
        E2E_ROUTES,
        {"groq", "gemini"},
    )

    app.dependency_overrides[require_api_key] = lambda: object()

    try:
        transport = httpx.ASGITransport(app=app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            yield client

    finally:
        app.dependency_overrides.clear()

        for provider in app.state.providers.values():
            await provider.aclose()

        if previous_health is not None:
            app.state.health = previous_health


@pytest_asyncio.fixture
async def client():
    async with make_client() as c:
        yield c


# 1. Successful non-streaming request records success
@pytest.mark.asyncio
@respx.mock
async def test_health_tracks_successful_non_streaming_call(client):
    respx.post(
        f"{GEMINI_PATH}:generateContent"
    ).mock(
        return_value=httpx.Response(
            200,
            json=gemini_chat_body(),
        )
    )

    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": "gemini-e2e",
            "messages": messages(),
        },
    )

    assert response.status_code == 200

    health = get_provider_health("gemini")

    assert health is not None
    assert health["total_calls"] == 1
    assert health["window"]["calls"] == 1
    assert health["window"]["errors"] == 0
    assert health["status"] == "healthy"


# 2. Successful streaming request records success
@pytest.mark.asyncio
@respx.mock
async def test_health_tracks_successful_streaming_call(client):
    body = sse_body(
        gemini_event("Hel"),
        gemini_event("lo", "STOP"),
    )

    respx.post(
        f"{GEMINI_PATH}:streamGenerateContent"
    ).mock(
        return_value=httpx.Response(
            200,
            content=body,
            headers={"content-type": "text/event-stream"},
        )
    )

    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": "gemini-e2e",
            "messages": messages(),
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert "[DONE]" in response.text

    health = get_provider_health("gemini")

    assert health is not None
    assert health["total_calls"] == 1
    assert health["window"]["calls"] == 1
    assert health["window"]["errors"] == 0


# 3. Credential rejection records a neutral upstream call
@pytest.mark.asyncio
@respx.mock
async def test_health_tracks_credential_rejection_as_neutral(client):
    respx.post(
        f"{GEMINI_PATH}:generateContent"
    ).mock(
        return_value=httpx.Response(
            401,
            json={
                "error": {
                    "code": 401,
                    "message": "Invalid API key",
                    "status": "UNAUTHENTICATED",
                }
            },
        )
    )

    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": "gemini-e2e",
            "messages": messages(),
        },
    )

    assert response.status_code == 502

    health = get_provider_health("gemini")

    assert health is not None
    assert health["total_calls"] == 1
    assert health["window"]["calls"] == 1
    assert health["window"]["errors"] == 0
    assert health["consecutive_failures"] == 0
    assert health["last_error"] is None


# 4. Client-side validation errors must not affect provider health
@pytest.mark.asyncio
@respx.mock
async def test_health_ignores_client_validation_error(client):
    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": "gemini-e2e",
            "messages": [
                {"role": "tool", "content": "invalid role"}
            ],
        },
    )

    assert response.status_code == 400

    health = get_provider_health("gemini")

    # The request was rejected locally before reaching Gemini.
    assert health is None

# 4. Each retry attempt is counted separately
@pytest.mark.asyncio
@respx.mock
async def test_health_counts_each_retry_attempt(client, monkeypatch):
    monkeypatch.setattr(
        settings,
        "retry_max_retries",
        1,
    )

    route = respx.post(
        f"{GEMINI_PATH}:generateContent"
    ).mock(
        side_effect=[
            httpx.Response(503, json=_503),
            httpx.Response(200, json=gemini_chat_body()),
        ]
    )

    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": "gemini-e2e",
            "messages": messages(),
        },
    )

    assert response.status_code == 200
    assert route.call_count == 2

    health = get_provider_health("gemini")

    assert health is not None
    assert health["total_calls"] == 2
    assert health["window"]["calls"] == 2
    assert health["window"]["errors"] == 1
    assert health["consecutive_failures"] == 0


# 5. Redis client is initialized and closed by application lifespan
@pytest.mark.asyncio
async def test_lifespan_initializes_and_closes_redis(monkeypatch):
    redis_client = None

    class FakeRedis:
        @classmethod
        def from_url(cls, url, **kwargs):
            nonlocal redis_client
            redis_client = cls()
            redis_client.url = url
            redis_client.closed = False
            return redis_client

        async def aclose(self):
            self.closed = True

    class FakeProvider:
        async def aclose(self):
            pass

    @asynccontextmanager
    async def fake_db_lifespan(app):
        app.state.db_pool = object()
        yield

    monkeypatch.setattr(main, "db_lifespan", fake_db_lifespan)
    monkeypatch.setattr(main, "Redis", FakeRedis)
    monkeypatch.setattr(main, "GroqProvider", FakeProvider)
    monkeypatch.setattr(main, "GeminiProvider", FakeProvider)
    monkeypatch.setattr(main, "load_routing", lambda router: build_routing({}, router))
    monkeypatch.setattr(
    main,
    "load_router",
    lambda providers: SimpleNamespace(models={}, groups={}),)
    monkeypatch.setattr(settings, "redis_url", "redis://localhost:6379/0")

    test_app = FastAPI()

    async with main.lifespan(test_app):
        assert test_app.state.redis is redis_client
        assert redis_client.url == "redis://localhost:6379/0"
        assert redis_client.closed is False

    assert redis_client.closed is True


# 6. Redis client is not created when Redis is unconfigured
@pytest.mark.asyncio
async def test_lifespan_skips_redis_when_not_configured(monkeypatch):
    class FakeProvider:
        async def aclose(self):
            pass

    @asynccontextmanager
    async def fake_db_lifespan(app):
        app.state.db_pool = object()
        yield

    monkeypatch.setattr(main, "db_lifespan", fake_db_lifespan)
    monkeypatch.setattr(main, "GroqProvider", FakeProvider)
    monkeypatch.setattr(main, "GeminiProvider", FakeProvider)
    monkeypatch.setattr(main, "load_routing", lambda router: build_routing({}, router))
    monkeypatch.setattr(
    main,
    "load_router",
    lambda providers: SimpleNamespace(models={}, groups={}),)
    monkeypatch.setattr(settings, "redis_url", "")
    monkeypatch.setattr(settings, "breaker_enabled", True)

    test_app = FastAPI()

    async with main.lifespan(test_app):
        assert not hasattr(test_app.state, "redis")
        assert isinstance(test_app.state.breaker_store, InMemoryBreakerStore)
@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_yaml", [False, True])
async def test_pricing_startup_failure_closes_resources(
    monkeypatch,
    tmp_path,
    invalid_yaml,
):
    from unittest.mock import AsyncMock

    from app.pricing import PriceConfigError

    closed = []

    redis_client = SimpleNamespace(
        aclose=AsyncMock()
    )

    groq = SimpleNamespace(
        aclose=AsyncMock()
    )

    gemini = SimpleNamespace(
        aclose=AsyncMock()
    )

    class FakeRedis:
        @classmethod
        def from_url(cls, url, **kwargs):
            return redis_client

    @asynccontextmanager
    async def fake_db_lifespan(app):
        try:
            yield
        finally:
            closed.append("database")

    price_file = tmp_path / "prices.yaml"

    if invalid_yaml:
        price_file.write_text(
            "models: [invalid",
            encoding="utf-8",
        )

    monkeypatch.setattr(
        main,
        "db_lifespan",
        fake_db_lifespan,
    )

    monkeypatch.setattr(main, "Redis", FakeRedis)

    monkeypatch.setattr(
        main,
        "GroqProvider",
        lambda: groq,
    )

    monkeypatch.setattr(
        main,
        "GeminiProvider",
        lambda: gemini,
    )

    monkeypatch.setattr(main, "load_routing", lambda router: build_routing({}, router))
    monkeypatch.setattr(
        main,
        "load_router",
        lambda providers: SimpleNamespace(
            models={},
            groups={},
        ),
    )

    monkeypatch.setattr(
        settings,
        "redis_url",
        "redis://localhost:6379/0",
    )

    monkeypatch.setattr(
        settings,
        "prices_path",
        str(price_file),
    )

    with pytest.raises(PriceConfigError):
        async with main.lifespan(FastAPI()):
            pytest.fail("Startup unexpectedly succeeded")

    redis_client.aclose.assert_awaited_once()
    groq.aclose.assert_awaited_once()
    gemini.aclose.assert_awaited_once()

    assert closed == ["database"]

@pytest.mark.asyncio
async def test_invalid_routing_file_fails_startup_and_closes_resources(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock
    from app.routing import RoutingConfigError

    closed = []
    @asynccontextmanager
    async def fake_db_lifespan(app):
        try:
            yield
        finally:
            closed.append("database")

    groq = SimpleNamespace(aclose=AsyncMock())
    gemini = SimpleNamespace(aclose=AsyncMock())
    monkeypatch.setattr(main, "db_lifespan", fake_db_lifespan)
    monkeypatch.setattr(main, "GroqProvider", lambda: groq)
    monkeypatch.setattr(main, "GeminiProvider", lambda: gemini)
    monkeypatch.setattr(settings, "redis_url", "")
    monkeypatch.setattr(settings, "budget_fail_open", True)
    monkeypatch.setattr(settings, "model_routes_path", "")
    path = tmp_path / "invalid-rules.yaml"
    path.write_text(
        "routes:\n  auto:\n    tiers: {cheap: cheap-first, strong: default}\n"
        "    default: strong\n    rules:\n      - name: broken\n"
        "        tier: cheap\n        when: {max_charrs: 5}\n",
        encoding="utf8",
    )
    monkeypatch.setattr(settings, "routing_rules_path", str(path))
    test_app = FastAPI()
    with pytest.raises(RoutingConfigError, match="invalid-rules.yaml.*unknown condition"):
        async with main.lifespan(test_app):
            pytest.fail("Startup unexpectedly succeeded")
    groq.aclose.assert_awaited_once()
    gemini.aclose.assert_awaited_once()
    assert closed == ["database"]
    assert test_app.state.routing is None
