"""Exercise HTTP quotas with real authentication, routing and Redis Lua."""

import asyncio
import time
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import fakeredis.aioredis
import httpx
import pytest
from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse
from starlette.datastructures import State

from app import main
from app.errors import register_error_handlers
from app.middleware import RequestIDMiddleware
from app.ratelimit import FailOpenRateLimiter, RateLimitDecision, TokenBucketLimiter
from app.ratelimit_deps import require_rate_limited_key
from app.ratelimit_middleware import RateLimitHeadersMiddleware
from app.router import load_router
from app.routes_models import router as models_router
from app.security import generate_api_key, hash_api_key

MODELS = "/v1/models"


def make_key(pool, limit):
    raw = generate_api_key()
    pool.add_key(raw, rate_limit_per_min=limit)
    pool.rows[hash_api_key(raw)]["id"] = uuid4()
    return {"Authorization": f"Bearer {raw}"}


def client_for(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw")


def assert_no_quota(response):
    assert not any(name.startswith("x-ratelimit-") for name in response.headers)
    assert "retry-after" not in response.headers


@pytest.fixture
def server(monkeypatch):
    # Keep Redis TIME fixed so request scheduling cannot refill a bucket.
    monkeypatch.setattr(time, "time", lambda: 1_700_000_000)
    return fakeredis.FakeServer()


@pytest.fixture
async def gateway(fake_pool, server):
    app = FastAPI()
    app.add_middleware(RateLimitHeadersMiddleware)
    app.add_middleware(RequestIDMiddleware)
    register_error_handlers(app)
    app.include_router(models_router)
    app.state.db_pool = fake_pool
    app.state.router = load_router({"groq", "gemini"})
    app.state.stream_calls = 0

    @app.get("/stream", dependencies=[Depends(require_rate_limited_key)])
    async def stream():
        app.state.stream_calls += 1

        async def events():
            yield "data: hello\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"X-Gateway-Provider": "fake"}
        )

    async with fakeredis.aioredis.FakeRedis(server=server, decode_responses=True) as redis:
        app.state.rate_limiter = FailOpenRateLimiter(TokenBucketLimiter(redis))
        yield app


@pytest.fixture
async def http(gateway):
    async with client_for(gateway) as client:
        yield client


async def test_model_list_and_quota_headers(http, gateway, fake_pool):
    headers = make_key(fake_pool, 5)
    for remaining, reset in [(4, 12), (3, 24)]:
        response = await http.get(MODELS, headers=headers)
        assert response.status_code == 200
        assert [row["id"] for row in response.json()["data"]] == gateway.state.router.names()
        assert response.headers["x-ratelimit-limit"] == "5"
        assert response.headers["x-ratelimit-remaining"] == str(remaining)
        assert response.headers["x-ratelimit-reset"] == str(reset)
        assert "retry-after" not in response.headers


async def test_exhausted_bucket_returns_gateway_error(http, fake_pool):
    headers = make_key(fake_pool, 3)
    responses = [await http.get(MODELS, headers=headers) for _ in range(5)]
    assert [r.status_code for r in responses] == [200, 200, 200, 429, 429]
    for response in responses[3:]:
        assert response.headers["retry-after"] == "20"
        assert response.headers["x-ratelimit-limit"] == "3"
        assert response.headers["x-ratelimit-remaining"] == "0"
        assert response.headers["x-ratelimit-reset"] == "60"
        assert response.json()["error"] == {
            "type": "rate_limit_error",
            "code": "rate_limit_exceeded",
            "message": "Rate limit exceeded. Retry after 20 seconds.",
        }


async def test_models_refill_after_exhaustion(http, fake_pool, monkeypatch):
    headers = make_key(fake_pool, 1)
    first = await http.get(MODELS, headers=headers)
    assert first.status_code == 200
    assert first.headers["x-ratelimit-remaining"] == "0"
    rejected = await http.get(MODELS, headers=headers)
    assert rejected.status_code == 429
    assert rejected.headers["retry-after"] == "60"

    # fakeredis TIME reads time.time(). Advance one refill interval, below the 120s TTL.
    refill_at = time.time() + 60
    monkeypatch.setattr(time, "time", lambda: refill_at)
    admitted = await http.get(MODELS, headers=headers)
    assert admitted.status_code == 200
    assert admitted.headers["x-ratelimit-limit"] == "1"
    assert admitted.headers["x-ratelimit-remaining"] == "0"
    assert admitted.headers["x-ratelimit-reset"] == "60"
    assert "retry-after" not in admitted.headers


async def test_rejection_preserves_request_id(http, fake_pool):
    headers = make_key(fake_pool, 1)
    await http.get(MODELS, headers=headers)
    response = await http.get(MODELS, headers={**headers, "X-Request-ID": "quota-test-01"})
    assert response.status_code == 429
    assert response.headers["x-request-id"] == "quota-test-01"


async def test_keys_have_independent_limits(http, fake_pool):
    small, large = make_key(fake_pool, 2), make_key(fake_pool, 10)
    assert [(await http.get(MODELS, headers=small)).status_code for _ in range(3)] == [200, 200, 429]
    response = await http.get(MODELS, headers=large)
    assert response.status_code == 200
    assert response.headers["x-ratelimit-limit"] == "10"
    assert response.headers["x-ratelimit-remaining"] == "9"


async def test_authentication_precedes_charging(http, gateway, fake_pool, monkeypatch):
    headers = make_key(fake_pool, 2)
    limiter = gateway.state.rate_limiter
    check = AsyncMock(wraps=limiter.check)
    monkeypatch.setattr(limiter, "check", check)
    for auth in ({}, {"Authorization": "Bearer invalid"}):
        response = await http.get(MODELS, headers=auth)
        assert response.status_code == 401
        assert_no_quota(response)
    check.assert_not_called()
    first = await http.get(MODELS, headers=headers)
    assert first.headers["x-ratelimit-remaining"] == "1"
    check.assert_awaited_once()
    fake_pool.rows.clear()  # Simulate revocation in the in-memory active-key lookup.
    revoked = await http.get(MODELS, headers=headers)
    assert revoked.status_code == 401
    assert_no_quota(revoked)
    check.assert_awaited_once()


async def test_stream_preserves_headers_and_body(http, fake_pool):
    response = await http.get("/stream", headers=make_key(fake_pool, 5))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-gateway-provider"] == "fake"
    assert response.headers["x-request-id"]
    assert response.headers["x-ratelimit-remaining"] == "4"
    assert response.text == "data: hello\n\ndata: [DONE]\n\n"


async def test_exhaustion_prevents_stream_start(http, gateway, fake_pool):
    headers = make_key(fake_pool, 1)
    assert (await http.get("/stream", headers=headers)).status_code == 200
    rejected = await http.get("/stream", headers=headers)
    assert rejected.status_code == 429
    assert rejected.headers["retry-after"] == "60"
    assert "data:" not in rejected.text
    assert gateway.state.stream_calls == 1


async def test_quota_shared_across_limited_routes(http, gateway, fake_pool):
    headers = make_key(fake_pool, 1)
    assert (await http.get(MODELS, headers=headers)).status_code == 200
    assert (await http.get("/stream", headers=headers)).status_code == 429
    assert gateway.state.stream_calls == 0


async def test_outage_omits_headers_and_recovery_restores_enforcement(http, server, fake_pool):
    headers = make_key(fake_pool, 1)
    assert (await http.get(MODELS, headers=headers)).status_code == 200
    server.connected = False
    try:
        for _ in range(5):
            response = await http.get(MODELS, headers=headers)
            assert response.status_code == 200
            assert_no_quota(response)
    finally:
        server.connected = True
    assert (await http.get(MODELS, headers=headers)).status_code == 429


async def test_unconfigured_limiter_skips_enforcement(http, gateway, fake_pool):
    del gateway.state.rate_limiter
    headers = make_key(fake_pool, 1)
    for _ in range(5):
        response = await http.get(MODELS, headers=headers)
        assert response.status_code == 200
        assert_no_quota(response)


async def test_burst_overrides_capacity(http, gateway, fake_pool):
    gateway.state.rate_limit_burst = 2
    headers = make_key(fake_pool, 60)
    responses = [await http.get(MODELS, headers=headers) for _ in range(3)]
    assert [r.status_code for r in responses] == [200, 200, 429]
    assert responses[-1].headers["x-ratelimit-limit"] == "2"
    assert responses[-1].headers["retry-after"] == "1"


async def test_concurrent_http_limit(http, fake_pool):
    headers = make_key(fake_pool, 5)
    responses = await asyncio.gather(*(http.get(MODELS, headers=headers) for _ in range(20)))
    assert sorted(r.status_code for r in responses) == [200] * 5 + [429] * 15


@pytest.mark.parametrize("scope_type", ["lifespan", "websocket"])
async def test_non_http_passthrough(scope_type):
    app, receive, send = AsyncMock(), AsyncMock(), AsyncMock()
    scope = {"type": scope_type}
    await RateLimitHeadersMiddleware(app)(scope, receive, send)
    app.assert_awaited_once_with(scope, receive, send)


@pytest.mark.parametrize("remaining", [None, 0, 2])
async def test_gateway_owns_only_quota_headers(remaining):
    async def inner(scope, receive, send):
        scope.setdefault("state", {})["rate_limit"] = RateLimitDecision(True, 5, remaining, 0, 12)
        await send({
            "type": "http.response.start",
            "status": 503,
            "headers": [
                (b"x-ratelimit-limit", b"999"),
                (b"x-ratelimit-remaining", b"998"),
                (b"x-ratelimit-reset", b"900"),
                (b"retry-after", b"30"),
                (b"x-gateway-provider", b"fake"),
            ],
        })
        await send({"type": "http.response.body", "body": b"unavailable"})

    async with client_for(RateLimitHeadersMiddleware(inner)) as client:
        response = await client.get("/")
    assert response.status_code == 503
    assert response.headers["retry-after"] == "30"
    assert response.headers["x-gateway-provider"] == "fake"
    assert response.text == "unavailable"
    for name, value in (("limit", 5), ("remaining", remaining), ("reset", 12)):
        expected = [] if remaining is None else [str(value)]
        assert response.headers.get_list(f"x-ratelimit-{name}") == expected


@pytest.mark.parametrize("enabled", [True, False])
async def test_real_gateway_lifecycle_and_models(monkeypatch, fake_pool, server, enabled):
    @asynccontextmanager
    async def fake_db(app):
        app.state.db_pool = fake_pool
        yield

    fake_pool.fetchval = AsyncMock(return_value=1)
    monkeypatch.setattr(main, "db_lifespan", fake_db)
    monkeypatch.setattr(main.app, "state", State({"health": main.HealthTracker()}))
    monkeypatch.setattr(main.settings, "redis_url", "redis://fake" if enabled else "")
    monkeypatch.setattr(main, "GroqProvider", AsyncMock)
    monkeypatch.setattr(main, "GeminiProvider", AsyncMock)
    redis = fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)
    close = AsyncMock(wraps=redis.aclose)
    monkeypatch.setattr(redis, "aclose", close)
    factory = Mock()
    factory.from_url.return_value = redis
    monkeypatch.setattr(main, "Redis", factory)
    headers = make_key(fake_pool, 1)
    try:
        async with main.lifespan(main.app), client_for(main.app) as client:
            for url in ("/health", "/ready", "/v1/providers/status"):
                response = await client.get(url, headers=headers)
                assert response.status_code == 200
                assert_no_quota(response)
            first = await client.get(MODELS, headers=headers)
            second = await client.get(MODELS, headers=headers)
            assert first.status_code == 200
            if enabled:
                factory.from_url.assert_called_once()
                assert main.app.state.redis is redis
                assert second.status_code == 429
                assert second.headers["x-ratelimit-remaining"] == "0"
                assert await redis.exists(f"rl:{next(iter(fake_pool.rows.values()))['id']}")
            else:
                factory.from_url.assert_not_called()
                assert second.status_code == 200
                assert_no_quota(first)
                assert_no_quota(second)
        assert main.app.state.rate_limiter is None
        if enabled:
            close.assert_awaited_once_with()
        else:
            close.assert_not_awaited()
    finally:
        if not close.await_count:
            await redis.aclose()


@pytest.fixture
def lifecycle_resources(monkeypatch):
    @asynccontextmanager
    async def fake_db(app):
        yield

    redis = Mock(aclose=AsyncMock())
    groq, gemini = AsyncMock(), AsyncMock()
    monkeypatch.setattr(main, "db_lifespan", fake_db)
    monkeypatch.setattr(main.settings, "redis_url", "redis://fake")
    monkeypatch.setattr(main, "Redis", Mock(from_url=Mock(return_value=redis)))
    monkeypatch.setattr(main, "GroqProvider", Mock(return_value=groq))
    monkeypatch.setattr(main, "GeminiProvider", Mock(return_value=gemini))
    return redis, groq, gemini


def assert_runtime_state_cleared(app):
    assert not hasattr(app.state, "redis")
    assert app.state.breaker_store is None
    assert app.state.rate_limiter is None


async def test_lifespan_reinitializes_same_app(lifecycle_resources, monkeypatch):
    first, groq, gemini = lifecycle_resources
    second = Mock(aclose=AsyncMock())
    main.Redis.from_url.side_effect = [first, second]
    app = FastAPI()
    async with main.lifespan(app):
        assert app.state.redis is first
        store = app.state.breaker_store
        limiter = app.state.rate_limiter
        assert store is not None and limiter is not None
    assert_runtime_state_cleared(app)
    first.aclose.assert_awaited_once_with()

    monkeypatch.setattr(main.settings, "redis_url", "")
    monkeypatch.setattr(main.settings, "breaker_enabled", False)
    async with main.lifespan(app):
        assert_runtime_state_cleared(app)

    monkeypatch.setattr(main.settings, "breaker_enabled", True)
    async with main.lifespan(app):
        assert not hasattr(app.state, "redis")
        assert isinstance(app.state.breaker_store, main.InMemoryBreakerStore)
        assert app.state.rate_limiter is None
    assert_runtime_state_cleared(app)

    monkeypatch.setattr(main.settings, "redis_url", "redis://fake")
    async with main.lifespan(app):
        assert app.state.redis is second
        assert isinstance(app.state.breaker_store, main.FailOpenBreakerStore)
        assert app.state.breaker_store is not store
        assert isinstance(app.state.rate_limiter, FailOpenRateLimiter)
        assert app.state.rate_limiter is not limiter
    assert_runtime_state_cleared(app)
    first.aclose.assert_awaited_once_with()
    second.aclose.assert_awaited_once_with()
    assert groq.aclose.await_count == gemini.aclose.await_count == 4


async def test_missing_script_support_warns_and_closes(lifecycle_resources, caplog):
    redis, _, _ = lifecycle_resources
    del redis.register_script
    app = FastAPI()
    async with main.lifespan(app):
        assert app.state.rate_limiter is None
        assert "Redis client lacks register_script support" in caplog.text
    assert_runtime_state_cleared(app)
    redis.aclose.assert_awaited_once_with()


@pytest.mark.parametrize("failure", ["breaker", "gemini", "router", "shutdown"])
async def test_lifespan_cleans_up_after_failure(lifecycle_resources, monkeypatch, failure):
    redis, groq, gemini = lifecycle_resources
    app = FastAPI()
    error = RuntimeError("simulated failure")
    if failure == "breaker":
        redis.register_script.side_effect = error
    elif failure == "gemini":
        main.GeminiProvider.side_effect = error
    elif failure == "router":
        monkeypatch.setattr(main, "load_router", Mock(side_effect=error))
    else:
        gemini.aclose.side_effect = error

    with pytest.raises(RuntimeError, match="simulated failure"):
        async with main.lifespan(app):
            assert failure == "shutdown"
            assert app.state.rate_limiter is not None
    assert_runtime_state_cleared(app)
    redis.aclose.assert_awaited_once_with()
    if failure != "breaker":
        groq.aclose.assert_awaited_once_with()
    if failure in ("router", "shutdown"):
        gemini.aclose.assert_awaited_once_with()
