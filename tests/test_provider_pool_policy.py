"""Provider pool policy at the HTTP, breaker and Redis admission boundaries."""
import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import fakeredis.aioredis
import httpcore
import httpx
import pytest
from fastapi import FastAPI
from redis import exceptions as redis_errors

from app import main
from app.breaker import BreakerConfig, CircuitBreakers, InMemoryBreakerStore
from app.config import settings
from app.provider_health import HealthTracker
from app.provider_keys import KeyPool, RpmUnavailable, load_provider_keys
from app.providers.base import ProviderError
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.resilience import call_with_fallback
from app.router import Target
from app.schemas import ChatCompletionRequest
from app.streaming import stream_response


def request():
    return ChatCompletionRequest(model="model", messages=[{"role": "user", "content": "hello"}])


def pool_for(cls, rpm=None, limiter=None):
    return KeyPool(cls.name, load_provider_keys(cls.name, "fake-a,fake-b", rpm), limiter=limiter)


def assert_idle(pool):
    assert not any(pool._pending.values())
    assert all(s["in_flight"] == 0 for s in pool.stats().values())


def success(stream=False, truncate=False):
    choice = {"index": 0, "finish_reason": None if truncate else "stop",
              "delta" if stream else "message": {"role": "assistant", "content": "ok"}}
    data = {"id": "x", "model": "model", "created": 1, "choices": [choice]}
    if stream:
        end = "" if truncate else "data: [DONE]\n\n"
        return httpx.Response(200, text=f"data: {json.dumps(data)}\n\n{end}")
    return httpx.Response(200, json=data)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("case,retries,expected_calls,error,opened", [
    ("rotate", 1, 2, None, False),
    ("credential", 1, 2, None, False),
    ("rotate", 0, 1, "provider_rate_limited", False),
    ("both", 1, 2, "provider_rate_limited", False),
    ("shared", 1, 1, "provider_circuit_open", True),
    ("down", 1, 1, "provider_circuit_open", True),
    ("timeout", 1, 1, "provider_circuit_open", True),
    ("auth", 1, 1, "provider_auth_error", False),
])
async def test_breaker_attribution(monkeypatch, stream, case, retries, expected_calls, error, opened):
    monkeypatch.setattr(settings, "breaker_enabled", True)
    monkeypatch.setattr(settings, "breaker_failure_threshold", 1)
    monkeypatch.setattr(settings, "retry_max_retries", retries)
    monkeypatch.setattr(settings, "retry_base_delay", 0)
    calls = []
    health = HealthTracker()
    store = InMemoryBreakerStore()
    pool = pool_for(GroqProvider)

    def handle(req):
        calls.append(req.headers["authorization"])
        if case == "timeout":
            raise httpx.ReadTimeout("synthetic")
        if case == "down":
            return httpx.Response(503)
        if case == "auth":
            return httpx.Response(401)
        if case == "shared":
            return httpx.Response(429, headers={"x-ratelimit-scope": "provider"})
        if case == "credential" and len(calls) == 1:
            return httpx.Response(429, headers={"x-ratelimit-scope": "key", "retry-after": "30"})
        if case == "both" or len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "30"})
        return success(stream)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GroqProvider(key_pool=pool, client=client)
        if case in ("credential", "shared"):
            # Synthetic trusted contract, not a claim about real Groq headers.
            monkeypatch.setattr(provider, "_throttle_scope",
                                lambda response: {"key": "credential", "provider": "provider"}[
                                    response.headers["x-ratelimit-scope"]
                                ])
        targets = [Target("groq", "model")]

        async def attempt(target):
            async with health.track(target.provider):
                return await provider.chat(request())

        async def invoke():
            if stream:
                response = await stream_response({"groq": provider}, targets, request(), health, store)
                assert "[DONE]" in "".join([chunk async for chunk in response.body_iterator])
            else:
                result, _, _ = await call_with_fallback(targets, attempt, breaker_store=store)
                assert result.choices[0].message.content == "ok"

        if error:
            with pytest.raises(ProviderError) as caught:
                await invoke()
            assert caught.value.code == error
        else:
            await invoke()
        assert calls == ["Bearer fake-a", "Bearer fake-b"][:expected_calls]
        assert await CircuitBreakers(store).state_name("groq") == ("open" if opened else "closed")
        assert health.provider_status("groq")["window"]["errors"] == int(opened)
        if case in ("rotate", "both"):
            assert pool.stats()["groq-1"]["rate_limited"] == 1
        assert_idle(pool)


async def test_neutral_rejection_releases_half_open_permit():
    now = 10
    breaker = CircuitBreakers(InMemoryBreakerStore(), BreakerConfig(failure_threshold=1, cooldown_seconds=1),
                              clock=lambda: now)
    with pytest.raises(ProviderError):
        async with breaker.guard("groq"):
            raise ProviderError(503, "provider_error", "down", True)
    now += 2
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(429))) as client:
        provider = GroqProvider(key_pool=pool_for(GroqProvider), client=client)
        with pytest.raises(ProviderError) as caught:
            async with breaker.guard("groq"):
                await provider.chat(request())
        assert caught.value.code == "provider_rate_limited"
        async with breaker.guard("groq"):
            pass
        assert await breaker.state_name("groq") == "closed"


@pytest.mark.parametrize("stream", [False, True])
async def test_gemini_fallback_only_before_output(stream, monkeypatch):
    monkeypatch.setattr(settings, "retry_max_retries", 1)
    calls = []

    def handle(req):
        if "authorization" in req.headers:
            calls.append("groq")
            return success(True, truncate=True) if stream else httpx.Response(401)
        calls.append("gemini")
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        providers = {cls.name: cls(client=client, key_pool=pool_for(cls))
                     for cls in (GroqProvider, GeminiProvider)}
        targets = [Target(name, "model") for name in providers]
        store = InMemoryBreakerStore()
        if stream:
            response = await stream_response(providers, targets, request(), HealthTracker(), store)
            wire = "".join([part async for part in response.body_iterator])
            assert "ok" in wire and "stream_truncated" in wire and "[DONE]" not in wire
            assert calls == ["groq"]
        else:
            _, target, fallbacks = await call_with_fallback(
                targets, lambda t: providers[t.provider].chat(request()), breaker_store=store)
            assert calls == ["groq", "gemini"] and target.provider == "gemini" and fallbacks == 1
        for provider in providers.values():
            assert_idle(provider.key_pool)


INFO = {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}
DENIED = dict(INFO, reason="IAM_PERMISSION_DENIED")
MESSAGE = {"message": "Invalid API key"}
LOCALIZED = {"@type": "type.googleapis.com/google.rpc.LocalizedMessage", "locale": "en", **MESSAGE}
HELP = {"@type": "type.googleapis.com/google.rpc.Help", "links": [{"url": "https://example.invalid/help"}]}


def help_case(case, links, expected=False):
    return pytest.param(403, dict(MESSAGE, details=[INFO, dict(HELP, links=links)]),
                        expected, id="supp-" + case)


def locale_case(case, locale, expected=False):
    return pytest.param(400, dict(MESSAGE, details=[INFO, dict(LOCALIZED, locale=locale)]),
                        expected, id="supp-" + case)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status,body,invalid", [
    help_case("url-malformed", [{"url": "not a URL"}]),
    help_case("url-missing-host", [{"url": "https:///help"}]),
    help_case("url-scheme", [{"url": "ftp://example.invalid/help"}]),
    help_case("url-whitespace", [{"url": "https://example.invalid/a b"}]),
    help_case("url-port", [{"url": "https://example.invalid:65536"}]),
    help_case("url-bracket", [{"url": "http://[::1"}]),
    help_case("url-host-label", [{"url": "https://-broken.invalid"}]),
    help_case("url-escape", [{"url": "https://example.invalid/%ZZ"}]),
    help_case("url-valid", [{"url": "http://docs.invalid:8080/help?q=a%20b"}], True),
    help_case("url-ipv6", [{"url": "https://[::1]/help"}], True),
    help_case("empty-links", []),
    help_case("description-type", [{"url": "https://example.invalid", "description": 42}]),
    help_case("description-informational", [
        {"url": "https://example.invalid", "description": "Permission denied for model"}
    ], True),
    locale_case("locale-whitespace", "not a locale"),
    locale_case("locale-malformed", "en--US"),
    locale_case("locale-region", "en-US", True),
    locale_case("locale-script-region", "zh-Hans-CN", True),
    (401, {}, True), (403, {"details": [INFO]}, True),
    (403, {"message": "Resource denied", "details": [DENIED]}, False),
    (403, {}, False), (403, dict(MESSAGE, details=[DENIED]), False),
    (400, MESSAGE, True), (400, dict(MESSAGE, details=[INFO]), True),
    (400, dict(MESSAGE, details=[DENIED]), False),
    (400, dict(MESSAGE, details=[None]), False),
    (400, dict(MESSAGE, details=None), False),
    (400, dict(MESSAGE, details=[{"@type": "unknown"}]), False),
    (400, dict(MESSAGE, details=[INFO, DENIED]), False),
    pytest.param(403, MESSAGE, True, id="absent-details"),
    pytest.param(400, dict(MESSAGE, details=[]), True, id="empty-details"),
    pytest.param(403, {"details": [dict(INFO, metadata=42)]}, False, id="bad-metadata"),
    pytest.param(400, dict(MESSAGE, details=[dict(INFO, metadata={"service": 42})]), False,
                 id="bad-metadata-value"),
    pytest.param(400, dict(MESSAGE, details=[dict(INFO, domain=False)]), False, id="bad-domain"),
    pytest.param(403, dict(MESSAGE, details=[dict(HELP, links=42)]), False, id="bad-links"),
    pytest.param(400, dict(MESSAGE, details=[INFO, dict(HELP, links=[{"url": 42}])]), False,
                 id="bad-link-url"),
    pytest.param(403, dict(MESSAGE, details=[INFO, dict(LOCALIZED, locale=42)]), False, id="bad-locale"),
    pytest.param(400, dict(MESSAGE, details=[INFO, dict(LOCALIZED, message=None)]), False, id="bad-message"),
    pytest.param(403, dict(MESSAGE, details=[dict(LOCALIZED, message="Permission denied for model")]),
                 False, id="permission-denied"),
    pytest.param(403, dict(MESSAGE, details=[INFO, dict(LOCALIZED, message="Permission denied")]),
                 False, id="conflicting-localization"),
    pytest.param(400, dict(MESSAGE, details=[LOCALIZED, HELP]), False, id="supplements-only"),
    pytest.param(403, {"details": [LOCALIZED, HELP, dict(INFO, metadata={"service": "example"})]},
                 True, id="confirmed-with-supplements"),
    (400, {"message": "Invalid temperature"}, False),
])
async def test_gemini_evidence(stream, status, body, invalid):
    pool = pool_for(GeminiProvider)
    transport = httpx.MockTransport(lambda req: httpx.Response(status, json={"error": body}))
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(key_pool=pool, client=client)
        with pytest.raises(ProviderError) as caught:
            if stream:
                await anext(provider.stream(request()))
            else:
                await provider.chat(request())
        err = caught.value
        ordinary = body.get("message") == "Invalid temperature"
        assert err.code == ("provider_bad_request" if ordinary else "provider_auth_error")
        assert err.fallback_eligible == (not ordinary)
        assert (err.failure_scope == "credential") == invalid
        if status == 403 and not invalid:
            assert err.failure_scope == ("resource" if body.get("message") == "Resource denied" else "unconfirmed")
            assert not err.counts_against_provider
        assert pool.stats()["gemini-1"]["invalid"] == int(invalid)
        if invalid:
            assert not err.counts_against_provider
            assert 3590 < pool._local_cooldown["gemini-1"] - pool._clock() <= 3600
        else:
            assert "gemini-1" not in pool._local_cooldown
            assert "gemini-1" not in pool._persistent
        assert_idle(pool)



@pytest.mark.parametrize("cls", [GroqProvider, GeminiProvider])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure,category", [
    (None, "not configured"),
    (redis_errors.AuthenticationError, "access denied"),
    (redis_errors.AuthorizationError, "access denied"),
    (redis_errors.NoPermissionError, "access denied"),
    (redis_errors.ConnectionError, "connection unavailable"),
    (redis_errors.TimeoutError, "connection unavailable"),
    (redis_errors.ResponseError, "script failure"),
    (ValueError, "script failure"),
])
async def test_rpm_failure_blocks_dispatch(cls, stream, failure, category, caplog):
    check = AsyncMock(side_effect=failure("private-sentinel") if failure else None)
    pool = pool_for(cls, 1, Mock(check_provider=check) if failure else None)
    handle = Mock(side_effect=AssertionError("unexpected HTTP dispatch"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = cls(client=client, key_pool=pool)
        with pytest.raises(ProviderError) as caught:
            if stream:
                await anext(provider.stream(request()))
            else:
                await provider.chat(request())
        err = caught.value
        assert err.status_code == 503 and err.code == "provider_rpm_unavailable"
        assert not err.counts_against_provider and not err.retryable and not err.fallback_eligible
        assert err.retry_after == 5 and err.upstream_status is None
        assert "private-sentinel" not in repr(err.to_dict()) + str(err) + caplog.text
        if failure:
            assert category in caplog.text
            check.assert_awaited_once()
        handle.assert_not_called()
        assert_idle(pool)


@pytest.mark.parametrize("cls", [GroqProvider, GeminiProvider])
async def test_rpm_outage_recovery_and_denial(cls):
    pool = KeyPool(cls.name, load_provider_keys(cls.name, "dummy", 1))
    payload = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
    handle = Mock(side_effect=lambda req: success() if cls is GroqProvider else httpx.Response(200, json=payload))
    server = fakeredis.FakeServer()
    async with fakeredis.aioredis.FakeRedis(server=server) as redis, httpx.AsyncClient(
        transport=httpx.MockTransport(handle)
    ) as client:
        provider = cls(client=client, key_pool=pool)
        await main.verify_rpm_redis(redis, cls.name)
        provider.bind_redis(redis)
        server.connected = False
        try:
            with pytest.raises(ProviderError) as caught:
                await provider.chat(request())
            assert caught.value.code == "provider_rpm_unavailable"
            handle.assert_not_called()
        finally:
            server.connected = True
        assert (await provider.chat(request())).choices[0].message.content == "ok"
        with pytest.raises(ProviderError) as denied:
            await provider.chat(request())
        assert denied.value.code == "provider_keys_unavailable"
        assert 0 < denied.value.retry_after <= 60
        assert handle.call_count == 1
        assert_idle(pool)


@pytest.mark.parametrize("name", ["groq", "gemini"])
@pytest.mark.parametrize("case", ["no_url", "no_lua", "not_callable", "offline", "acl", "auth", "wrong_response"])
async def test_rpm_startup_rejects_unusable_redis(monkeypatch, name, case):
    @asynccontextmanager
    async def db(app):
        yield

    redis = Mock(aclose=AsyncMock())
    if case == "no_lua":
        redis.register_script = None
    elif case == "not_callable":
        redis.register_script.return_value = None
    elif case == "wrong_response":
        redis.register_script.return_value = AsyncMock(return_value=0)
    else:
        error = {"acl": redis_errors.NoPermissionError, "auth": redis_errors.AuthenticationError}.get(
            case, redis_errors.ConnectionError
        )
        redis.register_script.return_value = AsyncMock(side_effect=error("private-sentinel"))
    factory = Mock(return_value=redis)
    monkeypatch.setattr(main, "db_lifespan", db)
    monkeypatch.setattr(main.Redis, "from_url", factory)
    monkeypatch.setattr(settings, "redis_url", "" if case == "no_url" else "redis://fake")
    monkeypatch.setattr(settings, name + "_key_rpm", 1)
    monkeypatch.setattr(settings, "loadtest_fake_only", False)
    app = FastAPI()
    with pytest.raises((ValueError, RpmUnavailable), match="Provider RPM") as caught:
        async with main.lifespan(app):
            pytest.fail("startup incorrectly succeeded")
    assert "private-sentinel" not in str(caught.value)
    if case == "no_url":
        factory.assert_not_called()
    else:
        redis.aclose.assert_awaited_once()
    assert not hasattr(app.state, "redis")



async def test_rotation_cannot_bypass_second_credentials_rpm():
    check = AsyncMock(side_effect=[Mock(allowed=True), Mock(allowed=False, retry_after_s=12)])
    pool = pool_for(GroqProvider, 1, Mock(check_provider=check))
    handle = Mock(return_value=httpx.Response(429, headers={"retry-after": "30"}))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GroqProvider(client=client, key_pool=pool)
        with pytest.raises(ProviderError) as caught:
            await call_with_fallback([Target("groq", "model")], lambda t: provider.chat(request()),
                                     max_retries=1, base_delay=0)
        assert caught.value.code == "provider_keys_unavailable"
        assert caught.value.retry_after == 12
        assert handle.call_count == 1 and check.await_count == 2
        assert_idle(pool)


def test_provider_rejects_unusable_bucket_script():
    pool = pool_for(GroqProvider, 1)
    provider = GroqProvider(key_pool=pool, client=Mock())
    with pytest.raises(RpmUnavailable):
        provider.bind_redis(Mock(register_script=Mock(return_value=None)))


async def run_targets(providers, targets, health, store, stream):
    if stream:
        response = await stream_response(providers, targets, request(), health, store)
        assert "[DONE]" in "".join([part async for part in response.body_iterator])
        return int(response.headers["X-Gateway-Fallbacks"])

    async def attempt(target):
        async with health.track(target.provider):
            return await providers[target.provider].chat(request().model_copy(update={"model": target.model}))

    result, _, count = await call_with_fallback(targets, attempt, breaker_store=store)
    assert result.choices[0].message.content == "ok"
    return count


def gemini_success(stream):
    body = {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
    return httpx.Response(200, text=f"data: {json.dumps(body)}\n\n") if stream else httpx.Response(200, json=body)


@pytest.fixture
def threshold_one(monkeypatch):
    monkeypatch.setattr(settings, "breaker_enabled", True)
    monkeypatch.setattr(settings, "breaker_failure_threshold", 1)
    monkeypatch.setattr(settings, "retry_max_retries", 1)
    monkeypatch.setattr(settings, "retry_base_delay", 0)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("level", ["org", "project", None])
async def test_groq_permission_fallback(threshold_one, stream, level):
    pool = KeyPool("groq", load_provider_keys("groq", "fake-a", None))
    health, store = HealthTracker(), InMemoryBreakerStore()
    calls = []
    error = {"message": "private-sentinel"}
    if level:
        error.update(type="permissions_error", code=f"model_permission_blocked_{level}")

    def handle(req):
        model = json.loads(req.content)["model"]
        calls.append(model)
        if model == "restricted":
            return httpx.Response(403, json={"error": error})
        if model == "available":
            return success(stream)
        return httpx.Response(401 if level else 503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        providers = {"groq": GroqProvider(client=client, key_pool=pool)}
        restricted = Target("groq", "restricted")
        breaker = CircuitBreakers(store)
        with pytest.raises(ProviderError) as denied:
            await run_targets(providers, [restricted], health, store, stream)
        err = denied.value
        assert await breaker.state_name("groq") == "closed"
        assert err.failure_scope == ("resource" if level else "unconfirmed")
        assert err.upstream_status == 403 and err.code == "provider_auth_error"
        assert err.fallback_eligible and not err.retryable and not err.counts_against_provider
        assert "private-sentinel" not in str(err.to_dict())
        targets = [restricted, Target("groq", "available")]
        assert await run_targets(providers, targets, health, store, stream) == 1
        assert calls == ["restricted", "restricted", "available"]
        assert health.provider_status("groq")["window"]["errors"] == 0
        assert pool.stats()["groq-1"]["invalid"] == 0
        assert_idle(pool)

        # A subsequent genuine credential rejection or outage must retain its scope.
        with pytest.raises(ProviderError) as failure:
            await run_targets(providers, [Target("groq", "failure")], health, store, stream)
        assert calls[3:] == ["failure"]
        assert failure.value.code == ("provider_auth_error" if level else "provider_circuit_open")
        assert await breaker.state_name("groq") == ("closed" if level else "open")
        assert health.provider_status("groq")["window"]["errors"] == int(not level)
        assert pool.stats()["groq-1"]["invalid"] == int(bool(level))
        assert_idle(pool)


class GroqDeniedBody(httpx.AsyncByteStream):
    def __init__(self, mode):
        self.mode = mode
        self.reading = asyncio.Event()
        self.closes = 0

    async def __aiter__(self):
        self.reading.set()
        if self.mode == "nested":
            yield b"[" * 10000 + b"]" * 10000
            return
        if self.mode == "cancel":
            await asyncio.Event().wait()
        raise httpx.ReadError("private-read")

    async def aclose(self):
        self.closes += 1
        if self.mode != "nested":
            raise httpx.CloseError("private-close")


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("mode", ["read-close", "nested", "cancel"])
async def test_groq_denied_body(threshold_one, stream, mode):
    pool = KeyPool("groq", load_provider_keys("groq", "fake-a", None))
    health, store = HealthTracker(), InMemoryBreakerStore()
    first = GroqDeniedBody(mode)
    bodies, calls = [], []

    def handle(req):
        calls.append(json.loads(req.content)["model"])
        if calls[-1] == "available":
            return success(stream)
        bodies.append(GroqDeniedBody(mode) if bodies else first)
        return httpx.Response(403, headers={"Content-Type": "application/json"}, stream=bodies[-1])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        providers = {"groq": GroqProvider(client=client, key_pool=pool)}
        targets = [Target("groq", "restricted"), Target("groq", "available")]
        if mode == "cancel":
            task = asyncio.create_task(run_targets(providers, targets, health, store, stream))
            try:
                await asyncio.wait_for(first.reading.wait(), 2)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)
                assert calls == ["restricted"]
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        else:
            assert await run_targets(providers, targets, health, store, stream) == 1
            assert calls == ["restricted", "available"]
            with pytest.raises(ProviderError) as caught:
                await run_targets(providers, targets[:1], health, store, stream)
            err = caught.value
            assert err.upstream_status == 403 and err.failure_scope == "unconfirmed"
            assert err.fallback_eligible and not err.retryable and not err.counts_against_provider
            assert "private-" not in str(err.to_dict())
            assert calls == ["restricted", "available", "restricted"]
        assert bodies and all(b.reading.is_set() and b.closes == 1 for b in bodies)
        assert await CircuitBreakers(store).state_name("groq") == "closed"
        assert health.provider_status("groq")["window"]["errors"] == 0
        assert pool.stats()["groq-1"]["invalid"] == 0
        assert pool.cooldown_wait_s() == 0
        assert_idle(pool)


class ResetWire(httpcore.AsyncNetworkStream):
    """Feed the installed HTTP/1.1 stack without opening a socket."""

    def __init__(self, mode, reading):
        self.mode = mode
        self.reading = reading
        self.reads = self.closes = 0

    async def write(self, buffer, timeout=None):
        pass

    async def read(self, max_bytes, timeout=None):
        self.reads += 1
        if self.mode == "before":
            raise ConnectionResetError("private-reset")
        if self.reads == 1:
            return b"HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: 99\r\n\r\n{"
        self.reading.set()
        if self.mode == "cancel":
            await asyncio.Event().wait()
        raise httpcore.ReadError("private-read")

    async def aclose(self):
        self.closes += 1
        if self.mode != "before":
            raise ConnectionResetError("private-close")


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("mode", ["read-reset", "cancel", "before"])
async def test_groq_transport_reset(threshold_one, stream, mode, caplog):
    pool = KeyPool("groq", load_provider_keys("groq", "fake-a", None))
    health, store = HealthTracker(), InMemoryBreakerStore()
    wires, calls = [], []
    reading = asyncio.Event()
    transport = httpx.AsyncHTTPTransport()

    async def connect(**kwargs):
        wire = ResetWire(mode, reading)
        wires.append(wire)
        return wire

    transport._pool._network_backend = Mock(connect_tcp=connect)

    async def dispatch(req):
        calls.append(json.loads(req.content)["model"])
        if calls[-1] == "available":
            return success(stream)
        return await transport.handle_async_request(req)

    async with transport, httpx.AsyncClient(transport=httpx.MockTransport(dispatch)) as client:
        provider = GroqProvider(client=client, key_pool=pool, base_url="http://offline.invalid")
        targets = [Target("groq", model) for model in ("restricted", "available")]

        async def run(chain):
            return await run_targets({"groq": provider}, chain, health, store, stream)

        if mode == "cancel":
            task = asyncio.create_task(run(targets))
            try:
                await asyncio.wait_for(reading.wait(), 2)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        elif mode == "before":
            with pytest.raises(ProviderError) as caught:
                await run(targets[:1])
            assert caught.value.code == "provider_circuit_open"
        else:
            assert await run(targets) == 1
            with pytest.raises(ProviderError) as caught:
                await run(targets[:1])
            err = caught.value
            assert err.upstream_status == 403 and err.failure_scope == "unconfirmed"
            assert not err.counts_against_provider and err.fallback_eligible and not err.retryable
            assert "private-" not in str(err.to_dict())
        outage = mode == "before"
        assert calls == (["restricted"] if mode in ("before", "cancel")
                         else ["restricted", "available", "restricted"])
        assert await CircuitBreakers(store).state_name("groq") == ("open" if outage else "closed")
        assert health.provider_status("groq")["window"]["errors"] == int(outage)
        assert pool.stats()["groq-1"]["invalid"] == 0 and pool.cooldown_wait_s() == 0
        assert_idle(pool)
    assert len(wires) == calls.count("restricted")
    assert all(w.closes == 1 and w.reads == (1 if outage else 2) for w in wires)
    assert "private-" not in caplog.text


@pytest.mark.parametrize("stream", [False, True])
async def test_groq_explicit_close_reset(threshold_one, stream, caplog):
    # Isolate HTTPX response cleanup from HTTP Core's separate pool shutdown.
    body = GroqDeniedBody("read-close")
    body.aclose = AsyncMock(side_effect=ConnectionResetError("private-close"))
    denied = httpx.Response(403, stream=body)
    handle = Mock(side_effect=[denied, success(stream)])
    pool = KeyPool("groq", load_provider_keys("groq", "fake-a", None))
    health, store = HealthTracker(), InMemoryBreakerStore()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GroqProvider(client=client, key_pool=pool)
        targets = [Target("groq", model) for model in ("restricted", "available")]
        assert await run_targets({"groq": provider}, targets, health, store, stream) == 1
    body.aclose.assert_awaited_once()
    assert not body.reading.is_set() and denied.is_closed and handle.call_count == 2
    assert await CircuitBreakers(store).state_name("groq") == "closed"
    assert health.provider_status("groq")["window"]["errors"] == 0
    assert pool.cooldown_wait_s() == 0 and "private-close" not in caplog.text
    assert_idle(pool)


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("failure", [ConnectionResetError, httpx.CloseError])
async def test_groq_cancel_during_close(threshold_one, stream, failure):
    closing = asyncio.Event()

    async def close():
        closing.set()
        try:
            await asyncio.Event().wait()
        finally:
            raise failure("private-close")

    body = GroqDeniedBody("read-close")
    body.aclose = AsyncMock(side_effect=close)
    denied = httpx.Response(403, headers={"Content-Type": "application/json"}, stream=body)
    handle = Mock(side_effect=[denied, success(stream)])
    pool = pool_for(GroqProvider)
    health, store = HealthTracker(), InMemoryBreakerStore()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GroqProvider(client=client, key_pool=pool)
        targets = [Target("groq", model) for model in ("restricted", "available")]
        task = asyncio.create_task(run_targets({"groq": provider}, targets, health, store, stream))
        try:
            await asyncio.wait_for(closing.wait(), 2)
            assert body.reading.is_set() and task.cancelling() == 0
            assert task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            assert task.cancelled() and task.cancelling() == 1
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    handle.assert_called_once()
    body.aclose.assert_awaited_once()
    assert await CircuitBreakers(store).state_name("groq") == "closed"
    assert health.provider_status("groq")["window"]["errors"] == 0
    assert pool.cooldown_wait_s() == 0
    assert_idle(pool)


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("mode", ["child", "prior-cancel", "before"])
async def test_groq_child_cancel_reset(threshold_one, stream, mode):
    child = asyncio.get_running_loop().create_future()
    child.cancel()

    class ChildReset(httpx.AsyncByteStream):
        async def __aiter__(self):
            try:
                yield await child
            except asyncio.CancelledError:
                raise ConnectionResetError("private-reset")

    calls = []

    async def handle(req):
        calls.append(json.loads(req.content)["model"])
        if mode == "before":
            await anext(ChildReset().__aiter__())
        if calls[-1] == "available":
            return success(stream)
        return httpx.Response(403, headers={"Content-Type": "application/json"}, stream=ChildReset())

    pool = KeyPool("groq", load_provider_keys("groq", "fake-a", None))
    health, store = HealthTracker(), InMemoryBreakerStore()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GroqProvider(client=client, key_pool=pool)
        targets = [Target("groq", model) for model in ("restricted", "available")]

        async def run():
            if mode == "prior-cancel":
                # An already handled request can leave a nonzero cancellation count.
                asyncio.current_task().cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.Event().wait()
            return await run_targets({"groq": provider}, targets, health, store, stream)

        task = asyncio.create_task(run())
        if mode == "before":
            with pytest.raises(ProviderError) as caught:
                await task
            assert caught.value.code == "provider_circuit_open"
            assert calls == ["restricted"]
        else:
            assert await task == 1
            assert calls == ["restricted", "available"]
        assert child.cancelled() and not task.cancelled()
        assert task.cancelling() == int(mode == "prior-cancel")
        assert await CircuitBreakers(store).state_name("groq") == ("open" if mode == "before" else "closed")
        assert health.provider_status("groq")["window"]["errors"] == int(mode == "before")
        assert pool.cooldown_wait_s() == 0
        assert_idle(pool)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("detail,scope", [(DENIED, "resource"), (INFO, "credential"), (None, "unconfirmed")])
async def test_gemini_permission_fallback(threshold_one, stream, detail, scope):
    pool = pool_for(GeminiProvider)
    health, store = HealthTracker(), InMemoryBreakerStore()
    calls, responses = [], []
    body = {"error": {"details": [detail] if detail else []}}

    def handle(req):
        calls.append((req.url.path, req.headers["x-goog-api-key"]))
        response = httpx.Response(403, json=body) if len(calls) == 1 else gemini_success(stream)
        responses.append(response)
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GeminiProvider(client=client, key_pool=pool)
        targets = [Target("gemini", model) for model in ("restricted", "available")]
        assert await run_targets({"gemini": provider}, targets, health, store, stream) == 1
        assert len(calls) == 2 and "restricted" in calls[0][0] and "available" in calls[1][0]
        assert [key for _, key in calls] == ["fake-a", "fake-b"]
        assert all(resp.is_closed for resp in responses)
        assert await CircuitBreakers(store).state_name("gemini") == "closed"
        status = health.provider_status("gemini")
        assert status["window"]["errors"] == status["consecutive_failures"] == 0
        assert ("gemini-1" in pool._local_cooldown) == (scope == "credential")
        async with pool.lease() as lease:
            assert lease.key.id == ("gemini-2" if scope == "credential" else "gemini-1")
        assert_idle(pool)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("cls", [GeminiProvider, GroqProvider])
@pytest.mark.parametrize("size", [1, 2])
async def test_unconfirmed_exhaustion_and_recovery(threshold_one, monkeypatch, stream, cls, size):
    now = 100
    monkeypatch.setattr(settings, "retry_max_retries", size - 1)
    pool = KeyPool(cls.name, load_provider_keys(cls.name, "dummy" if size == 1 else "one,two"), clock=lambda: now)
    health, store = HealthTracker(clock=lambda: now), InMemoryBreakerStore()
    replies = []

    def handle(req):
        if len(replies) < size:
            # Neither header is trusted by either production adapter.
            scope = "provider" if not replies else "key"
            reply = httpx.Response(429, headers={"Retry-After": "30", "X-RateLimit-Scope": scope})
        else:
            reply = gemini_success(stream) if cls is GeminiProvider else success(stream)
        replies.append(reply)
        return reply

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = cls(client=client, key_pool=pool)
        args = ({cls.name: provider}, [Target(cls.name, "model")], health, store, stream)
        for code, scope in [("provider_rate_limited", "unconfirmed"), ("provider_keys_unavailable", "pool")]:
            with pytest.raises(ProviderError) as caught:
                await run_targets(*args)
            assert (caught.value.code, caught.value.failure_scope) == (code, scope)
            assert caught.value.fallback_eligible and caught.value.retry_after == 30
            assert len(replies) == size and all(r.is_closed for r in replies)
            assert await CircuitBreakers(store).state_name(cls.name) == "closed"
            status = health.provider_status(cls.name)
            assert status["status"] == "degraded" and status["window"]["errors"] == 0
            assert all(v["rate_limited"] == 1 for v in pool.stats().values())
            assert_idle(pool)
        now += 31
        assert await run_targets(*args) == 0
        assert health.provider_status(cls.name)["status"] == "healthy"
        assert len(replies) == size + 1
        assert_idle(pool)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("primary", [GeminiProvider, GroqProvider])
async def test_throttled_target_falls_back(threshold_one, monkeypatch, stream, primary):
    monkeypatch.setattr(settings, "retry_max_retries", 0)
    secondary = GeminiProvider if primary is GroqProvider else GroqProvider
    replies = [httpx.Response(429), gemini_success(stream) if secondary is GeminiProvider else success(stream)]
    handle = Mock(side_effect=replies)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        providers = {cls.name: cls(client=client, key_pool=pool_for(cls)) for cls in (primary, secondary)}
        targets = [Target(name, "model") for name in providers]
        health, store = HealthTracker(), InMemoryBreakerStore()
        assert await run_targets(providers, targets, health, store, stream) == 1
        assert handle.call_count == 2 and all(r.is_closed for r in replies)
        assert health.provider_status(primary.name)["window"]["errors"] == 0
        for provider in providers.values():
            assert_idle(provider.key_pool)


@pytest.mark.parametrize("command", ["HMGET", "EXISTS", "HSET", "EXPIRE", "PTTL", "TIME", "DEL"])
async def test_rpm_probe_denied_command(monkeypatch, command):
    async with fakeredis.aioredis.FakeRedis() as redis:
        await redis.set("gw:provider_rl:groq:existing", "unchanged")
        register = redis.register_script

        def deny(script):
            # Inject rejection at the actual Lua command. A TIME-only probe
            # would miss the denied operation and incorrectly pass startup.
            return register(script.replace("'" + command + "'", "'DENIED_COMMAND'"))

        monkeypatch.setattr(redis, "register_script", deny)
        with pytest.raises(RpmUnavailable):
            await main.verify_rpm_redis(redis, "groq")
        assert await redis.keys("*") == [b"gw:provider_rl:groq:existing"]
        assert await redis.get("gw:provider_rl:groq:existing") == b"unchanged"


async def test_rpm_probe_collision_and_cleanup(monkeypatch):
    async with fakeredis.aioredis.FakeRedis() as redis:
        monkeypatch.setattr("app.provider_keys.uuid4", lambda: Mock(hex="fixed"))
        name = "gw:provider_rl:gemini:probe:fixed"
        await redis.set(name, "keep")
        with pytest.raises(RpmUnavailable):
            await main.verify_rpm_redis(redis, "gemini")
        assert await redis.get(name) == b"keep"
        await main.verify_rpm_redis(redis, "groq")
        assert await redis.keys("*") == [name.encode()]


@pytest.mark.parametrize("stream", [False, True])
async def test_gemini_outage_still_opens_breaker(threshold_one, stream):
    health, store = HealthTracker(), InMemoryBreakerStore()
    response = httpx.Response(503)
    handle = Mock(return_value=response)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GeminiProvider(client=client, key_pool=pool_for(GeminiProvider))
        with pytest.raises(ProviderError) as caught:
            await run_targets({"gemini": provider}, [Target("gemini", "model")], health, store, stream)
        assert caught.value.code == "provider_circuit_open"
        assert handle.call_count == 1 and response.is_closed
        assert await CircuitBreakers(store).state_name("gemini") == "open"
        assert health.provider_status("gemini")["window"]["errors"] == 1
        assert not provider.key_pool._local_cooldown
        assert_idle(provider.key_pool)


async def test_startup_probe_checks_cooldown_acl(monkeypatch):
    async with fakeredis.aioredis.FakeRedis() as redis:
        denied = AsyncMock(side_effect=redis_errors.NoPermissionError("private-sentinel"))
        monkeypatch.setattr(redis, "pttl", denied)
        with pytest.raises(RpmUnavailable, match="access denied"):
            await main.verify_rpm_redis(redis, "gemini")
        assert denied.await_args.args[0].startswith("gw:keycool:gemini:probe:")
        assert not await redis.keys("*")


@pytest.mark.parametrize("stream", [False, True])
async def test_stale_success_preserves_exhaustion(threshold_one, monkeypatch, stream):
    monkeypatch.setattr(settings, "retry_max_retries", 0)
    now = 100
    entered, finish = asyncio.Event(), asyncio.Event()
    health = HealthTracker(clock=lambda: now)
    pool = KeyPool("groq", load_provider_keys("groq", "dummy", None), clock=lambda: now)
    calls = []

    async def handle(req):
        calls.append(now)
        attempt = len(calls)
        if attempt == 1:
            entered.set()
            await finish.wait()
        if attempt in (2, 4):
            return httpx.Response(429, headers={"Retry-After": "30"})
        return success(stream)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GroqProvider(client=client, key_pool=pool)
        args = ({"groq": provider}, [Target("groq", "model")], health, InMemoryBreakerStore(), stream)
        old = asyncio.create_task(run_targets(*args))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            with pytest.raises(ProviderError) as rejected:
                await run_targets(*args)
            assert rejected.value.code == "provider_rate_limited"
            assert health.provider_status("groq")["status"] == "degraded"
            finish.set()
            assert await asyncio.wait_for(old, 2) == 0
            assert health.provider_status("groq")["status"] == "degraded"
            with pytest.raises(ProviderError) as blocked:
                await run_targets(*args)
            assert blocked.value.code == "provider_keys_unavailable"
            assert calls == [100, 100]
            now += 30
            assert health.provider_status("groq")["status"] == "healthy"
            assert await run_targets(*args) == 0
            with pytest.raises(ProviderError) as again:
                await run_targets(*args)
            assert again.value.code == "provider_rate_limited"
            assert health.provider_status("groq")["status"] == "degraded"
            assert calls == [100, 100, 130, 130]
            assert_idle(pool)
        finally:
            finish.set()
            old.cancel()
            await asyncio.gather(old, return_exceptions=True)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("delays", [(5, 60), (60, 5)])
async def test_earliest_pool_recovery(threshold_one, monkeypatch, stream, delays):
    monkeypatch.setattr(settings, "retry_max_retries", 0)
    now = 100
    health = HealthTracker(clock=lambda: now)
    pool = KeyPool("groq", load_provider_keys("groq", "one,two", None), clock=lambda: now)
    handle = Mock(side_effect=[httpx.Response(429, headers={"Retry-After": str(d)}) for d in delays])
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GroqProvider(client=client, key_pool=pool)
        args = ({"groq": provider}, [Target("groq", "model")], health, InMemoryBreakerStore(), stream)
        for index, delay in enumerate(delays):
            with pytest.raises(ProviderError) as caught:
                await run_targets(*args)
            assert caught.value.code == "provider_rate_limited"
            assert caught.value.retry_after == (delay if index else None)
            assert pool.cooldown_wait_s() == (5 if index else 0)
            assert health.provider_status("groq")["status"] == ("degraded" if index else "healthy")
        now += 4
        assert health.provider_status("groq")["status"] == "degraded"
        now += 1
        assert health.provider_status("groq")["status"] == "healthy"
        assert pool.cooldown_wait_s() == 0
        async with pool.lease() as lease:
            assert lease.key == pool.keys[delays.index(5)]
        assert handle.call_count == 2
        assert_idle(pool)


def test_mixed_pool_deadlines():
    now = 100
    pool = KeyPool("groq", load_provider_keys("groq", "one,two", None), clock=lambda: now)
    a, b = pool.keys
    pool._remember(a, -1, None)
    assert pool.cooldown_wait_s() == 0
    pool._remember(b, 60000, None)
    pool._remember(b, 5000, None)
    assert pool.cooldown_wait_s() == 60
    now += 60
    assert pool.cooldown_wait_s() == 0
    pool._remember(b, -1, None)
    assert pool.cooldown_wait_s() == float("inf")


@pytest.mark.parametrize("stream", [False, True])
async def test_new_attempt_clears_persistent_exhaustion(threshold_one, stream):
    pool = pool_for(GroqProvider)
    health = HealthTracker()
    for key in pool.keys:
        pool._remember(key, -1, None)
    handle = Mock(return_value=success(stream))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GroqProvider(client=client, key_pool=pool)
        args = ({"groq": provider}, [Target("groq", "model")], health, InMemoryBreakerStore(), stream)
        with pytest.raises(ProviderError) as blocked:
            await run_targets(*args)
        assert blocked.value.code == "provider_keys_unavailable"
        handle.assert_not_called()
        assert health.provider_status("groq")["status"] == "degraded"
        key = pool.keys[0]
        pool._remember(key, -2, pool._persistent[key.id])
        assert await run_targets(*args) == 0
        assert health.provider_status("groq")["status"] == "healthy"
        handle.assert_called_once()
        assert_idle(pool)


class PausedClose(httpx.AsyncByteStream):
    def __init__(self):
        self.closing = asyncio.Event()
        self.resume = asyncio.Event()

    async def __aiter__(self):
        raise AssertionError("429 body must not be consumed")
        yield b""  # Async iterator protocol.

    async def aclose(self):
        self.closing.set()
        await self.resume.wait()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("overlap", [False, True], ids=["elapsed-during-close", "out-of-order"])
async def test_delayed_throttle_cleanup(threshold_one, monkeypatch, stream, overlap):
    monkeypatch.setattr(settings, "retry_max_retries", 0)
    now = 100
    health = HealthTracker(clock=lambda: 1_700_000_000 + now)
    pool = KeyPool("groq", load_provider_keys("groq", "dummy", None), clock=lambda: now)
    body = PausedClose()
    entered = asyncio.Event()
    calls = []

    async def handle(req):
        calls.append(now)
        if overlap and len(calls) == 1:
            entered.set()
            await body.closing.wait()
            return httpx.Response(429, headers={"Retry-After": "60"})
        return httpx.Response(429, headers={"Retry-After": "5"}, stream=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GroqProvider(client=client, key_pool=pool)
        args = ({"groq": provider}, [Target("groq", "model")], health, InMemoryBreakerStore(), stream)

        async def rejected():
            with pytest.raises(ProviderError) as caught:
                await run_targets(*args)
            assert caught.value.code == "provider_rate_limited"
            return caught.value.retry_after

        tasks = []
        try:
            if overlap:
                tasks.append(asyncio.create_task(rejected()))
                await asyncio.wait_for(entered.wait(), 2)
            tasks.append(asyncio.create_task(rejected()))
            await asyncio.wait_for(body.closing.wait(), 2)
            if overlap:
                assert await asyncio.wait_for(tasks[0], 2) == 60
                assert health.provider_status("groq")["status"] == "degraded"
            else:
                now += 6
            body.resume.set()
            assert await asyncio.wait_for(tasks[-1], 2) == 5
            now = 106
            assert_idle(pool)
            assert pool.cooldown_wait_s() == (54 if overlap else 0)
            assert health.provider_status("groq")["status"] == ("degraded" if overlap else "healthy")
            if overlap:
                with pytest.raises(ProviderError) as blocked:
                    await run_targets(*args)
                assert blocked.value.retry_after == 54
                now = 160
                assert health.provider_status("groq")["status"] == "healthy"
            async with pool.lease():
                pass
            assert len(calls) == (2 if overlap else 1)
            assert_idle(pool)
        finally:
            body.resume.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("delay", [5, 60])
@pytest.mark.parametrize("wall_runs", [True, False])
async def test_persistent_peer_and_rpm_deadline(threshold_one, stream, delay, wall_runs):
    now = 100
    health = HealthTracker(clock=lambda: 1_700_000_000 + (now if wall_runs else 0))
    health.record_success("groq", 1)

    async def predict(*args):
        return Mock(allowed=now >= 100 + delay, retry_after_s=100 + delay - now)

    pool = KeyPool("groq", load_provider_keys("groq", "one,two", 1),
                   limiter=Mock(check_provider=predict), clock=lambda: now)
    pool._remember(pool.keys[0], -1, None)
    handle = Mock(return_value=success(stream))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GroqProvider(client=client, key_pool=pool)
        args = ({"groq": provider}, [Target("groq", "model")], health, InMemoryBreakerStore(), stream)
        with pytest.raises(ProviderError) as blocked:
            await run_targets(*args)
        assert blocked.value.code == "provider_keys_unavailable"
        assert blocked.value.retry_after == min(30, delay)
        now += 31 if delay == 60 else 4
        assert health.provider_status("groq")["status"] == "degraded"
        now = 100 + delay
        assert health.provider_status("groq")["status"] == "healthy"
        handle.assert_not_called()
        assert await run_targets(*args) == 0
        handle.assert_called_once()
        assert_idle(pool)


@pytest.mark.parametrize("stream", [False, True])
async def test_persistent_peer_finite_transition(threshold_one, stream):
    now = 10
    pool = KeyPool("groq", load_provider_keys("groq", "one,two", None), clock=lambda: now)
    health = HealthTracker(clock=lambda: 1000)
    health.record_success("groq", 1)
    for key in pool.keys:
        pool._remember(key, -1, None)
    handle = Mock(return_value=success(stream))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GroqProvider(client=client, key_pool=pool)
        args = ({"groq": provider}, [Target("groq", "model")], health, InMemoryBreakerStore(), stream)
        with pytest.raises(ProviderError) as blocked:
            await run_targets(*args)
        assert blocked.value.code == "provider_keys_unavailable"
        now += 90
        assert health.provider_status("groq")["status"] == "degraded"
        key = pool.keys[1]
        pool._remember(key, 5000, pool._persistent[key.id])
        now += 4
        assert health.provider_status("groq")["status"] == "degraded"
        now += 1
        assert health.provider_status("groq")["status"] == "healthy"
        handle.assert_not_called()
        assert await run_targets(*args) == 0
        assert_idle(pool)


async def test_rpm_denial_identity_and_early_recovery(threshold_one):
    entered, release = asyncio.Event(), asyncio.Event()
    health = HealthTracker()
    calls = 0

    async def predict(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            entered.set()
            await release.wait()
            return Mock(allowed=True)
        return Mock(allowed=calls == 4, retry_after_s=60)

    pool = KeyPool("groq", load_provider_keys("groq", "one", 1),
                   limiter=Mock(check_provider=predict), clock=lambda: 10)
    handle = Mock(side_effect=lambda req: success())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GroqProvider(client=client, key_pool=pool)
        args = ({"groq": provider}, [Target("groq", "model")], health, InMemoryBreakerStore(), False)
        with pytest.raises(ProviderError) as denied:
            await run_targets(*args)
        assert denied.value.retry_after == 60
        older = asyncio.create_task(run_targets(*args))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            with pytest.raises(ProviderError) as newer:
                await run_targets(*args)
            assert newer.value.retry_after == 60
            handle.assert_not_called()
            release.set()
            assert await asyncio.wait_for(older, 2) == 0
            assert health.provider_status("groq")["status"] == "degraded"
            assert await run_targets(*args) == 0
            assert health.provider_status("groq")["status"] == "healthy"
            assert handle.call_count == 2 and calls == 4
            assert_idle(pool)
        finally:
            release.set()
            older.cancel()
            await asyncio.gather(older, return_exceptions=True)


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("old_wait,elapsed,new_wait,remaining", [
    pytest.param(5, 5, 60, 60, id="stale-short"),
    pytest.param(60, 5, 55, 55, id="stale-long"),
    pytest.param(1, 2, 0, 0, id="recovered"),
    pytest.param(10, 4, None, 6, id="delivery-lag"),
])
async def test_rpm_observation_order(threshold_one, stream, old_wait, elapsed, new_wait, remaining):
    now = 100
    entered, release = asyncio.Event(), asyncio.Event()
    health = HealthTracker()
    health.record_success("groq", 1)

    async def predict(*args):
        if not entered.is_set():
            result = Mock(allowed=False, retry_after_s=old_wait)
            entered.set()
            await release.wait()
            return result
        return Mock(allowed=new_wait == 0, retry_after_s=new_wait)

    check = AsyncMock(side_effect=predict)
    pool = KeyPool("groq", load_provider_keys("groq", "one", 1),
                   limiter=Mock(check_provider=check), clock=lambda: now)
    handle = Mock(side_effect=lambda req: success(stream))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GroqProvider(client=client, key_pool=pool)
        args = ({"groq": provider}, [Target("groq", "model")], health, InMemoryBreakerStore(), stream)

        async def denied(wait):
            with pytest.raises(ProviderError) as caught:
                await run_targets(*args)
            assert caught.value.code == "provider_keys_unavailable"
            assert caught.value.retry_after == wait

        older = asyncio.create_task(denied(old_wait))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            now += elapsed
            if new_wait is not None:
                if new_wait:
                    await denied(new_wait)
                else:
                    assert await run_targets(*args) == 0
                assert pool.availability.wait_s() == remaining
            release.set()
            await asyncio.wait_for(older, 2)
            assert_idle(pool)
            assert check.await_count == (1 if new_wait is None else 2)
            assert handle.call_count == int(new_wait == 0)
            assert pool.availability.wait_s() == remaining
            if remaining:
                now += remaining - 1
                assert health.provider_status("groq")["status"] == "degraded"
                now += 1
            assert health.provider_status("groq")["status"] == "healthy"
            assert pool.availability.wait_s() == 0
        finally:
            release.set()
            older.cancel()
            await asyncio.gather(older, return_exceptions=True)
