import asyncio
import logging
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx

import fakeredis
import fakeredis.aioredis
import pytest

from app.provider_keys import (KeyPool, NoKeyAvailable, ProviderKey, RpmUnavailable, load_provider_keys)
from app.ratelimit import TokenBucketLimiter
from app.resilience import call_with_retries
from app.config import Settings
from app.providers.base import ProviderError
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.redis_client import keycooldown_key, provider_ratelimit_key, ratelimit_key
from app.schemas import ChatCompletionRequest


def keys(n=3, rpm=None):
    return [ProviderKey(f"groq-{i}", f"secret-value-{i}", rpm) for i in range(1, n + 1)]


@pytest.fixture
def server():
    return fakeredis.FakeServer()


def new_client(server):
    return fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)


async def use_once(pool):
    async with pool.lease() as lease:
        return lease.key.id


# ---------- strategies ----------

async def test_round_robin_cycles_through_the_keys():
    pool = KeyPool("groq", keys(3), strategy="round_robin")
    assert [await use_once(pool) for _ in range(6)] == ["groq-1", "groq-2", "groq-3"] * 2


async def test_least_loaded_avoids_a_busy_key():
    pool = KeyPool("groq", keys(3))
    busy = await pool.acquire()                                   # holds one key (a long streaming request)
    picked = {await use_once(pool) for _ in range(6)}
    assert busy.key.id not in picked
    busy.release()
    assert busy.key.id in {await use_once(pool) for _ in range(6)}


async def test_concurrent_requests_are_spread_evenly():
    pool = KeyPool("groq", keys(3))
    leases = await asyncio.gather(*[pool.acquire() for _ in range(30)])
    counts = {}
    for lease in leases:
        counts[lease.key.id] = counts.get(lease.key.id, 0) + 1
    assert counts == {"groq-1": 10, "groq-2": 10, "groq-3": 10}
    assert all(s["in_flight"] == 10 for s in pool.stats().values())


async def test_a_single_key_pool_works():
    pool = KeyPool("groq", keys(1))
    assert [await use_once(pool) for _ in range(3)] == ["groq-1"] * 3


async def test_leases_release_even_when_the_request_fails():
    pool = KeyPool("groq", keys(2))
    with pytest.raises(RuntimeError):
        async with pool.lease():
            raise RuntimeError("provider exploded")
    assert all(s["in_flight"] == 0 for s in pool.stats().values())


async def test_releasing_twice_is_harmless():
    pool = KeyPool("groq", keys(1))
    lease = await pool.acquire()
    lease.release()
    lease.release()
    assert pool.stats()["groq-1"]["in_flight"] == 0


# ---------- cooldowns after a 429 ----------

async def test_a_rate_limited_key_rests_and_then_comes_back(server):
    pool = KeyPool("groq", keys(2), strategy="round_robin", redis=new_client(server))
    async with pool.lease() as lease:
        bad = lease.key.id
        await lease.mark_rate_limited(0.3)
    picked = {await use_once(pool) for _ in range(6)}
    assert bad not in picked
    await asyncio.sleep(0.4)
    assert bad in {await use_once(pool) for _ in range(6)}


async def test_the_cooldown_is_shared_between_gateway_instances(server):
    a = KeyPool("groq", keys(2), redis=new_client(server))
    b = KeyPool("groq", keys(2), redis=new_client(server))        # another process, same Redis
    async with a.lease() as lease:
        bad = lease.key.id
        await lease.mark_rate_limited(5)
    assert bad not in {await use_once(b) for _ in range(6)}


async def test_all_keys_resting_raises_with_a_retry_hint(server):
    pool = KeyPool("groq", keys(2), redis=new_client(server))
    for _ in range(2):
        async with pool.lease() as lease:
            await lease.mark_rate_limited(10)
    with pytest.raises(NoKeyAvailable) as exc:
        await pool.acquire()
    assert 8 <= exc.value.retry_after_s <= 10
    assert exc.value.provider == "groq"


async def test_retry_after_header_values_are_parsed_or_defaulted(server):
    pool = KeyPool("groq", keys(1), redis=new_client(server))
    async with pool.lease() as lease:
        await lease.mark_rate_limited("7")                          # headers arrive as strings
    with pytest.raises(NoKeyAvailable) as exc:
        await pool.acquire()
    assert 5 <= exc.value.retry_after_s <= 7

    pool2 = KeyPool("groq", keys(1))
    async with pool2.lease() as lease:
        await lease.mark_rate_limited("not a number")               # garbage falls back to the default
    with pytest.raises(NoKeyAvailable) as exc2:
        await pool2.acquire()
    assert 25 <= exc2.value.retry_after_s <= 30


async def test_an_invalid_key_is_set_aside_for_a_long_time(server, caplog):
    pool = KeyPool("groq", keys(2), redis=new_client(server))
    with caplog.at_level(logging.ERROR, logger="gateway.provider_keys"):
        async with pool.lease() as lease:
            bad = lease.key.id
            await lease.mark_invalid()
    assert any("rejected as invalid" in r.message for r in caplog.records)
    assert bad not in {await use_once(pool) for _ in range(6)}
    assert pool.stats()[bad]["invalid"] == 1


async def test_rate_limited_keys_are_counted():
    pool = KeyPool("groq", keys(2))
    async with pool.lease() as lease:
        await lease.mark_rate_limited(1)
    stats = pool.stats()
    assert sum(s["rate_limited"] for s in stats.values()) == 1
    assert sum(s["requests"] for s in stats.values()) == 1


# ---------- predicted per-key limit ----------

async def test_a_key_that_used_up_its_own_limit_is_skipped(server):
    limiter = TokenBucketLimiter(new_client(server))
    pool = KeyPool("groq", keys(2, rpm=3), strategy="round_robin", limiter=limiter, redis=new_client(server))
    picked = [await use_once(pool) for _ in range(6)]               # 3 per key fills both 3-per-minute buckets
    assert picked.count("groq-1") == 3 and picked.count("groq-2") == 3
    with pytest.raises(NoKeyAvailable) as exc:
        await pool.acquire()
    assert exc.value.retry_after_s >= 1


async def test_a_denied_prediction_does_not_leak_an_in_flight_slot(server):
    limiter = TokenBucketLimiter(new_client(server))
    pool = KeyPool("groq", keys(1, rpm=1), limiter=limiter)
    await use_once(pool)
    with pytest.raises(NoKeyAvailable):
        await pool.acquire()
    assert pool.stats()["groq-1"]["in_flight"] == 0


async def test_keys_without_a_known_limit_are_not_predicted():
    class ExplodingLimiter:
        async def check_provider(self, *a, **k):
            raise AssertionError("must not be called when rpm is unknown")

    pool = KeyPool("groq", keys(2, rpm=None), limiter=ExplodingLimiter())
    assert await use_once(pool) in {"groq-1", "groq-2"}


# ---------- Redis trouble ----------

class BrokenRedis:
    def pipeline(self):
        raise ConnectionError("redis down")

    async def eval(self, *a, **k):
        raise ConnectionError("redis down")


class BrokenLimiter:
    async def check_provider(self, *a, **k):
        raise ConnectionError("redis down")


async def test_redis_outage_falls_back_to_local_cooldowns_and_keeps_serving():
    pool = KeyPool("groq", keys(2), redis=BrokenRedis())
    async with pool.lease() as lease:
        bad = lease.key.id
        await lease.mark_rate_limited(5)                            # must not raise
    assert bad not in {await use_once(pool) for _ in range(6)}      # still honored, from local memory


async def test_limiter_outage_blocks_configured_rpm():
    pool = KeyPool("groq", keys(2, rpm=1), limiter=BrokenLimiter())
    with pytest.raises(RpmUnavailable):
        await use_once(pool)
    assert all(not row["in_flight"] for row in pool.stats().values())


# ---------- secrets and configuration ----------

def test_secrets_never_appear_in_repr_or_str():
    key = ProviderKey("groq-1", "super-secret-value")
    assert "super-secret-value" not in repr(key) and "super-secret-value" not in str(key)
    assert key.secret == "super-secret-value"


async def test_secrets_are_not_logged_when_a_key_rests(caplog):
    pool = KeyPool("groq", [ProviderKey("groq-1", "super-secret-value")])
    with caplog.at_level(logging.WARNING, logger="gateway.provider_keys"):
        async with pool.lease() as lease:
            await lease.mark_rate_limited(1)
    assert caplog.records
    assert all("super-secret-value" not in str(r.__dict__) for r in caplog.records)      # message and extras
    assert any(getattr(r, "provider_key_id", None) == "groq-1" for r in caplog.records)  # the id is what is logged


def test_load_provider_keys_parses_and_deduplicates():
    parsed = load_provider_keys("groq", " k1, k2 ,,k3 k1", rpm=30)
    assert [k.id for k in parsed] == ["groq-1", "groq-2", "groq-3"]
    assert [k.secret for k in parsed] == ["k1", "k2", "k3"]
    assert all(k.rpm == 30 for k in parsed)


@pytest.mark.parametrize("value", [None, "", "  , ,"])
def test_load_provider_keys_requires_at_least_one(value):
    with pytest.raises(ValueError):
        load_provider_keys("groq", value)


def test_pool_validates_its_configuration():
    with pytest.raises(ValueError):
        KeyPool("groq", [])
    with pytest.raises(ValueError):
        KeyPool("groq", [ProviderKey("a", "x"), ProviderKey("a", "y")])
    with pytest.raises(ValueError):
        KeyPool("groq", keys(1), strategy="random")


async def test_distinct_uuid_and_provider_buckets(server):
    async with new_client(server) as redis:
        limiter = TokenBucketLimiter(redis)
        identity = str(uuid4())
        assert (await limiter.check(identity, 1)).allowed
        assert (await limiter.check_provider("groq", identity, 1)).allowed
        assert not (await limiter.check_provider("groq", identity, 1)).allowed
        assert (await limiter.check_provider("gemini", identity, 1)).allowed
        assert await redis.exists(ratelimit_key(identity), provider_ratelimit_key("groq", identity)) == 2
        with pytest.raises(ValueError):
            await limiter.check("groq-1", 1)


async def test_redis_credential_identity_survives_reordering(server):
    async with new_client(server) as redis:
        a = KeyPool("groq", load_provider_keys("groq", "first second"), redis=redis)
        b = KeyPool("groq", load_provider_keys("groq", "second first"), redis=redis)
        async with a.lease() as lease:
            await lease.mark_invalid()
            await lease.mark_rate_limited(.1)
        assert [await use_once(b) for _ in range(3)] == ["groq-1"] * 3
        assert all("first" not in k for k in await redis.keys("*"))


async def test_cancel_during_prediction_releases_reservation():
    entered = asyncio.Event()

    class Waiting:
        async def check_provider(self, *args):
            entered.set()
            await asyncio.Event().wait()

    pool = KeyPool("groq", keys(1, rpm=1), limiter=Waiting())
    task = asyncio.create_task(pool.acquire())
    await asyncio.wait_for(entered.wait(), 2)
    assert pool.stats()["groq-1"]["in_flight"] == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert pool.stats()["groq-1"]["in_flight"] == pool.stats()["groq-1"]["requests"] == 0


def request():
    return ChatCompletionRequest(model="model", messages=[{"role": "user", "content": "hello"}])


@pytest.mark.parametrize("cls", [GeminiProvider, GroqProvider])
@pytest.mark.parametrize("plural", [True, False])
async def test_environment_and_rotation(cls, plural, monkeypatch):
    name = cls.name.upper()
    monkeypatch.setenv(name + "_API_KEY", "legacy-secret")
    monkeypatch.delenv(name + "_API_KEYS", raising=False)
    if plural:
        monkeypatch.setenv(name + "_API_KEYS", "alpha-secret, beta-secret alpha-secret")
    config = Settings(_env_file=None)
    assert "legacy-secret" not in repr(config) and "alpha-secret" not in repr(config)
    monkeypatch.setattr("app.providers.pooled.settings", config)
    seen = []

    def handle(req):
        seen.append(req.headers.get("x-goog-api-key") or req.headers["authorization"].removeprefix("Bearer "))
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = cls(client=client)
        assert await provider.health() and await provider.health()
    assert seen == (["alpha-secret", "beta-secret"] if plural else ["legacy-secret"] * 2)


@pytest.mark.parametrize("cls", [GroqProvider, GeminiProvider])
@pytest.mark.parametrize("status", [401, 403, 429])
@pytest.mark.parametrize("stream", [True, False])
async def test_http_failure_and_exhaustion(cls, status, stream, caplog):
    calls = []
    secret = "private-value"

    def handle(req):
        calls.append(req)
        assert secret in (req.headers.get("authorization") or req.headers["x-goog-api-key"])
        return httpx.Response(status, headers={"retry-after": "4"}, json={"error": {"message": secret}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = cls(api_key=secret, client=client)
        for expected in (status, status if status == 403 else None):
            with pytest.raises(ProviderError) as caught:
                if stream:
                    await anext(provider.stream(request()))
                else:
                    await provider.chat(request())
            err = caught.value
            assert err.provider == cls.name and err.upstream_status == expected
            assert secret not in str(err) + repr(err.to_dict()) + caplog.text
            assert err.fallback_eligible
        if status == 403:
            assert len(calls) == 2 and err.code == "provider_auth_error"
        else:
            assert len(calls) == 1 and not err.retryable and not err.counts_against_provider
            assert err.code == "provider_keys_unavailable" and 0 < err.retry_after <= 3600
        assert provider.key_pool.stats()[cls.name + "-1"]["in_flight"] == 0


@pytest.mark.parametrize("cls", [GroqProvider, GeminiProvider])
@pytest.mark.parametrize("outcome", ["finish", "close", "cancel", "empty", "error"])
async def test_stream_holds_lease(cls, outcome):
    waiting = asyncio.Event()
    event = ({"candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}]}
             if cls is GeminiProvider else
             {"id": "c", "model": "model", "created": 1,
              "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}]})

    async def chunks():
        if outcome == "empty":
            return
        yield ("data: " + json.dumps(event) + "\n\n").encode()
        if outcome == "cancel":
            waiting.set()
            await asyncio.Event().wait()
        if outcome == "error":
            raise httpx.ReadError("failed")
        if cls is GroqProvider:
            yield b"data: [DONE]\n\n"

    async def handle(req):
        return httpx.Response(200, content=chunks())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = cls(api_key="test-only", client=client)
        stream = provider.stream(request())

        async def drain():
            async for _ in stream:
                pass

        def busy():
            return provider.key_pool.stats()[cls.name + "-1"]["in_flight"]

        assert busy() == 0
        if outcome != "empty":
            await anext(stream)
            assert busy() == 1
        if outcome == "close":
            await stream.aclose()
        elif outcome == "cancel":
            task = asyncio.create_task(drain())
            await asyncio.wait_for(waiting.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif outcome in ("error", "empty"):
            with pytest.raises(ProviderError):
                await drain()
        else:
            await drain()
        assert busy() == 0


async def test_existing_retry_loop_rotates_without_an_extra_attempt():
    seen = []

    def handle(req):
        seen.append(req.headers["authorization"])
        if len(seen) == 1:
            return httpx.Response(429, headers={"Retry-After": "300"})
        return httpx.Response(200, json={
            "id": "c", "created": 1, "model": "model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}],
        })

    pool = KeyPool("groq", keys(2))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GroqProvider(key_pool=pool, client=client)
        response = await call_with_retries(lambda: provider.chat(request()), provider="groq",
                                           max_retries=1, base_delay=0)
        assert response.choices[0].message.content == "ok"
    assert seen == ["Bearer secret-value-1", "Bearer secret-value-2"]
    assert all(s["requests"] == 1 and not s["in_flight"] for s in pool.stats().values())


async def test_cooldown_during_prediction_is_rechecked():
    started, resume = asyncio.Event(), asyncio.Event()

    class Paused:
        async def check_provider(self, *args):
            started.set()
            await resume.wait()
            return Mock(allowed=True)

    pool = KeyPool("groq", keys(1, rpm=5), limiter=Mock(check_provider=AsyncMock(return_value=Mock(allowed=True))))
    async with pool.lease() as first:
        pool.bind_redis(None, Paused())
        second = asyncio.create_task(pool.acquire())
        await asyncio.wait_for(started.wait(), 2)
        await first.mark_invalid()
        resume.set()
        with pytest.raises(NoKeyAvailable):
            await asyncio.wait_for(second, 2)
    assert pool.stats()["groq-1"]["in_flight"] == 0


@pytest.mark.parametrize("value,expected", [("inf", 30), ("nan", 30), (-1, 30), (0, .05), (99999, 3600)])
async def test_bounded_cooldown(value, expected):
    pool = KeyPool("groq", keys(1), clock=lambda: 0)
    async with pool.lease() as lease:
        await lease.mark_rate_limited(value)
    with pytest.raises(NoKeyAvailable) as exc:
        await pool.acquire()
    assert exc.value.retry_after_s == expected


async def test_pool_uses_shared_redis_without_owning_it(server, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "groq_key_rpm", 1)
    async with new_client(server) as redis:
        provider = GroqProvider(api_key="one")
        provider.bind_redis(redis)
        try:
            await use_once(provider.key_pool)
            with pytest.raises(NoKeyAvailable):
                await use_once(provider.key_pool)
        finally:
            await provider.aclose()
        assert await redis.ping()


async def test_peer_cooldown_survives_redis_outage(server):
    async with new_client(server) as redis:
        a = KeyPool("groq", keys(1), redis=redis)
        b = KeyPool("groq", keys(1), redis=redis)
        async with a.lease() as lease:
            await lease.mark_invalid()
        with pytest.raises(NoKeyAvailable):
            await b.acquire()
        b.bind_redis(BrokenRedis(), None)
        with pytest.raises(NoKeyAvailable):
            await b.acquire()


async def test_lifespan_borrows_one_redis_client(monkeypatch, server, fake_pool):
    from fastapi import FastAPI
    from app import main

    @asynccontextmanager
    async def fake_db(app):
        app.state.db_pool = fake_pool
        yield

    redis = new_client(server)
    close = AsyncMock(wraps=redis.aclose)
    monkeypatch.setattr(redis, "aclose", close)
    factory = Mock()
    factory.from_url.return_value = redis
    monkeypatch.setattr(main, "Redis", factory)
    monkeypatch.setattr(main, "db_lifespan", fake_db)
    monkeypatch.setattr(main.settings, "redis_url", "redis://fake")
    monkeypatch.setattr(main.settings, "loadtest_fake_only", False)
    for name in ("groq", "gemini"):
        monkeypatch.setattr(main.settings, name + "_api_keys", "aa,bb")
        monkeypatch.setattr(main.settings, name + "_key_rpm", 1)
    app = FastAPI()
    async with main.lifespan(app):
        factory.from_url.assert_called_once()
        for name in ("groq", "gemini"):
            pool = app.state.providers[name].key_pool
            assert await use_once(pool) == name + "-1"
            assert await use_once(pool) == name + "-2"
            with pytest.raises(NoKeyAvailable):
                await pool.acquire()
        assert len(await redis.keys("gw:provider_rl:*")) == 4
        close.assert_not_awaited()
    close.assert_awaited_once()
    assert all(p.client.is_closed for p in app.state.providers.values())


def test_fake_only_rejects_plural_keys():
    from app.loadtest_safety import validate_fake_settings

    config = Settings(_env_file=None, loadtest_fake_only=True, groq_api_keys="private-value")
    with pytest.raises(ValueError, match="plural") as exc:
        validate_fake_settings(config)
    assert "private-value" not in str(exc.value)


@pytest.mark.parametrize("invalid", [True, False])
@pytest.mark.parametrize("count", [1, 2])
async def test_peer_cooldown_during_prediction(server, invalid, count):
    entered, resume = asyncio.Event(), asyncio.Event()

    async def predict(*args):
        entered.set()
        await resume.wait()
        return Mock(allowed=True)

    async with new_client(server) as a, new_client(server) as b:
        pool = KeyPool("groq", keys(count, rpm=5), redis=a, limiter=Mock(check_provider=predict))
        peer = KeyPool("groq", keys(count), redis=b)
        task = asyncio.create_task(use_once(pool))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            async with peer.lease() as lease:
                if invalid:
                    await lease.mark_invalid()
                else:
                    await lease.mark_rate_limited(30)
            resume.set()
            if count == 1:
                with pytest.raises(NoKeyAvailable) as caught:
                    await asyncio.wait_for(task, 2)
                assert 0 < caught.value.retry_after_s <= (3600 if invalid else 30)
            else:
                assert await asyncio.wait_for(task, 2) == "groq-2"
            stats = pool.stats()["groq-1"]
            assert stats["in_flight"] == stats["requests"] == 0
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_recheck_outage_fails_closed(server, monkeypatch, caplog):
    async with new_client(server) as redis:
        check = AsyncMock(side_effect=ConnectionError("synthetic-private"))
        monkeypatch.setattr(redis, "pttl", check)
        pool = KeyPool("groq", keys(1, rpm=5), redis=redis, limiter=Mock(check_provider=AsyncMock(return_value=Mock(allowed=True))))
        with pytest.raises(RpmUnavailable):
            await use_once(pool)
        check.assert_awaited_once()
        assert "synthetic-private" not in caplog.text


@pytest.mark.parametrize("strategy", ["least_loaded", "round_robin"])
@pytest.mark.parametrize("cooling", [0, 1, 2])
async def test_rotation_skips_cooling_and_recovers(strategy, cooling):
    now = 100
    credentials = keys(max(3, cooling + 2))
    pool = KeyPool("groq", credentials, strategy, clock=lambda: now)
    for _ in range(cooling):
        async with pool.lease() as lease:
            await lease.mark_rate_limited(10)
    eligible = [k.id for k in credentials[cooling:]]
    assert [await use_once(pool) for _ in range(3 * len(eligible))] == eligible * 3
    now += 10
    assert [await use_once(pool) for _ in credentials] == [k.id for k in credentials]


@pytest.mark.parametrize("strategy", ["least_loaded", "round_robin"])
async def test_denial_does_not_skew_rotation(strategy):
    creds = keys(3, rpm=5)

    async def predict(provider, fingerprint, rpm):
        return Mock(allowed=fingerprint != creds[0].storage_id, retry_after_s=3)

    pool = KeyPool("groq", creds, strategy, limiter=Mock(check_provider=predict))
    assert [await use_once(pool) for _ in range(8)] == ["groq-2", "groq-3"] * 4
    assert all(not s["in_flight"] for s in pool.stats().values())


@pytest.mark.parametrize("strategy", ["least_loaded", "round_robin"])
async def test_overlapping_predictions_and_cancellation(strategy):
    barrier, entered = asyncio.Event(), asyncio.Event()
    seen = []

    async def predict(provider, fingerprint, rpm):
        entered.set()
        seen.append(fingerprint)
        if len(seen) == 6:
            barrier.set()
        await barrier.wait()
        return Mock(allowed=True)

    creds = keys(3, rpm=5)
    pool = KeyPool("groq", creds, strategy, limiter=Mock(check_provider=predict))
    first = asyncio.create_task(use_once(pool))
    await asyncio.wait_for(entered.wait(), 2)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    seen.clear()
    results = await asyncio.wait_for(asyncio.gather(*(use_once(pool) for _ in range(6))), 2)
    assert seen == [k.storage_id for k in creds] * 2
    assert sorted(results) == sorted([k.id for k in creds] * 2)
    assert all(s["in_flight"] == 0 for s in pool.stats().values())


class FaultBody(httpx.AsyncByteStream):
    def __init__(self, failure):
        self.failure = failure
        self.read = self.closed = False

    async def __aiter__(self):
        self.read = True
        yield b'{"partial":'
        raise self.failure("body interrupted")

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("cls", [GeminiProvider, GroqProvider])
@pytest.mark.parametrize("health", [False, True])
@pytest.mark.parametrize("status", [401, 403, 429, 200])
@pytest.mark.parametrize("failure", [httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError])
async def test_status_before_failed_body(cls, health, status, failure):
    body = FaultBody(failure)
    transport = httpx.MockTransport(lambda req: httpx.Response(status, stream=body))
    async with httpx.AsyncClient(transport=transport) as client:
        provider = cls(api_key="synthetic", client=client)
        if health:
            assert not await provider.health()
        else:
            with pytest.raises(ProviderError) as error:
                await provider.chat(request())
            expected = {401: "provider_auth_error", 403: "provider_auth_error",
                        429: "provider_rate_limited",
                        200: "provider_timeout" if failure is httpx.ReadTimeout else "provider_unreachable"}
            assert error.value.code == expected[status]
        assert body.closed and body.read == (status == 200 or (cls is GeminiProvider and status == 403))
        stats = provider.key_pool.stats()[cls.name + "-1"]
        assert stats["in_flight"] == 0
        assert stats["invalid"] == int(status == 401)
        assert stats["rate_limited"] == int(status == 429)
        if status in (401, 429):
            with pytest.raises(NoKeyAvailable):
                await provider.key_pool.acquire()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("error,code,invalid", [
    ({"message": "API key not valid. Please pass a valid API key."}, "provider_auth_error", True),
    ({"message": "API key is valid but input is too long"}, "provider_auth_error", False),
    ({"message": "Invalid temperature"}, "provider_bad_request", False),
    ({"message": "Check API key configuration"}, "provider_auth_error", False),
    ({"details": [{"reason": "API_KEY_INVALID"}]}, "provider_auth_error", False),
    ({"details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo",
                   "reason": "API_KEY_INVALID"}]}, "provider_auth_error", True),
    ({"message": "API key is valid but input is too long",
      "details": [{"@type": "type.googleapis.com/google.rpc.BadRequest",
                   "reason": "API_KEY_INVALID"}]}, "provider_auth_error", False),
    ({"details": [{"@type": "unknown", "reason": "API_KEY_INVALID"}]}, "provider_auth_error", False),
    ({"details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"},
                  {"@type": "type.googleapis.com/google.rpc.BadRequest",
                   "reason": "API_KEY_INVALID"}]}, "provider_auth_error", False),
    ({"details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"},
                  None]}, "provider_auth_error", False),
    ({"details": {"reason": "API_KEY_INVALID"}}, "provider_bad_request", False),
    ({"details": [None, 1, {"@type": [], "reason": {}}]}, "provider_bad_request", False),
])
async def test_gemini_quarantine_requires_evidence(stream, error, code, invalid):
    transport = httpx.MockTransport(lambda req: httpx.Response(400, json={"error": error}))
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(api_key="synthetic", client=client)
        with pytest.raises(ProviderError) as caught:
            if stream:
                await anext(provider.stream(request()))
            else:
                await provider.chat(request())
        assert caught.value.code == code
        stats = provider.key_pool.stats()["gemini-1"]
        assert stats["invalid"] == int(invalid) and stats["in_flight"] == 0
        if invalid:
            with pytest.raises(NoKeyAvailable):
                await provider.key_pool.acquire()
        else:
            assert await use_once(provider.key_pool) == "gemini-1"


@pytest.mark.parametrize("kind", ["unknown", "malformed", "known"])
async def test_gemini_block_redaction(kind, caplog):
    from app.streaming import sse_stream

    sentinel = "SYNTHETIC_SECRET_SENTINEL_12345"
    reason = {"unknown": sentinel, "malformed": [sentinel], "known": "SAFETY"}[kind]
    blocked = {"promptFeedback": {"blockReason": reason, "blockReasonMessage": sentinel}}
    first = {"candidates": [{"content": {"parts": [{"text": "hi"}]}, "safetyRatings": [sentinel]}]}

    def handle(req):
        if "streamGenerateContent" in req.url.path:
            return httpx.Response(200, text="".join("data: " + json.dumps(e) + "\n\n" for e in (first, blocked)))
        return httpx.Response(200, json=blocked)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = GeminiProvider(api_key="synthetic", client=client)
        with pytest.raises(ProviderError) as caught:
            await provider.chat(request())
        err = caught.value
        if kind != "malformed":
            assert err.code == "content_blocked" and err.status_code == 400
        stream = provider.stream(request())
        wire = "".join([part async for part in sse_stream(await anext(stream), stream)])
        assert "error" in wire and "[DONE]" not in wire
        if kind != "malformed":
            assert "content_blocked" in wire
        assert sentinel not in str(err) + repr(err.to_dict()) + wire + caplog.text
        assert provider.key_pool.stats()["gemini-1"]["in_flight"] == 0



@pytest.mark.parametrize("cls", [GroqProvider, GeminiProvider])
async def test_success_body_read_and_released(cls):
    payload = ({"candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}]}
               if cls is GeminiProvider else
               {"id": "c", "created": 1, "model": "model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                             "finish_reason": "stop"}]})

    async def chunks():
        yield json.dumps(payload).encode()

    response = httpx.Response(200, content=chunks())
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: response)) as client:
        provider = cls(api_key="synthetic", client=client)
        result = await provider.chat(request())
        assert result.choices[0].message.content == "hi"
        assert response.is_closed and response.is_stream_consumed
        assert provider.key_pool.stats()[cls.name + "-1"]["in_flight"] == 0


async def test_persistent_cooldown_during_prediction(server):
    from app.redis_client import keycooldown_key

    async with new_client(server) as redis:
        async def predict(provider, fingerprint, rpm):
            await redis.set(keycooldown_key(provider, fingerprint), "1")
            return Mock(allowed=True)

        check = AsyncMock(side_effect=predict)
        pool = KeyPool("groq", keys(1, rpm=5), redis=redis, limiter=Mock(check_provider=check))
        for _ in range(2):
            with pytest.raises(NoKeyAvailable):
                await pool.acquire()
        check.assert_awaited_once_with("groq", pool.keys[0].storage_id, 5)
        assert not any(pool._pending.values())
        assert pool.stats()["groq-1"]["in_flight"] == 0



@pytest.mark.parametrize("existing,seconds,expected", [
    (-1, 5, -1), (-1, None, -1), (30000, 5, 30000), (5000, 30, 30000), (-2, 5, 5000),
])
async def test_atomic_cooldown_extension(server, monkeypatch, existing, seconds, expected):
    from app.redis_client import keycooldown_key

    monkeypatch.setattr("time.time", lambda: 1700000000.0)
    async with new_client(server) as redis:
        pool = KeyPool("groq", keys(1), redis=redis)
        async with pool.lease() as lease:
            name = keycooldown_key("groq", lease.key.storage_id)
            if existing != -2:
                await redis.set(name, "peer", px=existing if existing >= 0 else None)
            assert await redis.pttl(name) == existing
            if seconds is None:
                await lease.mark_invalid()
            else:
                await lease.mark_rate_limited(seconds)
            assert await redis.pttl(name) == expected
            if existing == expected:
                assert await redis.get(name) == "peer"


@pytest.mark.parametrize("strategy", ["round_robin", "least_loaded"])
@pytest.mark.parametrize("order", ["forward", "reverse", "key_one_first"])
async def test_repeated_overlapping_admissions(strategy, order):
    creds = keys(3, rpm=5)
    ids = {key.storage_id: key.id for key in creds}
    arrivals = asyncio.Queue()

    async def predict(provider, fingerprint, rpm):
        gate = asyncio.Event()
        arrivals.put_nowait((ids[fingerprint], gate, asyncio.current_task()))
        await gate.wait()
        return Mock(allowed=True)

    pool = KeyPool("groq", creds, strategy, limiter=Mock(check_provider=predict))
    for _ in range(12):
        tasks = [asyncio.create_task(use_once(pool)) for _ in range(2)]
        try:
            batch = [await asyncio.wait_for(arrivals.get(), 2) for _ in tasks]
            assert batch[0][0] != batch[1][0]
            if order == "reverse":
                batch.reverse()
            elif order == "key_one_first":
                batch.sort(key=lambda item: item[0])
            for key_id, gate, task in batch:
                gate.set()
                assert await asyncio.wait_for(task, 2) == key_id
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    assert [s["requests"] for s in pool.stats().values()] == [8, 8, 8]
    assert all(s["in_flight"] == 0 for s in pool.stats().values())


@pytest.mark.parametrize("strategy", ["round_robin", "least_loaded"])
@pytest.mark.parametrize("outcome", ["cancel", "deny"])
async def test_failed_older_reservation_restores_turn(strategy, outcome):
    entered, resume = asyncio.Event(), asyncio.Event()

    async def predict(*args):
        if not entered.is_set():
            entered.set()
            await resume.wait()
            return Mock(allowed=False, retry_after_s=1)
        return Mock(allowed=True)

    pool = KeyPool("groq", keys(3, rpm=5), strategy, limiter=Mock(check_provider=predict))
    first = asyncio.create_task(use_once(pool))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert await asyncio.wait_for(use_once(pool), 2) == "groq-2"
        if outcome == "cancel":
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        else:
            resume.set()
            assert await asyncio.wait_for(first, 2) == "groq-3"
        assert await use_once(pool) == "groq-1"
        assert [s["requests"] for s in pool.stats().values()] == [1, 1, int(outcome == "deny")]
        assert all(s["in_flight"] == 0 for s in pool.stats().values())
    finally:
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)


@pytest.mark.parametrize("strategy", ["round_robin", "least_loaded"])
@pytest.mark.parametrize("replacement", ["removed", "finite"])
async def test_persistent_peer_outage_and_recovery(server, strategy, replacement, monkeypatch):
    now = 100
    monkeypatch.setattr("time.time", lambda: 1700000000.0)
    async with new_client(server) as redis, new_client(server) as peer:
        pool = KeyPool("groq", keys(1), strategy, redis=redis, clock=lambda: now)
        name = keycooldown_key("groq", pool.keys[0].storage_id)
        await peer.set(name, "peer")
        with pytest.raises(NoKeyAvailable):
            await pool.acquire()
        server.connected = False
        try:
            with pytest.raises(NoKeyAvailable):
                await pool.acquire()
        finally:
            server.connected = True
        if replacement == "removed":
            await peer.delete(name)
        else:
            await peer.pexpire(name, 5000)
            with pytest.raises(NoKeyAvailable) as caught:
                await pool.acquire()
            assert caught.value.retry_after_s == 5
            pool.bind_redis(BrokenRedis(), None)
            now += 4
            with pytest.raises(NoKeyAvailable):
                await pool.acquire()
            now += 1
        assert await use_once(pool) == "groq-1"
        assert pool.stats()["groq-1"]["in_flight"] == 0


@pytest.mark.parametrize("strategy", ["round_robin", "least_loaded"])
async def test_persistent_recheck_survives_outage_with_healthy_peer(server, strategy):
    async with new_client(server) as redis, new_client(server) as peer:
        creds = [keys(1, rpm=5)[0], keys(2)[1]]

        async def predict(provider, fingerprint, rpm):
            if fingerprint == creds[0].storage_id:
                await peer.set(keycooldown_key(provider, fingerprint), "peer")
            return Mock(allowed=True)

        pool = KeyPool("groq", creds, strategy, redis=redis, limiter=Mock(check_provider=predict))
        assert await use_once(pool) == "groq-2"
        pool.bind_redis(BrokenRedis(), None)
        assert [await use_once(pool) for _ in range(4)] == ["groq-2"] * 4
        assert pool.stats()["groq-1"]["requests"] == 0
        assert all(s["in_flight"] == 0 for s in pool.stats().values())


@pytest.mark.parametrize("path", ["pipeline", "recheck"])
@pytest.mark.parametrize("outcome", ["stale", "failure", "cancel"])
async def test_persistent_quarantine_wins_over_overlapping_reads(server, monkeypatch, path, outcome):
    entered, resume = asyncio.Event(), asyncio.Event()
    async with new_client(server) as redis, new_client(server) as peer:
        pool = KeyPool("groq", keys(1, rpm=5), redis=redis,
                       limiter=Mock(check_provider=AsyncMock(return_value=Mock(allowed=True))))
        name = keycooldown_key("groq", pool.keys[0].storage_id)
        if path == "pipeline":
            # A previously observed quarantine must not be cleared by a stale
            # removal response when another read has since observed a new one.
            await peer.set(name, "old")
            with pytest.raises(NoKeyAvailable):
                await pool.acquire()
            await peer.delete(name)
            pipe = redis.pipeline()
            read = pipe.execute
        else:
            read = redis.pttl

        async def delayed(*args):
            result = await read(*args)
            entered.set()
            await resume.wait()
            if outcome == "failure":
                raise ConnectionError("simulated outage")
            return result

        with monkeypatch.context() as patch:
            if path == "pipeline":
                patch.setattr(pipe, "execute", delayed)
                patch.setattr(redis, "pipeline", lambda: pipe)
            else:
                patch.setattr(redis, "pttl", delayed)
            task = asyncio.create_task(use_once(pool))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                patch.undo()
                await peer.set(name, "new")
                with pytest.raises(NoKeyAvailable):
                    await asyncio.wait_for(pool.acquire(), 2)
                if outcome == "cancel":
                    task.cancel()
                resume.set()
                expected = RpmUnavailable if path == "recheck" and outcome == "failure" else NoKeyAvailable
                with pytest.raises(asyncio.CancelledError if outcome == "cancel" else expected):
                    await asyncio.wait_for(task, 2)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        pool.bind_redis(BrokenRedis(), None)
        with pytest.raises(NoKeyAvailable):
            await pool.acquire()
        assert pool.stats()["groq-1"]["in_flight"] == 0
        assert pool.stats()["groq-1"]["requests"] == 0
        assert not any(pool._pending.values())
        await peer.delete(name)
        pool.bind_redis(redis, TokenBucketLimiter(redis))
        assert await use_once(pool) == "groq-1"
