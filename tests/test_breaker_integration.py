"""Day 5 circuit-breaker scenarios through the real gateway request handler."""

import asyncio
import time

import fakeredis.aioredis
import pytest

from app.breaker import BreakerConfig, CircuitBreakers, State
from app.breaker_store import FailOpenBreakerStore, RedisBreakerStore
from app.config import settings
from app.providers.base import ProviderError
from tests.helpers.breaker_gateway_factory import make_breaker_gateway
from tests.helpers.fake_provider_server import FakeProvider
from tools.fake_provider.main import create_app


CHAT_URL = "/v1/chat/completions"
BODY = {
    "model": "breaker-chain",
    "messages": [{"role": "user", "content": "hello"}],
}


@pytest.fixture(scope="module")
def providers_pair():
    primary = FakeProvider(create_app())
    secondary = FakeProvider(create_app())
    try:
        primary.start()
        secondary.start()
        yield primary, secondary
    finally:
        # start() can time out after its server thread has begun. Check each
        # thread before stopping so partial startup is cleaned up safely.
        for provider in (secondary, primary):
            if provider.thread.ident is not None:
                provider.stop()


@pytest.fixture
def primary(providers_pair):
    providers_pair[0].reset()
    yield providers_pair[0]
    providers_pair[0].reset()


@pytest.fixture
def secondary(providers_pair):
    providers_pair[1].reset()
    yield providers_pair[1]
    providers_pair[1].reset()


@pytest.fixture
async def store():
    redis = fakeredis.aioredis.FakeRedis(
        server=fakeredis.FakeServer(), decode_responses=True
    )
    try:
        yield RedisBreakerStore(redis)
    finally:
        await redis.aclose()


@pytest.fixture(autouse=True)
def breaker_settings(monkeypatch):
    monkeypatch.setattr(settings, "breaker_enabled", True)
    monkeypatch.setattr(settings, "breaker_failure_threshold", 3)
    # Long enough that ordinary test execution never crosses cooldown; tests
    # needing a probe seed an already-expired opened_at via caller timestamps.
    monkeypatch.setattr(settings, "breaker_cooldown_seconds", 3600.0)
    monkeypatch.setattr(settings, "breaker_probe_lease_seconds", 30.0)
    monkeypatch.setattr(settings, "retry_max_retries", 2)
    monkeypatch.setattr(settings, "retry_base_delay", 0.0)
    monkeypatch.setattr(settings, "retry_max_delay", 0.0)


@pytest.fixture
async def client(primary, secondary, store):
    async with make_breaker_gateway(primary, secondary, store) as gateway_client:
        yield gateway_client


def cfg():
    return BreakerConfig.from_settings()


async def snapshot(store, provider):
    return await store.snapshot(provider, cfg(), time.time())


async def seed_open(store, provider="groq"):
    """Open a breaker with caller timestamps already past cooldown."""
    opened_at = time.time() - cfg().cooldown_seconds - 10.0
    for offset in range(cfg().failure_threshold):
        await store.record_failure(provider, cfg(), opened_at + offset, None)


async def trip_primary(client, primary, secondary, store):
    primary.set(error_rate=1.0, error_status=500)
    response = await client.post(CHAT_URL, json=BODY)
    assert response.status_code == 200
    assert response.headers["x-gateway-provider"] == "gemini"
    assert primary.calls == settings.retry_max_retries + 1
    assert secondary.calls == 1
    assert (await snapshot(store, "groq")).state is State.OPEN


async def test_healthy_primary_receives_all_routed_traffic(
    client, primary, secondary
):
    responses = [await client.post(CHAT_URL, json=BODY) for _ in range(5)]

    assert all(response.status_code == 200 for response in responses)
    assert [response.headers["x-gateway-provider"] for response in responses] == [
        "groq"
    ] * 5
    assert primary.calls == 5
    assert secondary.calls == 0


async def test_failures_open_breaker_and_shift_traffic(
    client, primary, secondary, store
):
    await trip_primary(client, primary, secondary, store)

    primary.set(error_rate=0.0)
    responses = [await client.post(CHAT_URL, json=BODY) for _ in range(4)]

    assert all(response.status_code == 200 for response in responses)
    assert all(response.headers["x-gateway-provider"] == "gemini" for response in responses)
    assert primary.calls == settings.retry_max_retries + 1
    assert secondary.calls == 5
    assert (await snapshot(store, "groq")).state is State.OPEN


async def test_client_errors_do_not_trip_or_fallback(client, primary, secondary, store):
    primary.set(fail_next=1, error_status=400)
    response = await client.post(CHAT_URL, json=BODY)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "provider_bad_request"
    assert primary.calls == 1
    assert secondary.calls == 0
    breaker = await snapshot(store, "groq")
    assert breaker.state is State.CLOSED
    assert breaker.consecutive_failures == 0


async def test_all_down_returns_normalized_provider_then_open_circuit_errors(
    client, primary, secondary, store
):
    primary.set(error_rate=1.0, error_status=500)
    secondary.set(error_rate=1.0, error_status=500)

    first = await client.post(CHAT_URL, json=BODY)
    assert first.status_code == 502
    assert first.json()["error"]["code"] == "provider_error"
    assert first.json()["error"]["provider"] == "gemini"
    assert primary.calls == 3
    assert secondary.calls == 3
    assert (await snapshot(store, "groq")).state is State.OPEN
    assert (await snapshot(store, "gemini")).state is State.OPEN

    before = (primary.calls, secondary.calls)
    second = await client.post(CHAT_URL, json=BODY)
    assert second.status_code == 503
    assert second.json()["error"]["code"] == "provider_circuit_open"
    assert second.json()["error"]["provider"] == "gemini"
    assert int(second.headers["retry-after"]) >= 1
    assert (primary.calls, secondary.calls) == before


async def test_recovered_provider_probe_closes_breaker(
    client, primary, secondary, store
):
    await seed_open(store)
    response = await client.post("/v1/chat/completions", json={
        **BODY,
        "model": "groq-model",
    })

    assert response.status_code == 200
    assert response.headers["x-gateway-provider"] == "groq"
    assert primary.calls == 1
    assert secondary.calls == 0
    breaker = await snapshot(store, "groq")
    assert breaker.state is State.CLOSED
    assert breaker.consecutive_failures == 0


async def test_failed_probe_reopens_breaker_and_fallback_serves_request(
    client, primary, secondary, store
):
    await seed_open(store)
    primary.set(error_rate=1.0, error_status=500)

    response = await client.post(CHAT_URL, json=BODY)

    assert response.status_code == 200
    assert response.headers["x-gateway-provider"] == "gemini"
    assert primary.calls == 1
    assert secondary.calls == 1
    assert (await snapshot(store, "groq")).state is State.OPEN


async def test_concurrent_half_open_burst_grants_exactly_one_probe(
    client, primary, secondary, store
):
    await seed_open(store)
    # Hold the first real upstream attempt behind an explicit event so all
    # concurrent acquires occur while its half-open lease is still active.
    primary.set(hold_response=True)
    direct = {**BODY, "model": "groq-model"}

    probe_request = asyncio.create_task(client.post(CHAT_URL, json=direct))
    denied = []
    started = False
    try:
        started = await primary.wait_until_held()
        if started:
            denied = await asyncio.gather(
                *(client.post(CHAT_URL, json=direct) for _ in range(11))
            )
        primary.release_held_request()
        probe_response = await probe_request
    finally:
        primary.release_held_request()
        if not probe_request.done():
            probe_request.cancel()
        await asyncio.gather(probe_request, return_exceptions=True)

    assert started, "half-open provider attempt did not reach the held fake"
    assert probe_response.status_code == 200
    assert len(denied) == 11
    assert all(
        response.json()["error"]["code"] == "provider_circuit_open"
        for response in denied
    )
    assert primary.calls == 1
    assert secondary.calls == 0
    assert (await snapshot(store, "groq")).state is State.CLOSED


async def test_mid_stream_failure_is_reported_without_switching_provider(
    client, primary, secondary, store
):
    primary.set(stream_cut_after=1)
    response = await client.post(CHAT_URL, json={**BODY, "stream": True})

    assert response.status_code == 200
    assert response.headers["x-gateway-provider"] == "groq"
    assert "data: [DONE]" not in response.text
    assert '"provider_unreachable"' in response.text
    assert primary.calls == 1
    assert secondary.calls == 0
    assert (await snapshot(store, "groq")).consecutive_failures == 1
    assert (await snapshot(store, "gemini")).consecutive_failures == 0


async def test_gemini_mid_stream_failure_is_counted_without_fallback(
    client, primary, secondary, store
):
    secondary.set(stream_cut_after=1)
    response = await client.post(
        CHAT_URL,
        json={**BODY, "model": "gemini-model", "stream": True},
    )

    assert response.status_code == 200
    assert response.headers["x-gateway-provider"] == "gemini"
    assert "data: [DONE]" not in response.text
    assert '"provider_unreachable"' in response.text
    assert primary.calls == 0
    assert secondary.calls == 1
    assert (await snapshot(store, "gemini")).consecutive_failures == 1
    assert (await snapshot(store, "groq")).consecutive_failures == 0


async def test_repeated_stream_failures_open_breaker_then_fallback(
    client, primary, secondary, store
):
    primary.set(stream_cut_after=1)
    stream = {**BODY, "model": "groq-model", "stream": True}

    for _ in range(cfg().failure_threshold):
        response = await client.post(CHAT_URL, json=stream)
        assert response.status_code == 200
        assert "data: [DONE]" not in response.text
        assert "provider_unreachable" in response.text

    assert primary.calls == cfg().failure_threshold
    assert (await snapshot(store, "groq")).state is State.OPEN

    response = await client.post(CHAT_URL, json=BODY)
    assert response.status_code == 200
    assert response.headers["x-gateway-provider"] == "gemini"
    assert primary.calls == cfg().failure_threshold
    assert secondary.calls == 1


async def test_redis_outage_is_fail_open_and_fallback_continues(primary, secondary):
    class BrokenStore:
        async def _fail(self, *_args, **_kwargs):
            raise ConnectionError("redis unavailable")

        acquire = record_success = record_failure = release = snapshot = _fail

    failing_store = FailOpenBreakerStore(BrokenStore())
    async with make_breaker_gateway(primary, secondary, failing_store) as client:
        primary.set(error_rate=1.0, error_status=500)
        responses = [await client.post(CHAT_URL, json=BODY) for _ in range(2)]

    assert all(response.status_code == 200 for response in responses)
    assert all(response.headers["x-gateway-provider"] == "gemini" for response in responses)
    assert primary.calls == 2 * (settings.retry_max_retries + 1)
    assert secondary.calls == 2


async def test_independent_breakers_share_state_through_redis():
    """Verify shared state with fakeredis clients, not a real Redis server."""
    server = fakeredis.FakeServer()
    redis_a = fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)
    redis_b = fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)
    store_a = RedisBreakerStore(redis_a)
    store_b = RedisBreakerStore(redis_b)
    config = cfg()
    fixed_now = time.time()
    first_instance = CircuitBreakers(store_a, config, clock=lambda: fixed_now)
    second_instance = CircuitBreakers(store_b, config, clock=lambda: fixed_now)

    try:
        first_failure_at = fixed_now - config.failure_threshold + 1
        for offset in range(config.failure_threshold):
            await store_a.record_failure(
                "groq", config, first_failure_at + offset, None
            )

        entered_provider = False
        with pytest.raises(ProviderError) as exc:
            async with second_instance.guard("groq"):
                entered_provider = True

        assert exc.value.code == "provider_circuit_open"
        assert not entered_provider
        assert (await first_instance.snapshot("groq")).state is State.OPEN
        assert (await second_instance.snapshot("groq")).state is State.OPEN
    finally:
        await asyncio.gather(redis_a.aclose(), redis_b.aclose())
