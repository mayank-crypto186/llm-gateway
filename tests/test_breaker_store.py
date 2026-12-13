"""Breaker store tests run the real Lua scripts against fakeredis (no Redis server needed)."""
import asyncio

import fakeredis
import fakeredis.aioredis
import pytest

from app.breaker_store import FailOpenBreakerStore, RedisBreakerStore

COOLDOWN = 0.2   # seconds; kept short so tests are quick


@pytest.fixture
def server():
    return fakeredis.FakeServer()


def new_client(server):
    return fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)


@pytest.fixture
def store(server):
    return RedisBreakerStore(new_client(server))


async def open_breaker(store, provider="groq", threshold=3):
    for _ in range(threshold):
        await store.record_failure(provider, threshold)


async def test_closed_by_default(store):
    d = await store.allow("groq", COOLDOWN)
    assert d.allowed and d.state == "closed"


async def test_opens_after_threshold_consecutive_failures(store):
    assert await store.record_failure("groq", 3) == "closed"
    assert await store.record_failure("groq", 3) == "closed"
    assert await store.record_failure("groq", 3) == "open"
    d = await store.allow("groq", COOLDOWN)
    assert not d.allowed and d.state == "open"


async def test_success_resets_the_failure_streak(store):
    await store.record_failure("groq", 3)
    await store.record_failure("groq", 3)
    await store.record_success("groq")
    await store.record_failure("groq", 3)
    await store.record_failure("groq", 3)
    assert (await store.get("groq"))["state"] == "closed"   # never 3 in a row


async def test_after_cooldown_exactly_one_probe_is_allowed(store):
    await open_breaker(store)
    await asyncio.sleep(COOLDOWN + 0.05)
    first = await store.allow("groq", COOLDOWN)
    second = await store.allow("groq", COOLDOWN)
    assert first.allowed and first.state == "half_open"
    assert not second.allowed and second.state == "half_open"


async def test_successful_probe_closes_the_breaker(store):
    await open_breaker(store)
    await asyncio.sleep(COOLDOWN + 0.05)
    await store.allow("groq", COOLDOWN)
    assert await store.record_success("groq") == "closed"
    assert (await store.allow("groq", COOLDOWN)).allowed
    assert (await store.get("groq"))["failures"] == 0


async def test_failed_probe_reopens_and_restarts_cooldown(store):
    await open_breaker(store)
    await asyncio.sleep(COOLDOWN + 0.05)
    await store.allow("groq", COOLDOWN)
    assert await store.record_failure("groq", 3) == "open"
    d = await store.allow("groq", COOLDOWN)       # cooldown restarted, so still blocked
    assert not d.allowed and d.state == "open"


async def test_concurrent_callers_only_one_wins_the_probe(store):
    await open_breaker(store)
    await asyncio.sleep(COOLDOWN + 0.05)
    results = await asyncio.gather(*[store.allow("groq", COOLDOWN) for _ in range(25)])
    assert sum(r.allowed for r in results) == 1


async def test_max_probes_can_be_raised(store):
    await open_breaker(store)
    await asyncio.sleep(COOLDOWN + 0.05)
    results = [await store.allow("groq", COOLDOWN, max_probes=3) for _ in range(5)]
    assert [r.allowed for r in results] == [True, True, True, False, False]


async def test_probe_that_never_reports_back_does_not_wedge_the_breaker(store):
    await open_breaker(store)
    await asyncio.sleep(COOLDOWN + 0.05)
    assert (await store.allow("groq", COOLDOWN)).allowed          # probe starts, then "crashes"
    assert not (await store.allow("groq", COOLDOWN)).allowed
    await asyncio.sleep(COOLDOWN + 0.05)
    assert (await store.allow("groq", COOLDOWN)).allowed          # a new probe is allowed


async def test_late_events_while_open_do_not_change_state(store):
    await open_breaker(store)
    assert await store.record_success("groq") == "open"           # late success from an old request
    assert await store.record_failure("groq", 3) == "open"
    assert (await store.get("groq"))["state"] == "open"


async def test_providers_are_independent(store):
    await open_breaker(store, "groq")
    assert not (await store.allow("groq", COOLDOWN)).allowed
    assert (await store.allow("gemini", COOLDOWN)).allowed


async def test_state_is_shared_between_gateway_instances(server):
    instance_a = RedisBreakerStore(new_client(server))
    instance_b = RedisBreakerStore(new_client(server))   # a second gateway process, same Redis
    await open_breaker(instance_a)
    d = await instance_b.allow("groq", COOLDOWN)
    assert not d.allowed and d.state == "open"


async def test_get_returns_a_snapshot(store):
    await store.record_failure("groq", 5)
    await store.record_failure("groq", 5)
    snap = await store.get("groq")
    assert snap["state"] == "closed" and snap["failures"] == 2 and snap["opened_at_ms"] is None
    await open_breaker(store, "gemini")
    assert (await store.get("gemini"))["opened_at_ms"] is not None


async def test_reset_clears_state(store):
    await open_breaker(store)
    await store.reset("groq")
    assert (await store.allow("groq", COOLDOWN)).allowed


async def test_keys_expire_so_idle_breakers_clean_up(server):
    client = new_client(server)
    store = RedisBreakerStore(client)
    await store.record_failure("groq", 5)
    assert 0 < await client.ttl("gw:breaker:groq") <= 3600


# ---------- fail-open behavior ----------

class BrokenStore:
    async def allow(self, *a, **k):
        raise ConnectionError("redis down")

    record_failure = record_success = get = reset = allow


async def test_fail_open_allows_requests_when_redis_is_down():
    store = FailOpenBreakerStore(BrokenStore())
    d = await store.allow("groq", 30)
    assert d.allowed and d.state == "unknown"
    assert await store.record_failure("groq", 5) == "unknown"     # does not raise
    assert await store.record_success("groq") == "unknown"
    assert (await store.get("groq"))["state"] == "unknown"
    await store.reset("groq")


async def test_fail_open_passes_through_when_healthy(server):
    store = FailOpenBreakerStore(RedisBreakerStore(new_client(server)))
    await open_breaker(store)
    assert not (await store.allow("groq", COOLDOWN)).allowed
