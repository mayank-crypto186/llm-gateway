"""Focused Redis store tests for the shared BreakerStore protocol."""
import asyncio
from types import SimpleNamespace

import fakeredis.aioredis
import pytest

from app.breaker_store import FailOpenBreakerStore, RedisBreakerStore

CFG = SimpleNamespace(
    failure_threshold=3,
    cooldown_seconds=30.0,
    probe_lease_seconds=10.0,
)
KEY = "cb:groq"


@pytest.fixture
def server():
    return fakeredis.FakeServer()


def new_client(server):
    return fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)


@pytest.fixture
def store(server):
    return RedisBreakerStore(new_client(server))


async def open_breaker(store, provider="groq", now=100.0):
    for i in range(CFG.failure_threshold):
        await store.record_failure(provider, CFG, now + i, False)


@pytest.mark.asyncio
async def test_closed_state_and_shared_schema(store):
    permit = await store.acquire("groq", CFG, 100.0)
    assert permit.allowed and not permit.probe
    assert await store._r.hgetall(KEY) == {
        "state": "closed",
        "consecutive_failures": "0",
    }


@pytest.mark.asyncio
async def test_threshold_opens_and_snapshot_uses_caller_clock(store):
    for now in (100.0, 101.0):
        change = await store.record_failure("groq", CFG, now, False)
        assert not change.changed
    change = await store.record_failure("groq", CFG, 102.0, False)
    assert change.changed and change.before.value == "closed" and change.after.value == "open"
    permit = await store.acquire("groq", CFG, 112.0)
    assert not permit.allowed and permit.retry_after == pytest.approx(20.0)
    snapshot = await store.snapshot("groq", CFG, 112.0)
    assert snapshot.state.value == "open"
    assert snapshot.consecutive_failures == 3
    assert snapshot.retry_in == pytest.approx(20.0)


@pytest.mark.asyncio
async def test_consecutive_success_resets_failures_and_refreshes_ttl(server):
    client = new_client(server)
    store = RedisBreakerStore(client)
    await store.record_failure("groq", CFG, 1.0, False)
    await client.expire(KEY, 100)
    change = await store.record_success("groq", CFG, 2.0, False)
    assert not change.changed
    assert await client.hget(KEY, "consecutive_failures") == "0"
    assert await client.ttl(KEY) > 100


@pytest.mark.asyncio
async def test_probe_acquire_success_and_failure_transitions(store):
    await open_breaker(store)
    denied = await store.acquire("groq", CFG, 131.0)
    assert not denied.allowed
    probe = await store.acquire("groq", CFG, 132.0)
    assert probe.allowed and probe.probe
    assert not (await store.acquire("groq", CFG, 132.1)).allowed
    change = await store.record_success("groq", CFG, 133.0, True)
    assert change.before.value == "half_open" and change.after.value == "closed"
    assert (await store.snapshot("groq", CFG, 131.0)).consecutive_failures == 0

    await open_breaker(store, now=200.0)
    probe = await store.acquire("groq", CFG, 232.0)
    assert probe.probe
    change = await store.record_failure("groq", CFG, 233.0, True)
    assert change.before.value == "half_open" and change.after.value == "open"
    assert not (await store.acquire("groq", CFG, 262.0)).allowed
    assert (await store.acquire("groq", CFG, 263.0)).probe


@pytest.mark.asyncio
async def test_expired_probe_lease_can_be_replaced(server):
    client = new_client(server)
    store = RedisBreakerStore(client)
    await open_breaker(store)

    first = await store.acquire("groq", CFG, 132.0)
    assert first.probe
    replacement = await store.acquire("groq", CFG, 143.0)
    assert replacement.probe


@pytest.mark.asyncio
async def test_concurrent_half_open_acquires_allow_exactly_one_probe(server):
    store = RedisBreakerStore(new_client(server))
    await open_breaker(store)

    results = await asyncio.gather(
        *(store.acquire("groq", CFG, 132.0) for _ in range(32))
    )

    allowed = [permit for permit in results if permit.allowed]
    denied = [permit for permit in results if not permit.allowed]
    assert len(allowed) == 1
    assert allowed[0].probe
    assert len(denied) == 31
    assert all(not permit.probe for permit in denied)


@pytest.mark.asyncio
async def test_release_frees_only_its_probe_lease(server):
    client = new_client(server)
    store = RedisBreakerStore(client)
    await open_breaker(store)
    await store.acquire("groq", CFG, 132.0)
    await store.release("groq", True)
    permit = await store.acquire("groq", CFG, 132.1)
    assert permit.allowed and permit.probe


@pytest.mark.asyncio
async def test_late_non_probe_events_do_not_change_half_open_state(store):
    await open_breaker(store)
    await store.acquire("groq", CFG, 132.0)
    assert not (await store.record_failure("groq", CFG, 133.0, False)).changed
    assert not (await store.record_success("groq", CFG, 134.0, False)).changed


@pytest.mark.asyncio
async def test_providers_are_independent(store):
    await open_breaker(store, "groq")
    assert not (await store.acquire("groq", CFG, 110.0)).allowed
    assert (await store.acquire("gemini", CFG, 110.0)).allowed


@pytest.mark.asyncio
async def test_keys_refresh_to_one_hour_ttl_on_mutations(store):
    await store.record_failure("groq", CFG, 100.0, False)
    assert 0 < await store._r.ttl(KEY) <= 3600
    await store.acquire("groq", CFG, 101.0)
    assert 0 < await store._r.ttl(KEY) <= 3600


class BrokenStore:
    async def acquire(self, *args, **kwargs):
        raise ConnectionError("redis down")

    record_failure = record_success = release = snapshot = acquire


@pytest.mark.asyncio
async def test_fail_open_preserves_protocol_and_allows_calls():
    store = FailOpenBreakerStore(BrokenStore())
    permit = await store.acquire("groq", CFG, 1.0)
    assert permit.allowed and not permit.probe
    await store.release("groq", permit.probe)
    with pytest.raises(ConnectionError, match="redis down"):
        await store.snapshot("groq", CFG, 1.0)
