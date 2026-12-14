"""Shared BreakerStore contract tests and Redis-specific integration tests."""

import asyncio

import fakeredis.aioredis
import pytest

from app.breaker import BreakerConfig, InMemoryBreakerStore, State
from app.breaker_store import FailOpenBreakerStore, RedisBreakerStore
from app.redis_client import breaker_key

CFG = BreakerConfig(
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


@pytest.fixture(params=["memory", "redis"], ids=["in-memory", "redis"])
def shared_store(request):
    if request.param == "memory":
        return InMemoryBreakerStore()
    return RedisBreakerStore(new_client(fakeredis.FakeServer()))


@pytest.fixture
def store(server):
    return RedisBreakerStore(new_client(server))


async def open_breaker(store, provider="groq", now=100.0):
    for i in range(CFG.failure_threshold):
        await store.record_failure(provider, CFG, now + i, None)


# Shared BreakerStore contract. Each case runs against both implementations.


@pytest.mark.asyncio
async def test_shared_initial_state_is_closed(shared_store):
    snapshot = await shared_store.snapshot("groq", CFG, 100.0)
    permit = await shared_store.acquire("groq", CFG, 100.0)

    assert snapshot.state is State.CLOSED
    assert snapshot.consecutive_failures == 0
    assert permit.allowed and not permit.probe
    assert permit.probe_id is None


@pytest.mark.asyncio
async def test_shared_failure_threshold_opens_breaker(shared_store):
    for index in range(CFG.failure_threshold - 1):
        change = await shared_store.record_failure("groq", CFG, 10.0 + index, None)
        assert change.after is State.CLOSED

    change = await shared_store.record_failure("groq", CFG, 12.0, None)
    snapshot = await shared_store.snapshot("groq", CFG, 12.0)

    assert change.before is State.CLOSED and change.after is State.OPEN
    assert snapshot.state is State.OPEN
    assert snapshot.consecutive_failures == CFG.failure_threshold


@pytest.mark.asyncio
async def test_shared_caller_timestamps_determine_transitions(shared_store):
    await open_breaker(shared_store, now=100.0)

    snapshot = await shared_store.snapshot("groq", CFG, 112.0)
    before_cooldown = await shared_store.acquire("groq", CFG, 131.0)
    at_cooldown = await shared_store.acquire("groq", CFG, 132.0)

    assert not before_cooldown.allowed
    assert before_cooldown.retry_after == pytest.approx(1.0)
    assert at_cooldown.allowed and at_cooldown.probe
    assert snapshot.retry_in == pytest.approx(20.0)


@pytest.mark.asyncio
async def test_shared_open_breaker_denies_before_cooldown(shared_store):
    await open_breaker(shared_store, now=100.0)

    permit = await shared_store.acquire("groq", CFG, 112.0)

    assert not permit.allowed
    assert not permit.probe
    assert permit.probe_id is None
    assert permit.retry_after == pytest.approx(20.0)


@pytest.mark.asyncio
async def test_shared_half_open_allows_only_one_probe(shared_store):
    await open_breaker(shared_store, now=100.0)

    first = await shared_store.acquire("groq", CFG, 132.0)
    second = await shared_store.acquire("groq", CFG, 132.1)

    assert first.allowed and first.probe and first.probe_id is not None
    assert not second.allowed and not second.probe


@pytest.mark.asyncio
async def test_shared_expired_lease_allows_replacement_probe(shared_store):
    await open_breaker(shared_store, now=100.0)
    first = await shared_store.acquire("groq", CFG, 132.0)

    replacement = await shared_store.acquire("groq", CFG, 142.0)

    assert first.allowed and first.probe_id is not None
    assert replacement.allowed and replacement.probe
    assert replacement.probe_id is not None
    assert replacement.probe_id != first.probe_id


@pytest.mark.asyncio
async def test_shared_successful_probe_closes_breaker(shared_store):
    await open_breaker(shared_store, now=100.0)
    probe = await shared_store.acquire("groq", CFG, 132.0)

    change = await shared_store.record_success(
        "groq", CFG, 133.0, probe.probe_id
    )
    snapshot = await shared_store.snapshot("groq", CFG, 133.0)

    assert change.before is State.HALF_OPEN and change.after is State.CLOSED
    assert snapshot.state is State.CLOSED
    assert snapshot.consecutive_failures == 0


@pytest.mark.asyncio
async def test_shared_failed_probe_reopens_breaker(shared_store):
    await open_breaker(shared_store, now=100.0)
    probe = await shared_store.acquire("groq", CFG, 132.0)

    change = await shared_store.record_failure(
        "groq", CFG, 133.0, probe.probe_id
    )
    snapshot = await shared_store.snapshot("groq", CFG, 133.0)

    assert change.before is State.HALF_OPEN and change.after is State.OPEN
    assert snapshot.state is State.OPEN
    assert snapshot.retry_in == pytest.approx(CFG.cooldown_seconds)


@pytest.mark.asyncio
async def test_shared_stale_probe_success_cannot_close_replacement(shared_store):
    await open_breaker(shared_store, now=0.0)
    stale = await shared_store.acquire("groq", CFG, 32.0)
    replacement = await shared_store.acquire("groq", CFG, 43.0)

    change = await shared_store.record_success(
        "groq", CFG, 44.0, stale.probe_id
    )

    assert not change.changed
    assert (await shared_store.snapshot("groq", CFG, 44.0)).state is State.HALF_OPEN
    assert not (await shared_store.acquire("groq", CFG, 44.1)).allowed
    assert (await shared_store.record_success(
        "groq", CFG, 45.0, replacement.probe_id
    )).after is State.CLOSED


@pytest.mark.asyncio
async def test_shared_stale_probe_failure_cannot_reopen_replacement(shared_store):
    await open_breaker(shared_store, now=0.0)
    stale = await shared_store.acquire("groq", CFG, 32.0)
    replacement = await shared_store.acquire("groq", CFG, 43.0)

    change = await shared_store.record_failure(
        "groq", CFG, 44.0, stale.probe_id
    )

    assert not change.changed
    assert (await shared_store.snapshot("groq", CFG, 44.0)).state is State.HALF_OPEN
    assert not (await shared_store.acquire("groq", CFG, 44.1)).allowed
    assert (await shared_store.record_failure(
        "groq", CFG, 45.0, replacement.probe_id
    )).after is State.OPEN


@pytest.mark.asyncio
async def test_shared_stale_release_cannot_release_replacement_lease(shared_store):
    await open_breaker(shared_store, now=0.0)
    stale = await shared_store.acquire("groq", CFG, 32.0)
    replacement = await shared_store.acquire("groq", CFG, 43.0)

    await shared_store.release("groq", stale.probe_id)
    denied = await shared_store.acquire("groq", CFG, 43.1)

    assert not denied.allowed
    await shared_store.release("groq", replacement.probe_id)
    next_probe = await shared_store.acquire("groq", CFG, 43.2)
    assert next_probe.allowed and next_probe.probe
    assert next_probe.probe_id not in (None, stale.probe_id, replacement.probe_id)


@pytest.mark.asyncio
async def test_shared_provider_states_are_isolated(shared_store):
    await open_breaker(shared_store, "groq", now=100.0)

    groq = await shared_store.acquire("groq", CFG, 110.0)
    gemini = await shared_store.acquire("gemini", CFG, 110.0)

    assert not groq.allowed
    assert gemini.allowed and not gemini.probe
    assert (await shared_store.snapshot("gemini", CFG, 110.0)).state is State.CLOSED


@pytest.mark.asyncio
async def test_shared_late_non_probe_events_do_not_corrupt_half_open_state(shared_store):
    await open_breaker(shared_store)
    probe = await shared_store.acquire("groq", CFG, 132.0)

    failure = await shared_store.record_failure("groq", CFG, 133.0, None)
    success = await shared_store.record_success("groq", CFG, 134.0, None)

    assert probe.probe_id is not None
    assert not failure.changed and not success.changed
    assert (await shared_store.snapshot("groq", CFG, 134.0)).state is State.HALF_OPEN
    assert not (await shared_store.acquire("groq", CFG, 134.1)).allowed


@pytest.mark.asyncio
async def test_shared_concurrent_acquire_allows_exactly_one_half_open_probe(shared_store):
    await open_breaker(shared_store)

    results = await asyncio.gather(
        *(shared_store.acquire("groq", CFG, 132.0) for _ in range(32))
    )
    allowed = [permit for permit in results if permit.allowed]
    denied = [permit for permit in results if not permit.allowed]

    assert len(allowed) == 1
    assert allowed[0].probe and allowed[0].probe_id is not None
    assert len(denied) == 31
    assert all(not permit.probe and permit.probe_id is None for permit in denied)


# Redis-specific integration behavior.


@pytest.mark.asyncio
async def test_redis_closed_state_uses_cb_schema(store):
    assert breaker_key("groq") == "cb:groq"
    permit = await store.acquire("groq", CFG, 100.0)

    assert permit.allowed and not permit.probe
    assert await store._r.hgetall(KEY) == {
        "state": "closed",
        "consecutive_failures": "0",
    }


@pytest.mark.asyncio
async def test_redis_success_resets_failures_and_refreshes_ttl(server):
    client = new_client(server)
    store = RedisBreakerStore(client)
    await store.record_failure("groq", CFG, 1.0, None)
    await client.expire(KEY, 100)

    change = await store.record_success("groq", CFG, 2.0, None)

    assert not change.changed
    assert await client.hget(KEY, "consecutive_failures") == "0"
    assert await client.ttl(KEY) > 100


@pytest.mark.asyncio
async def test_redis_mutations_refresh_one_hour_ttl(store):
    await store.record_failure("groq", CFG, 100.0, None)
    assert 0 < await store._r.ttl(KEY) <= 3600
    await store.acquire("groq", CFG, 101.0)
    assert 0 < await store._r.ttl(KEY) <= 3600


@pytest.mark.asyncio
async def test_redis_fractional_cooldown_lease_and_snapshot_values(server):
    client = new_client(server)
    store = RedisBreakerStore(client)
    cfg = BreakerConfig(
        failure_threshold=1,
        cooldown_seconds=2.75,
        probe_lease_seconds=1.75,
    )
    await store.record_failure("fractional", cfg, 100.0, None)

    snapshot = await store.snapshot("fractional", cfg, 101.25)
    cooldown_permit = await store.acquire("fractional", cfg, 101.25)
    probe = await store.acquire("fractional", cfg, 102.75)
    lease_permit = await store.acquire("fractional", cfg, 103.0)

    assert snapshot.retry_in == pytest.approx(1.5)
    assert not cooldown_permit.allowed
    assert cooldown_permit.retry_after == pytest.approx(1.5)
    assert probe.allowed and probe.probe
    assert not lease_permit.allowed
    assert lease_permit.retry_after == pytest.approx(1.5)


@pytest.mark.asyncio
async def test_redis_lua_concurrent_acquire_is_atomic(store):
    await open_breaker(store)

    permits = await asyncio.gather(
        *(store.acquire("groq", CFG, 132.0) for _ in range(32))
    )

    assert sum(permit.allowed for permit in permits) == 1
    assert sum(permit.probe for permit in permits) == 1


class BrokenStore:
    async def acquire(self, *args, **kwargs):
        raise ConnectionError("redis down")

    record_failure = record_success = release = snapshot = acquire


@pytest.mark.asyncio
async def test_redis_fail_open_preserves_protocol_and_allows_calls():
    store = FailOpenBreakerStore(BrokenStore())
    permit = await store.acquire("groq", CFG, 1.0)

    assert permit.allowed and not permit.probe
    await store.release("groq", permit.probe_id)
    with pytest.raises(ConnectionError, match="redis down"):
        await store.snapshot("groq", CFG, 1.0)

@pytest.mark.asyncio
async def test_shared_success_resets_failure_streak(shared_store):
    await shared_store.record_failure("groq", CFG, 100.0, None)
    await shared_store.record_failure("groq", CFG, 101.0, None)

    before = await shared_store.snapshot("groq", CFG, 102.0)
    assert before.consecutive_failures == 2

    await shared_store.record_success("groq", CFG, 102.0, None)

    after = await shared_store.snapshot("groq", CFG, 103.0)
    assert after.state is State.CLOSED
    assert after.consecutive_failures == 0

    await shared_store.record_failure("groq", CFG, 104.0, None)

    final = await shared_store.snapshot("groq", CFG, 104.0)
    assert final.state is State.CLOSED
    assert final.consecutive_failures == 1


@pytest.mark.asyncio
async def test_shared_released_probe_cannot_affect_replacement(shared_store):
    await open_breaker(shared_store, now=100.0)

    old = await shared_store.acquire("groq", CFG, 132.0)

    assert old.allowed
    assert old.probe
    assert old.probe_id is not None

    await shared_store.release("groq", old.probe_id)

    current = await shared_store.acquire("groq", CFG, 133.0)

    assert current.allowed
    assert current.probe
    assert current.probe_id is not None
    assert current.probe_id != old.probe_id

    success = await shared_store.record_success(
        "groq", CFG, 134.0, old.probe_id
    )

    failure = await shared_store.record_failure(
        "groq", CFG, 134.0, old.probe_id
    )

    await shared_store.release("groq", old.probe_id)

    assert not success.changed
    assert not failure.changed

    denied = await shared_store.acquire("groq", CFG, 134.0)
    assert not denied.allowed

    snapshot = await shared_store.snapshot("groq", CFG, 134.0)
    assert snapshot.state is State.HALF_OPEN

    change = await shared_store.record_success(
        "groq", CFG, 135.0, current.probe_id
    )

    assert change.after is State.CLOSED
