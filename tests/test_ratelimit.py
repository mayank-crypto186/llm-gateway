"""Run the token bucket Lua script on a shared fake Redis server."""

import asyncio
import time
from unittest.mock import AsyncMock
from uuid import UUID

import fakeredis.aioredis
import pytest
from redis import exceptions as redis_errors

from app.ratelimit import FailOpenRateLimiter, RateLimitDecision, TokenBucketLimiter
from app.redis_client import breaker_key, ratelimit_key

KEY = "94076c71-2d2c-4521-9300-dadccf3fdda5"


@pytest.fixture(autouse=True)
def advance(monkeypatch):
    # fakeredis uses wall time for TIME and expiry. Leave asyncio's monotonic clock alone.
    now = 1_700_000_000_000
    monkeypatch.setattr(time, "time", lambda: now / 1000)

    def advance_ms(ms):
        nonlocal now
        now += ms

    return advance_ms


@pytest.fixture
def server():
    return fakeredis.FakeServer()


@pytest.fixture
async def client(server):
    async with fakeredis.aioredis.FakeRedis(server=server, decode_responses=True) as redis:
        yield redis


@pytest.fixture
def limiter(client):
    return TokenBucketLimiter(client)


def test_key_contracts():
    assert breaker_key("groq") == "cb:groq"
    assert ratelimit_key(KEY) == f"rl:{KEY}"
    assert ratelimit_key(KEY.upper()) == ratelimit_key(UUID(KEY)) == f"rl:{KEY}"
    with pytest.raises(ValueError):
        ratelimit_key("gw_not_an_id")


@pytest.mark.parametrize("identifier", [
    "", "   ", None, "not-a-uuid", "gw_example", "Bearer gw_example",
    "Authorization: Bearer gw_example", " bearer GW_example ", "x" * 36,
])
async def test_invalid_identifier_never_reaches_redis(limiter, monkeypatch, identifier):
    script = AsyncMock()
    monkeypatch.setattr(limiter, "_script", script)
    with pytest.raises(ValueError, match="Expected an API key UUID"):
        await FailOpenRateLimiter(limiter).check(identifier, 60)
    script.assert_not_called()


async def test_first_request(limiter):
    assert await limiter.check(KEY, 60) == RateLimitDecision(True, 60, 59, 0, 1)


async def test_burst_exhausted(limiter):
    results = [await limiter.check(KEY, 6, burst=5) for _ in range(7)]
    assert [r.allowed for r in results] == [True] * 5 + [False] * 2
    assert results[5] == RateLimitDecision(False, 5, 0, 10, 50)


async def test_retry_rounds_up_until_exact_boundary(limiter, advance):
    await limiter.check(KEY, 600, burst=1)
    advance(99)
    assert await limiter.check(KEY, 600, 1) == RateLimitDecision(False, 1, 0, 1, 1)
    advance(1)
    assert (await limiter.check(KEY, 600, 1)).allowed


async def test_fractional_refill_survives_rejections(limiter, advance):
    await limiter.check(KEY, 1)
    for seconds in range(59, 0, -1):
        advance(1000)
        assert await limiter.check(KEY, 1) == RateLimitDecision(False, 1, 0, seconds, seconds)
    advance(1000)
    assert (await limiter.check(KEY, 1)).allowed


async def test_refill_clamped_to_capacity(limiter, advance):
    await limiter.check(KEY, 6000, 3)
    advance(200)
    results = [await limiter.check(KEY, 6000, 3) for _ in range(5)]
    assert [r.allowed for r in results] == [True, True, True, False, False]


async def test_keys_are_independent(limiter):
    other = "1b4a88d1-5261-4624-8dba-e610fde03b91"
    await limiter.check(KEY, 1)
    assert not (await limiter.check(KEY, 1)).allowed
    assert (await limiter.check(other, 1)).allowed


async def test_concurrent_clients_never_over_admit(server, limiter):
    async with fakeredis.aioredis.FakeRedis(server=server, decode_responses=True) as other:
        clients = (limiter, TokenBucketLimiter(other))
        results = await asyncio.gather(*(clients[i % 2].check(KEY, 6, 50) for i in range(200)))
    assert sum(r.allowed for r in results) == 50
    assert sorted(r.remaining for r in results if r.allowed) == list(range(50))


async def test_shared_state(server, limiter):
    await limiter.check(KEY, 6, 3, cost=3)
    async with fakeredis.aioredis.FakeRedis(server=server, decode_responses=True) as other:
        assert not (await TokenBucketLimiter(other).check(KEY, 6, 3)).allowed


async def test_weighted_rejection_does_not_deduct(limiter):
    assert (await limiter.check(KEY, 60, 10, cost=4)).remaining == 6
    assert await limiter.check(KEY, 60, 10, cost=7) == RateLimitDecision(False, 10, 6, 1, 4)
    assert (await limiter.check(KEY, 60, 10, cost=6)).allowed


async def test_lower_capacity_clamps_existing_balance(limiter):
    await limiter.check(KEY, 60, 50)
    assert (await limiter.check(KEY, 60, 5)).remaining == 4


async def test_reset_to_full(limiter):
    assert await limiter.check(KEY, 60, 10, cost=10) == RateLimitDecision(True, 10, 0, 0, 10)


@pytest.mark.parametrize("burst,ttl", [(None, 120), (90, 150)])
async def test_idle_expiry_and_recreation(client, limiter, advance, burst, ttl):
    await limiter.check(KEY, 60, burst)
    assert await client.ttl(ratelimit_key(KEY)) == ttl
    advance((ttl + 1) * 1000)
    assert not await client.exists(ratelimit_key(KEY))
    assert (await limiter.check(KEY, 60, burst)).remaining == (burst or 60) - 1


@pytest.mark.parametrize("rate,burst,cost", [
    (0, None, 1), (-5, None, 1), (60, 0, 1), (60, None, 0),
    (60, 5, 6), (60, None, -1), (60, 2, 1.5), (True, None, 1),
])
async def test_invalid_arguments_propagate(limiter, rate, burst, cost):
    with pytest.raises(ValueError):
        await FailOpenRateLimiter(limiter).check(KEY, rate, burst, cost)


@pytest.mark.parametrize("error", [
    redis_errors.ConnectionError, redis_errors.TimeoutError, ConnectionError, TimeoutError,
])
async def test_fail_open_warning_is_safe(error, caplog):
    inner = AsyncMock(spec=TokenBucketLimiter)
    inner.check.side_effect = error("sensitive details")
    decision = await FailOpenRateLimiter(inner).check(KEY, 60, burst=5)
    assert decision == RateLimitDecision(True, 5, None, 0, 0)
    assert ("gateway.ratelimit", "WARNING") in [(r.name, r.levelname) for r in caplog.records]
    assert "failing open" in caplog.text
    assert KEY not in caplog.text and "sensitive details" not in caplog.text


@pytest.mark.parametrize("error", [
    TypeError, AttributeError, redis_errors.ResponseError,
    redis_errors.AuthenticationError, redis_errors.AuthorizationError,
])
async def test_unexpected_errors_propagate(error):
    inner = AsyncMock(spec=TokenBucketLimiter)
    inner.check.side_effect = error("unexpected")
    with pytest.raises(error):
        await FailOpenRateLimiter(inner).check(KEY, 60)


@pytest.mark.parametrize("reply", [
    None, [1], ["1", 0, 0, 1, 0], [2, 0, 0, 1, 0], [1, 0, 3, 1, 0],
    [1, 59, 0, 7, 5001], [1, 59, 0, 1, -1], [1, 59, 0, 1, 1000],
])
async def test_malformed_script_result_propagates(limiter, monkeypatch, reply):
    monkeypatch.setattr(limiter, "_script", AsyncMock(return_value=reply))
    with pytest.raises(ValueError):
        await FailOpenRateLimiter(limiter).check(KEY, 60)


@pytest.mark.parametrize("reply", [
    [1, 4, 0, 1],  # Paying two from five can leave at most three.
    [0, 2, 1, 3],  # Enough tokens to pay.
    [1, 3, 0, 0],  # Nonempty deficit with zero reset.
    [0, 1, 0, 4],  # Rejection without retry delay.
    [0, 1, 5, 4],  # Retry exceeds reset.
    [1, 3, 0, 3],  # Three tokens left, reset should take two seconds.
    [0, 1, 2, 4],  # One token left, retry should take one second.
    [0, 0, 1, 5],  # At least two seconds to afford the cost.
    [0, 0, 2, 6],  # Longer than a full refill.
])
async def test_impossible_decisions_propagate(limiter, monkeypatch, reply):
    monkeypatch.setattr(limiter, "_script", AsyncMock(return_value=[*reply, 0]))
    with pytest.raises(ValueError, match="Inconsistent"):
        await FailOpenRateLimiter(limiter).check(KEY, 60, burst=5, cost=2)


async def test_rounded_waits_share_fractional_balance(limiter, advance):
    await limiter.check(KEY, 7, burst=3, cost=3)
    advance(5000)
    assert await limiter.check(KEY, 7, 3, cost=2) == RateLimitDecision(False, 3, 0, 13, 21)


@pytest.mark.parametrize("state,message", [
    ({"other": 1}, "incomplete rate limit bucket"),
    ({"ts": 1}, "incomplete rate limit bucket"),
    ({"units": 1}, "incomplete rate limit bucket"),
    ({"units": "bad", "ts": 1}, "invalid rate limit balance"),
    ({"units": -1, "ts": 1}, "invalid rate limit balance"),
    ({"units": 2**31 * 60000, "ts": 1}, "invalid rate limit balance"),
    ({"units": "1.5", "ts": 1}, "invalid rate limit balance"),
    ({"units": 0, "ts": "bad"}, "invalid rate limit timestamp"),
    ({"units": 0, "ts": -1}, "invalid rate limit timestamp"),
    ({"units": 0, "ts": 1_700_000_005_001}, "invalid rate limit timestamp"),
])
async def test_corrupt_bucket_is_preserved(client, limiter, state, message):
    key = ratelimit_key(KEY)
    await client.hset(key, mapping=state)
    before = await client.hgetall(key)
    with pytest.raises(redis_errors.ResponseError, match=message):
        await FailOpenRateLimiter(limiter).check(KEY, 60)
    assert await client.hgetall(key) == before
    assert await client.ttl(key) == -1


async def test_backward_clock_freezes_refill(client, limiter, advance):
    await limiter.check(KEY, 60, burst=3, cost=2)
    key = ratelimit_key(KEY)
    before = await client.hgetall(key)
    advance(-5000)
    for step, retry, reset in ((0, 6, 7), (4000, 2, 3), (1000, 1, 2)):
        advance(step)
        decision = await limiter.check(KEY, 60, burst=3, cost=2)
        assert decision == RateLimitDecision(False, 3, 1, retry, reset)
        assert await client.hgetall(key) == before
    advance(1000)
    assert await limiter.check(KEY, 60, 3, cost=2) == RateLimitDecision(True, 3, 0, 0, 3)


async def test_rollback_allows_spending_and_rounds_combined_wait_once(limiter, advance):
    wrapped = FailOpenRateLimiter(limiter)
    assert await wrapped.check(UUID(KEY), 120, 2) == RateLimitDecision(True, 2, 1, 0, 1)
    advance(-500)
    assert await wrapped.check(KEY, 120, 2) == RateLimitDecision(True, 2, 0, 0, 2)
    assert await wrapped.check(UUID(KEY), 120, 2) == RateLimitDecision(False, 2, 0, 1, 2)
    advance(999)
    assert await wrapped.check(KEY, 120, 2) == RateLimitDecision(False, 2, 0, 1, 1)
    advance(1)
    assert await wrapped.check(KEY, 120, 2) == RateLimitDecision(True, 2, 0, 0, 1)


async def test_large_rollback_preserves_bucket_and_recovers(client, limiter, advance):
    wrapped = FailOpenRateLimiter(limiter)
    await wrapped.check(KEY, 60, 1)
    key = ratelimit_key(KEY)
    advance(-5001)
    before = await client.hgetall(key)
    ttl = await client.pttl(key)
    assert ttl > 0
    with pytest.raises(redis_errors.ResponseError, match="invalid rate limit timestamp"):
        await wrapped.check(KEY, 60, 1)
    assert await client.hgetall(key) == before
    assert await client.pttl(key) == ttl
    advance(1)
    assert await wrapped.check(KEY, 60, 1) == RateLimitDecision(False, 1, 0, 6, 6)
    advance(6000)
    assert await wrapped.check(KEY, 60, 1) == RateLimitDecision(True, 1, 0, 0, 1)


async def test_forward_refill_and_reset(limiter, advance):
    assert await limiter.check(KEY, 30, 3, 3) == RateLimitDecision(True, 3, 0, 0, 6)
    advance(1500)
    assert await limiter.check(KEY, 30, 3) == RateLimitDecision(False, 3, 0, 1, 5)
    advance(500)
    assert await limiter.check(KEY, 30, 3) == RateLimitDecision(True, 3, 0, 0, 6)


async def test_maximum_inputs_and_exact_balance(client, limiter, advance):
    maximum = 2**31 - 1
    await limiter.check(KEY, maximum, maximum, maximum)
    advance(59999)
    await limiter.check(KEY, maximum)
    assert int(await client.hget(ratelimit_key(KEY), "units")) == 59999 * maximum - 60000
    advance(60000)
    assert await limiter.check(KEY, maximum, maximum, maximum) == RateLimitDecision(
        True, maximum, 0, 0, 60
    )


@pytest.mark.parametrize("field", ["limit_per_min", "burst", "cost"])
@pytest.mark.parametrize("invalid", [2**31, float("inf"), float("-inf"), float("nan"), False])
async def test_unsafe_numeric_inputs_never_reach_redis(limiter, monkeypatch, field, invalid):
    script = AsyncMock()
    monkeypatch.setattr(limiter, "_script", script)
    args = {"limit_per_min": 60, field: invalid}
    with pytest.raises(ValueError, match=field):
        await FailOpenRateLimiter(limiter).check(KEY, **args)
    script.assert_not_called()


async def test_redis_script_error_propagates(client, limiter):
    await client.set(ratelimit_key(KEY), "wrong type")
    with pytest.raises(redis_errors.ResponseError):
        await FailOpenRateLimiter(limiter).check(KEY, 60)


async def test_recovery_restores_enforcement(server, limiter, advance):
    wrapped = FailOpenRateLimiter(limiter)
    assert (await wrapped.check(KEY, 1)).allowed
    assert not (await wrapped.check(KEY, 1)).allowed
    server.connected = False
    assert await wrapped.check(KEY, 1) == RateLimitDecision(True, 1, None, 0, 0)
    server.connected = True
    assert not (await wrapped.check(KEY, 1)).allowed
    advance(60000)
    assert (await wrapped.check(KEY, 1)).allowed
