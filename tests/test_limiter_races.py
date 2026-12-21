"""Compare a deliberately racy counter with the production Lua scripts."""
import asyncio
import time
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from uuid import UUID

import fakeredis.aioredis
import pytest

from app.budget import BudgetTracker
from app.ratelimit import TokenBucketLimiter
from loadtests.bounds import max_admitted

KEY = UUID(int=1)


@pytest.fixture
async def client(monkeypatch):
    # Freeze fakeredis TIME and expiry, leaving asyncio's monotonic clock alone.
    monkeypatch.setattr(time, "time", lambda: 1_700_000_000)
    async with fakeredis.aioredis.FakeRedis(decode_responses=True) as redis:
        yield redis


async def test_naive_limiter_over_admits_under_concurrency(client):
    readers = asyncio.Barrier(200)

    async def naive_check():
        # Force every read to finish before any write.
        key = f"naive:{KEY}"
        balance = int(await client.hget(key, "tokens") or 50)
        await readers.wait()
        if balance < 1:
            return False
        await client.hset(key, "tokens", balance - 1)
        return True

    assert sum(await asyncio.gather(*(naive_check() for _ in range(200)))) == 200
    assert await client.hget(f"naive:{KEY}", "tokens") == "49"


async def test_lua_limiter_admits_exactly_the_bucket_size(client):
    limiter = TokenBucketLimiter(client)
    results = await asyncio.gather(*(limiter.check(KEY, 6, burst=50) for _ in range(200)))
    assert sum(r.allowed for r in results) == 50


async def test_lua_limiter_is_exact_on_every_repeat(client):
    limiter = TokenBucketLimiter(client)
    for trial in range(5):
        key = UUID(int=trial + 1)
        results = await asyncio.gather(*(limiter.check(key, 6, burst=40) for _ in range(300)))
        assert sum(r.allowed for r in results) == 40


async def test_many_keys_under_load_are_isolated_and_exact(client):
    limiter = TokenBucketLimiter(client)
    keys = [UUID(int=i + 1) for i in range(20)]

    async def hit(key):
        return key, (await limiter.check(key, 6, burst=10)).allowed

    results = await asyncio.gather(*(hit(key) for key in keys * 50))
    assert Counter(key for key, allowed in results if allowed) == {key: 10 for key in keys}


async def test_admitted_never_exceeds_the_token_bucket_bound_over_time(client, monkeypatch):
    # At 600/min, one token refills every 100 ms. Each wave saturates the bucket.
    limiter = TokenBucketLimiter(client)
    elapsed_ms = 0
    monkeypatch.setattr(time, "time", lambda: (1_700_000_000_000 + elapsed_ms) / 1000)

    async def worker():
        return int((await limiter.check(KEY, 600, burst=20)).allowed)

    admitted = 0
    for elapsed_ms in range(0, 1501, 50):
        admitted += sum(await asyncio.gather(*(worker() for _ in range(25))))
        assert admitted == max_admitted(20, 600, elapsed_ms=elapsed_ms)


async def test_spend_accounting_is_exact_even_when_admission_overshoots(client):
    tracker = BudgetTracker(client, clock=lambda: datetime(2026, 12, 17, tzinfo=timezone.utc))
    limit, cost = Decimal("0.10"), Decimal("0.01")
    # Barrier between preflight and settlement: all requests are in flight together.
    decisions = await asyncio.gather(*(tracker.check(KEY, limit, None) for _ in range(50)))
    assert all(d.allowed for d in decisions)
    assert await tracker.spent(KEY) == (Decimal(0), Decimal(0))
    await asyncio.gather(*(tracker.record(KEY, cost) for _ in decisions))
    assert await tracker.spent(KEY) == (Decimal("0.50"), Decimal("0.50"))
    follow_up = await tracker.check(KEY, limit, None)
    assert not follow_up.allowed and follow_up.reason == "daily"
