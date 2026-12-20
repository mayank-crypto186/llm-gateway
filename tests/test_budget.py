"""Budget tests run against fakeredis with an injectable clock (no Redis server needed)."""
import asyncio
import time
from unittest.mock import AsyncMock
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import anyio
import fakeredis
import fakeredis.aioredis
import pytest
from redis import exceptions as redis_errors
from redis.asyncio import Redis

from app.budget import (BudgetTracker, FailOpenBudgetTracker, from_units, next_day_start, next_month_start,
                        to_units, BudgetStateError, MAX_UNITS)

D = Decimal
KEY = "11111111-1111-4111-8111-111111111111"
OTHER = "22222222-2222-4222-8222-222222222222"


async def test_cancel_pending_settlement_disconnects_before_pool_reuse():
    """A loopback RESP stub withholds the EVAL reply. Use real redis-py I/O."""
    pending = asyncio.Event()
    disconnected = asyncio.Event()
    commands = []
    connections = []

    async def serve(reader, writer):
        connections.append(writer)
        try:
            while line := await reader.readline():
                parts = []
                for _ in range(int(line[1:])):
                    size = int((await reader.readline())[1:])
                    parts.append((await reader.readexactly(size + 2))[:-2])
                command = parts[0].upper()
                commands.append(command)
                if command == b"EVAL":
                    pending.set()
                    if await reader.read(1) == b"":
                        disconnected.set()
                    return
                writer.write(b"+PONG\r\n" if command == b"PING" else b"+OK\r\n")
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server, Redis(host="127.0.0.1", port=port, max_connections=1) as client:
        with anyio.fail_after(3):
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(BudgetTracker(client).record, KEY, D("0.01"))
                await pending.wait()
                tasks.cancel_scope.cancel()
            await disconnected.wait()
            assert await client.ping()
        assert commands.count(b"EVAL") == 1
        assert len(connections) == 2


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock(datetime(2026, 12, 17, 10, 30, tzinfo=timezone.utc))


@pytest.fixture
def server():
    return fakeredis.FakeServer()


def new_client(server):
    return fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)


@pytest.fixture
async def client(server):
    async with new_client(server) as redis:
        yield redis


@pytest.fixture
def budget(client, clock):
    return BudgetTracker(client, clock=clock)


# ---------- basics ----------

async def test_no_limits_always_allowed(budget):
    await budget.record(KEY, D("999"))
    d = await budget.check(KEY, None, None)
    assert d.allowed and d.reason is None
    assert d.daily_remaining is None and d.monthly_remaining is None


async def test_daily_limit_blocks_once_spent(budget):
    await budget.record(KEY, D("0.60"))
    assert (await budget.check(KEY, D("1.00"), None)).allowed
    await budget.record(KEY, D("0.40"))                       # now exactly at the limit
    d = await budget.check(KEY, D("1.00"), None)
    assert not d.allowed and d.reason == "daily"
    assert d.daily_remaining == D("0") and d.daily_spent == D("1.00")


async def test_remaining_is_reported_and_never_negative(budget):
    await budget.record(KEY, D("0.25"))
    d = await budget.check(KEY, D("1.00"), D("10.00"))
    assert d.daily_remaining == D("0.75") and d.monthly_remaining == D("9.75")
    await budget.record(KEY, D("5"))
    d = await budget.check(KEY, D("1.00"), D("10.00"))
    assert d.daily_remaining == D("0")                         # clamped, not -4.25


async def test_monthly_limit_blocks_independently(budget):
    await budget.record(KEY, D("3.00"))
    d = await budget.check(KEY, D("100"), D("3.00"))
    assert not d.allowed and d.reason == "monthly"


async def test_daily_is_reported_first_when_both_exceeded(budget):
    await budget.record(KEY, D("5"))
    d = await budget.check(KEY, D("1"), D("2"))
    assert d.reason == "daily"


# ---------- soft limit and estimate ----------

async def test_one_big_request_can_overshoot_the_limit(budget):
    """Documented behavior: the check happens before the cost is known."""
    await budget.record(KEY, D("0.99"))
    assert (await budget.check(KEY, D("1.00"), None)).allowed
    await budget.record(KEY, D("0.50"))                       # that request cost more than what was left
    assert (await budget.check(KEY, D("1.00"), None)).reason == "daily"
    assert (await budget.spent(KEY))[0] == D("1.49")


async def test_estimate_checks_projected_spending_without_reserving(budget):
    await budget.record(KEY, D("0.90"))
    assert (await budget.check(KEY, D("1.00"), None, estimate=D("0.05"))).allowed
    assert not (await budget.check(KEY, D("1.00"), None, estimate=D("0.20"))).allowed
    assert await budget.spent(KEY) == (D("0.90"), D("0.90"))


# ---------- period rollover ----------

async def test_daily_budget_resets_next_day_but_month_persists(budget, clock):
    await budget.record(KEY, D("2.00"))
    assert not (await budget.check(KEY, D("2.00"), D("10"))).allowed
    clock.now += timedelta(days=1)
    d = await budget.check(KEY, D("2.00"), D("10"))
    assert d.allowed
    assert d.daily_spent == D("0") and d.monthly_spent == D("2.00")


async def test_monthly_budget_resets_next_month(budget, clock):
    await budget.record(KEY, D("3.00"))
    assert not (await budget.check(KEY, None, D("3.00"))).allowed
    clock.now = datetime(2027, 1, 1, 0, 0, 5, tzinfo=timezone.utc)      # December -> January
    assert (await budget.check(KEY, None, D("3.00"))).allowed


async def test_reset_times_and_retry_after(budget, clock):
    await budget.record(KEY, D("5"))
    daily = await budget.check(KEY, D("1"), None)
    assert daily.reset_at == datetime(2026, 12, 18, tzinfo=timezone.utc)
    assert daily.retry_after_s == 48600
    monthly = await budget.check(KEY, None, D("1"))
    assert monthly.reset_at == datetime(2027, 1, 1, tzinfo=timezone.utc)


def test_period_boundaries():
    assert next_day_start(datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc)) == datetime(2027, 1, 1, tzinfo=timezone.utc)
    assert next_month_start(datetime(2026, 2, 10, tzinfo=timezone.utc)) == datetime(2026, 3, 1, tzinfo=timezone.utc)
    assert next_month_start(datetime(2026, 12, 10, tzinfo=timezone.utc)) == datetime(2027, 1, 1, tzinfo=timezone.utc)


# ---------- precision and atomicity ----------

async def test_tiny_costs_add_up_exactly(budget):
    for _ in range(1000):
        await budget.record(KEY, D("0.0000001"))              # a tenth of a micro-dollar each
    assert (await budget.spent(KEY))[0] == D("0.0001")        # no floating point drift


async def test_concurrent_records_are_all_counted(budget):
    await asyncio.gather(*[budget.record(KEY, D("0.01")) for _ in range(200)])
    assert await budget.spent(KEY) == (D("2.00"), D("2.00"))


async def test_keys_are_independent(budget):
    await budget.record(KEY, D("5"))
    assert (await budget.check(OTHER, D("1"), None)).allowed
    assert not (await budget.check(KEY, D("1"), None)).allowed


async def test_spend_is_shared_between_gateway_instances(server, clock):
    async with new_client(server) as first, new_client(server) as second:
        a = BudgetTracker(first, clock=clock)
        b = BudgetTracker(second, clock=clock)
        await a.record(KEY, D("1.00"))
        assert not (await b.check(KEY, D("1.00"), None)).allowed


async def test_counters_expire(client, budget):
    await budget.record(KEY, D("1"))
    daily_ttl = await client.ttl(f"gw:spend:{KEY}:d:20261217")
    monthly_ttl = await client.ttl(f"gw:spend:{KEY}:m:202612")
    assert 0 < daily_ttl <= 2 * 24 * 3600
    assert 2 * 24 * 3600 < monthly_ttl <= 40 * 24 * 3600


async def test_record_returns_new_totals(budget):
    assert await budget.record(KEY, D("0.5")) == (D("0.5"), D("0.5"))
    assert await budget.record(KEY, D("0.25")) == (D("0.75"), D("0.75"))


# ---------- validation ----------

async def test_negative_cost_is_rejected(budget):
    with pytest.raises(ValueError):
        await budget.record(KEY, D("-1"))


async def test_zero_cost_is_fine(budget):
    assert await budget.record(KEY, D("0")) == (D("0"), D("0"))


def test_unit_conversion_round_trips():
    assert to_units(D("0.0000000001")) == 1
    assert to_units("1.5") == 15_000_000_000
    assert from_units(15_000_000_000) == D("1.5")
    assert to_units(D("0.00000000004")) == 0              # below half a unit rounds down


# ---------- failure policy ----------

class BrokenTracker:
    async def check(self, *a, **k):
        raise ConnectionError("redis down")

    record = check


async def test_fail_open_allows_when_redis_is_down():
    t = FailOpenBudgetTracker(BrokenTracker(), fail_open=True)
    d = await t.check(KEY, D("1"), None)
    assert d.allowed and d.reason is None
    assert await t.record(KEY, D("1")) is None            # does not raise


async def test_fail_closed_blocks_when_redis_is_down():
    t = FailOpenBudgetTracker(BrokenTracker(), fail_open=False)
    d = await t.check(KEY, D("1"), None)
    assert not d.allowed and d.reason == "unavailable" and d.retry_after_s > 0


async def test_wrapper_passes_through_when_healthy(budget):
    t = FailOpenBudgetTracker(budget)
    await t.record(KEY, D("1.00"))
    assert not (await t.check(KEY, D("1.00"), None)).allowed


async def test_wrapper_does_not_hide_caller_bugs(budget):
    t = FailOpenBudgetTracker(budget)
    with pytest.raises(ValueError):
        await t.record(KEY, D("-1"))


async def test_tenth_decimal_is_preserved(budget):
    amount = D("0.0000000001")
    await budget.record(KEY, amount)
    assert await budget.spent(KEY) == (amount, amount)
    assert (await budget.check(KEY, None, amount)).reason == "monthly"


async def test_outage_recovery_and_strict_mode(budget, server):
    await budget.record(KEY, D("1"))
    tracker = FailOpenBudgetTracker(budget)
    strict = FailOpenBudgetTracker(budget, fail_open=False)
    server.connected = False
    try:
        assert (await tracker.check(KEY, D("1"), None)).allowed
        assert (await strict.check(KEY, D("1"), None)).reason == "unavailable"
    finally:
        server.connected = True
    assert (await tracker.check(KEY, D("1"), None)).reason == "daily"


@pytest.mark.parametrize("invalid", ["NaN", "Infinity", "922337203.6854775808"])
async def test_invalid_amount_never_changes_balance(budget, invalid):
    with pytest.raises(ValueError):
        await budget.record(KEY, invalid)
    assert await budget.spent(KEY) == (D(0), D(0))


@pytest.mark.parametrize("seconds, expected", [(0.1, 1), (1.1, 2), (60.01, 61)])
@pytest.mark.parametrize("limits", [(D(0), None), (None, D(0))])
async def test_fractional_wait_rounds_up(budget, clock, seconds, expected, limits):
    reset = datetime(2027, 1, 1, tzinfo=timezone.utc)
    clock.now = reset - timedelta(seconds=seconds)
    decision = await budget.check(KEY, *limits)
    assert decision.reset_at == reset
    assert decision.retry_after_s == expected


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("bad", ["", "-1", "+1", " 1", "1 ", "01", "1.0", "1e2",
                                 "abc", str(MAX_UNITS + 1), "hash"])
async def test_corruption_rejected_without_writes(budget, client, clock, monkeypatch, index, bad):
    monkeypatch.setattr(time, "time", lambda: 1700000000)
    keys = budget._keys(KEY, clock.now)
    await client.set(keys[1-index], "123", ex=37)
    if bad == "hash":
        await client.hset(keys[index], "value", "123")
        await client.expire(keys[index], 41)
    else:
        await client.set(keys[index], bad, ex=41)
    with pytest.raises(BudgetStateError):
        await budget.check(KEY, D(1), None)
    decision = await FailOpenBudgetTracker(budget).check(KEY, D(1), None)
    assert not decision.allowed
    assert decision.reason == "unavailable" and decision.retry_after_s == 5
    with pytest.raises(BudgetStateError):
        await budget.record(KEY, D("0.01"))
    assert await client.get(keys[1-index]) == "123"
    if bad == "hash":
        assert await client.hgetall(keys[index]) == {"value": "123"}
    else:
        assert await client.get(keys[index]) == bad
    assert await client.ttl(keys[1-index]) == 37
    assert await client.ttl(keys[index]) == 41


@pytest.mark.parametrize("balances", [(MAX_UNITS, 0), (0, MAX_UNITS), (MAX_UNITS, MAX_UNITS)])
async def test_overflow_preserves_both_counters(budget, client, clock, monkeypatch, balances):
    monkeypatch.setattr(time, "time", lambda: 1700000000)
    keys = budget._keys(KEY, clock.now)
    for key, balance in zip(keys, balances):
        await client.set(key, balance, ex=23)
    with pytest.raises(BudgetStateError, match="overflow"):
        await budget.record(KEY, from_units(1))
    for key, balance in zip(keys, balances):
        assert await client.get(key) == str(balance)
        assert await client.ttl(key) == 23


async def test_exact_int64_boundary(budget):
    await budget.record(KEY, from_units(MAX_UNITS - 1))
    expected = (D("922337203.6854775807"),) * 2
    assert await budget.record(KEY, from_units(1)) == expected
    assert await budget.spent(KEY) == expected


async def test_invalid_month_does_not_create_missing_day(budget, client, clock):
    day, month = budget._keys(KEY, clock.now)
    await client.set(month, "00")
    with pytest.raises(BudgetStateError):
        await budget.record(KEY, "0.1")
    assert not await client.exists(day)
    assert await client.get(month) == "00"
    assert await client.ttl(month) == -1


async def test_overflow_during_settlement_is_logged(budget, caplog):
    await budget.record(KEY, from_units(MAX_UNITS))
    tracker = FailOpenBudgetTracker(budget, fail_open=False)
    assert await tracker.record(KEY, from_units(1)) is None
    assert "BudgetStateError" in caplog.text
    assert await tracker.spent(KEY) == (from_units(MAX_UNITS),) * 2


async def test_concurrent_admissions_can_overshoot(budget):
    await budget.record(KEY, "0.99")
    decisions = await asyncio.gather(*(budget.check(KEY, D(1), None) for _ in range(3)))
    assert all(d.allowed for d in decisions)
    await asyncio.gather(*(budget.record(KEY, "0.10") for _ in decisions))
    assert await budget.spent(KEY) == (D("1.29"), D("1.29"))
    assert not (await budget.check(KEY, D(1), None)).allowed


async def test_strict_outage_allows_unlimited_keys():
    tracker = FailOpenBudgetTracker(BrokenTracker(), fail_open=False)
    assert (await tracker.check(KEY, None, None)).allowed


@pytest.mark.parametrize("error", [TypeError, redis_errors.DataError, redis_errors.ResponseError])
async def test_record_does_not_swallow_programming_errors(error):
    inner = AsyncMock()
    inner.record.side_effect = error("bug")
    with pytest.raises(error):
        await FailOpenBudgetTracker(inner).record(KEY, D(1))
