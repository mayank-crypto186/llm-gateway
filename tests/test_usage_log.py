import asyncio
import re
import time
from decimal import Decimal
from types import SimpleNamespace

import asyncpg
import pytest

from app.providers.base import ProviderError
from app.tokens import TokenUsage
from app.usage_log import (
    INSERT_SQL,
    UsageContext,
    UsageLogger,
    UsageRecord,
    build_record,
    ensure_schema,
    log_error_usage,
    submit,
)


async def no_sleep(seconds):
    return None


# ---------- a fake connection pool ----------
class FakeTransaction:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeConn:
    def __init__(self, pool):
        self.pool = pool

    def transaction(self):
        return FakeTransaction()

    async def executemany(self, sql, rows):
        rows = list(rows)
        self.pool.executemany_calls.append(rows)
        if self.pool.hang:
            await asyncio.Event().wait()
        if self.pool.poison_key is not None and any(
            row[2] == self.pool.poison_key for row in rows
        ):
            raise asyncpg.DataError("bad row")
        if self.pool.fail_times > 0:
            self.pool.fail_times -= 1
            raise RuntimeError("db down")
        self.pool.rows.extend(rows)

    async def execute(self, sql, *args):
        self.pool.executed.append((sql, args))


class FakeAcquire:
    def __init__(self, pool):
        self.pool = pool

    async def __aenter__(self):
        return FakeConn(self.pool)

    async def __aexit__(self, *exc):
        return False


class FakePool:
    def __init__(self):
        self.rows = []
        self.executemany_calls = []
        self.executed = []
        self.fail_times = 0
        self.poison_key = None
        self.hang = False

    def acquire(self, timeout=None):
        return FakeAcquire(self)


def rec(key="k1", **overrides) -> UsageRecord:
    fields = dict(
        key_id=key,
        requested_model="m",
        status="ok",
        provider="p",
        model="m",
        prompt_tokens=1,
        completion_tokens=2,
        total_tokens=3,
        usage_source="provider",
        cost_usd=Decimal("0.000001"),
        latency_ms=5,
    )
    fields.update(overrides)
    return UsageRecord(**fields)


def make_logger(pool, **kwargs) -> UsageLogger:
    kwargs.setdefault("flush_interval", 0.05)
    kwargs.setdefault("retry_delay", 0.0)
    kwargs.setdefault("sleep", no_sleep)
    return UsageLogger(pool, **kwargs)


# ---------- batching ----------
@pytest.mark.asyncio
async def test_queued_records_are_written_in_one_batch():
    pool = FakePool()
    usage_logger = make_logger(pool)
    await usage_logger.start()
    for i in range(5):
        assert usage_logger.log(rec(f"k{i}")) is True
    await usage_logger.stop()
    assert len(pool.rows) == 5
    assert len(pool.executemany_calls) == 1
    assert (usage_logger.written, usage_logger.dropped, usage_logger.lost) == (5, 0, 0)


@pytest.mark.asyncio
async def test_batch_size_splits_large_queues():
    pool = FakePool()
    usage_logger = make_logger(pool, batch_size=2)
    await usage_logger.start()
    for i in range(5):
        usage_logger.log(rec(f"k{i}"))
    await usage_logger.stop()
    assert [len(call) for call in pool.executemany_calls] == [2, 2, 1]
    assert len(pool.rows) == 5


@pytest.mark.asyncio
async def test_log_never_blocks_and_drops_when_the_queue_is_full():
    usage_logger = make_logger(FakePool(), queue_size=2)  # not started: nothing drains
    assert [usage_logger.log(rec()) for _ in range(3)] == [True, True, False]
    assert usage_logger.dropped == 1


# ---------- failures ----------
@pytest.mark.asyncio
async def test_a_transient_database_error_is_retried():
    pool = FakePool()
    pool.fail_times = 2
    usage_logger = make_logger(pool, max_attempts=3)
    await usage_logger.start()
    usage_logger.log(rec())
    await usage_logger.stop()
    assert len(pool.rows) == 1
    assert len(pool.executemany_calls) == 3
    assert usage_logger.lost == 0


@pytest.mark.asyncio
async def test_gives_up_after_max_attempts_without_raising(caplog):
    pool = FakePool()
    pool.fail_times = 99
    usage_logger = make_logger(pool, max_attempts=3)
    await usage_logger.start()
    usage_logger.log(rec())
    await usage_logger.stop()
    assert pool.rows == []
    assert (usage_logger.written, usage_logger.lost) == (0, 1)
    assert any("usage_log_write_failed" in m for m in caplog.messages)


@pytest.mark.asyncio
async def test_connection_errors_are_not_isolated_record_by_record():
    pool = FakePool()
    pool.fail_times = 99
    usage_logger = make_logger(pool, max_attempts=2)
    await usage_logger.start()
    for i in range(3):
        usage_logger.log(rec(f"k{i}"))
    await usage_logger.stop()
    assert len(pool.executemany_calls) == 2  # the batch, twice: no per-record calls
    assert usage_logger.lost == 3


@pytest.mark.asyncio
async def test_one_bad_record_does_not_take_its_neighbours_down():
    pool = FakePool()
    pool.poison_key = "bad"
    usage_logger = make_logger(pool)
    await usage_logger.start()
    for key in ("good1", "bad", "good2"):
        usage_logger.log(rec(key))
    await usage_logger.stop()
    assert sorted(row[2] for row in pool.rows) == ["good1", "good2"]
    assert (usage_logger.written, usage_logger.lost) == (2, 1)


# ---------- shutdown ----------
@pytest.mark.asyncio
async def test_stop_flushes_pending_records_and_rejects_later_ones():
    pool = FakePool()
    usage_logger = make_logger(pool, flush_interval=30.0)  # would wait 30 s without a stop
    await usage_logger.start()
    usage_logger.log(rec())
    await usage_logger.stop()
    assert len(pool.rows) == 1
    assert usage_logger.log(rec()) is False
    assert usage_logger.dropped == 1
    await usage_logger.stop()  # idempotent


@pytest.mark.asyncio
async def test_stop_does_not_hang_when_the_database_does(caplog):
    pool = FakePool()
    pool.hang = True
    usage_logger = make_logger(pool)
    await usage_logger.start()
    usage_logger.log(rec())
    await asyncio.wait_for(usage_logger.stop(timeout=0.2), 5)
    assert any("shutdown timed out" in m for m in caplog.messages)


# ---------- rows and SQL ----------
def test_insert_is_idempotent_and_matches_the_row():
    assert "ON CONFLICT (id) DO NOTHING" in INSERT_SQL
    placeholders = set(re.findall(r"\$(\d+)", INSERT_SQL))
    assert len(placeholders) == len(rec().as_row())


def test_every_record_has_its_own_id():
    assert rec().id != rec().id


@pytest.mark.asyncio
async def test_ensure_schema_takes_the_advisory_lock_then_creates_the_table():
    pool = FakePool()
    await ensure_schema(pool)
    statements = [sql for sql, _ in pool.executed]
    assert statements[0].startswith("SELECT pg_advisory_xact_lock")
    assert "CREATE TABLE IF NOT EXISTS usage_logs" in statements[1]
    assert "usage_logs_key_created_idx" in statements[1]


# ---------- building records ----------
def test_build_record_for_a_success():
    ctx = UsageContext(
        key_id="k", requested_model="chain", started=time.monotonic() - 0.25, request_id="r1"
    )
    usage = TokenUsage(10, 5, 15, "provider")
    record = build_record(
        ctx,
        status="ok",
        provider="gemini",
        model="gem",
        fallbacks=1,
        usage=usage,
        cost=Decimal("0.5"),
    )
    assert (record.key_id, record.requested_model, record.request_id) == ("k", "chain", "r1")
    assert (record.provider, record.model, record.fallbacks) == ("gemini", "gem", 1)
    assert (record.prompt_tokens, record.completion_tokens, record.total_tokens) == (10, 5, 15)
    assert (record.usage_source, record.cost_usd, record.streamed) == ("provider", Decimal("0.5"), False)
    assert record.latency_ms >= 250


def test_build_record_for_an_error_has_no_tokens_and_unknown_cost():
    ctx = UsageContext(key_id="k", requested_model="m", started=time.monotonic())
    record = build_record(ctx, status="error", provider="gemini", error_code="provider_error")
    assert (record.prompt_tokens, record.completion_tokens, record.total_tokens) == (0, 0, 0)
    assert (record.usage_source, record.cost_usd) == (None, None)
    assert record.error_code == "provider_error"


# ---------- the error handler's logging ----------
class RecordingLogger:
    def __init__(self):
        self.records = []

    def log(self, record):
        self.records.append(record)
        return True


def fake_request(ctx, usage_logger):
    return SimpleNamespace(
        state=SimpleNamespace(usage_ctx=ctx),
        app=SimpleNamespace(state=SimpleNamespace(usage_logger=usage_logger)),
    )


def test_log_error_usage_writes_one_record_per_request():
    recorder = RecordingLogger()
    ctx = UsageContext(key_id="k", requested_model="m", started=time.monotonic())
    request = fake_request(ctx, recorder)
    error = ProviderError(502, "provider_error", "x", True, "gemini")
    log_error_usage(request, error)
    log_error_usage(request, error)  # already logged: ignored
    assert len(recorder.records) == 1
    record = recorder.records[0]
    assert (record.status, record.error_code, record.provider) == ("error", "provider_error", "gemini")


def test_logging_helpers_never_raise():
    ctx = UsageContext(key_id="k", requested_model="m", started=time.monotonic())

    class Broken:
        def log(self, record):
            raise RuntimeError("boom")

    submit(SimpleNamespace(usage_logger=Broken()), ctx, rec())  # must not raise
    log_error_usage(SimpleNamespace(), ProviderError(500, "x", "y"))  # no state at all
    log_error_usage(fake_request(None, RecordingLogger()), ProviderError(500, "x", "y"))


def test_no_usage_logger_means_nothing_is_logged():
    ctx = UsageContext(key_id="k", requested_model="m", started=time.monotonic())
    submit(SimpleNamespace(), ctx, rec())
    assert ctx.logged is False

def test_route_decisions_are_recorded():
    ctx = UsageContext(key_id="k", requested_model="auto", started=time.monotonic())
    ctx.route_tier, ctx.route_rule = "cheap", "short-and-simple"
    record = build_record(ctx, status="ok", provider="groq", model="llama-3.1-8b-instant")
    assert (record.route_tier, record.route_rule) == ("cheap", "short-and-simple")
    assert record.as_row()[-2:] == ("cheap", "short-and-simple")
    plain = build_record(UsageContext(key_id="k", requested_model="m", started=time.monotonic()), status="ok")
    assert (plain.route_tier, plain.route_rule) == (None, None)


@pytest.mark.asyncio
async def test_the_routing_columns_are_added_to_an_existing_table():
    pool = FakePool()
    await ensure_schema(pool)
    schema = [sql for sql, _ in pool.executed][1]
    assert "ADD COLUMN IF NOT EXISTS route_tier TEXT" in schema
    assert "ADD COLUMN IF NOT EXISTS route_rule TEXT" in schema
