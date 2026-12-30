"""Usage logging: one row in Postgres per chat request.

Records are queued in memory and written by a background task in batches, so logging
never slows a response and never fails one:
- UsageLogger.log() never blocks and never raises (a full queue drops the record).
- Connectivity errors retry a batch. A data error (one bad record) is isolated by
  writing the batch record by record, so it cannot take its neighbours down. What still
  fails is counted and logged.
- Every record has a unique id and is inserted with ON CONFLICT DO NOTHING, so a retry
  cannot create duplicates.
- On shutdown the queue is flushed (with a timeout) before the connection pool closes.

Records contain no prompts or responses: only ids, model names, token counts, cost,
status and timing. Delivery is best effort (see docs/contracts.md).
"""

import asyncio
import logging
import math
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal

import asyncpg

from app.config import settings
from app.logging_setup import request_id_var
from app.pricing import calculate_cost
from app.providers.base import ProviderError
from app.tokens import resolve_usage

logger = logging.getLogger("gateway.usage")

SCHEMA_LOCK_ID = 7_351_001  # arbitrary; serializes concurrent CREATE TABLE at startup

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS usage_logs (
    id                UUID PRIMARY KEY,
    created_at        TIMESTAMPTZ NOT NULL,
    key_id            TEXT NOT NULL,
    request_id        TEXT,
    requested_model   TEXT NOT NULL,
    provider          TEXT,
    model             TEXT,
    status            TEXT NOT NULL CHECK (status IN ('ok', 'error', 'disconnected')),
    error_code        TEXT,
    streamed          BOOLEAN NOT NULL DEFAULT FALSE,
    fallbacks         INTEGER NOT NULL DEFAULT 0,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0,
    usage_source      TEXT CHECK (usage_source IN ('provider', 'estimated')),
    cost_usd          NUMERIC(20, 10),
    latency_ms        INTEGER,
    cache_hit         BOOLEAN NOT NULL DEFAULT FALSE,
    CONSTRAINT usage_logs_tokens_nonnegative CHECK (
        prompt_tokens >= 0 AND completion_tokens >= 0 AND total_tokens >= 0
    )
);
-- Old volumes may contain legacy rows. NOT VALID enforces the check on
-- new/updated rows without scanning or rejecting pre-existing records.
-- ensure_schema holds a transaction advisory lock during this upgrade.
DO $usage_constraints$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'usage_logs'::regclass
          AND conname = 'usage_logs_tokens_nonnegative'
    ) THEN
        ALTER TABLE usage_logs
        ADD CONSTRAINT usage_logs_tokens_nonnegative CHECK (
            prompt_tokens >= 0 AND completion_tokens >= 0 AND total_tokens >= 0
        ) NOT VALID;
    END IF;
END;
$usage_constraints$;
CREATE INDEX IF NOT EXISTS usage_logs_key_created_idx ON usage_logs (key_id, created_at);
CREATE INDEX IF NOT EXISTS usage_logs_created_idx ON usage_logs (created_at);
ALTER TABLE usage_logs ADD COLUMN IF NOT EXISTS route_tier TEXT;
ALTER TABLE usage_logs ADD COLUMN IF NOT EXISTS route_rule TEXT;
"""

INSERT_SQL = """
INSERT INTO usage_logs (
    id, created_at, key_id, request_id, requested_model, provider, model, status,
    error_code, streamed, fallbacks, prompt_tokens, completion_tokens, total_tokens,
    usage_source, cost_usd, latency_ms, cache_hit, route_tier, route_rule
) VALUES (
    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20
) ON CONFLICT (id) DO NOTHING
"""


async def ensure_schema(pool) -> None:
    """Create the table and indexes if they don't exist (safe to run from several instances)."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock($1)", SCHEMA_LOCK_ID)
            await conn.execute(SCHEMA_SQL)


# ---------- records ----------
@dataclass(frozen=True)
class UsageRecord:
    key_id: str
    requested_model: str
    status: str  # ok | error | disconnected
    provider: str | None = None
    model: str | None = None
    request_id: str | None = None
    error_code: str | None = None
    streamed: bool = False
    fallbacks: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    usage_source: str | None = None  # provider | estimated
    cost_usd: Decimal | None = None  # None = unknown price (never 0)
    latency_ms: int | None = None
    cache_hit: bool = False
    id: uuid.UUID = field(default_factory=uuid.uuid4)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    route_tier: str | None = None
    route_rule: str | None = None

    def __post_init__(self) -> None:
        # PostgreSQL stores these fields in signed 32-bit INTEGER columns.
        # Reject bools, fractional values, negatives and overflow at the boundary.
        for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= 2_147_483_647:
                raise ValueError(f"{name} must be an integer between 0 and 2147483647")

    def as_row(self) -> tuple:
        """Values in the order of INSERT_SQL's columns."""
        return (
            self.id,
            self.created_at,
            self.key_id,
            self.request_id,
            self.requested_model,
            self.provider,
            self.model,
            self.status,
            self.error_code,
            self.streamed,
            self.fallbacks,
            self.prompt_tokens,
            self.completion_tokens,
            self.total_tokens,
            self.usage_source,
            self.cost_usd,
            self.latency_ms,
            self.cache_hit,
            self.route_tier,
            self.route_rule,
        )


@dataclass
class UsageContext:
    """What the endpoint knows about a request, kept on request.state so the error
    handler and the stream hook can write the request's record."""

    key_id: str
    requested_model: str
    started: float  # time.monotonic() when the handler started (auth time is not included)
    request_id: str | None = None
    streamed: bool = False
    logged: bool = False  # exactly one record per request
    route_tier: str | None = None
    route_rule: str | None = None


def elapsed_ms(started: float) -> int:
    return max(0, int((time.monotonic() - started) * 1000))


def current_request_id() -> str | None:
    """The id RequestIDMiddleware gave this request (None outside a request)."""
    value = request_id_var.get()
    return None if value in (None, "", "-") else str(value)


def build_record(
    ctx: UsageContext,
    *,
    status: str,
    provider: str | None = None,
    model: str | None = None,
    fallbacks: int = 0,
    usage=None,  # a TokenUsage, or None when no tokens were counted
    cost: Decimal | None = None,
    error_code: str | None = None,
    cache_hit: bool = False,
) -> UsageRecord:
    return UsageRecord(
        key_id=ctx.key_id,
        requested_model=ctx.requested_model,
        status=status,
        provider=provider,
        model=model,
        request_id=ctx.request_id,
        error_code=error_code,
        streamed=ctx.streamed,
        fallbacks=fallbacks,
        prompt_tokens=usage.prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
        total_tokens=usage.total_tokens if usage else 0,
        usage_source=usage.source if usage else None,
        cost_usd=cost,
        latency_ms=elapsed_ms(ctx.started),
        cache_hit=cache_hit,
        route_tier=ctx.route_tier,
        route_rule=ctx.route_rule,
    )


# ---------- the background writer ----------
_STOP = object()


def _is_data_error(exc: BaseException | None) -> bool:
    """A problem with the record itself, which retrying cannot fix."""
    return isinstance(exc, (asyncpg.DataError, asyncpg.IntegrityConstraintViolationError))


class UsageLogger:
    def __init__(
        self,
        pool,
        *,
        queue_size: int = 10_000,
        batch_size: int = 100,
        flush_interval: float = 1.0,
        max_attempts: int = 3,
        retry_delay: float = 0.5,
        acquire_timeout: float = 5.0,
        sleep=asyncio.sleep,
    ):
        for name, value in (
            ("queue_size", queue_size),
            ("batch_size", batch_size),
            ("max_attempts", max_attempts),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name, value in (
            ("flush_interval", flush_interval),
            ("acquire_timeout", acquire_timeout),
            ("retry_delay", retry_delay),
        ):
            minimum_ok = value >= 0 if name == "retry_delay" else value > 0
            if not math.isfinite(value) or not minimum_ok:
                raise ValueError(f"{name} must be finite and within the allowed range")

        self._pool = pool
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=queue_size)
        self._batch_size = batch_size
        self._flush_interval = flush_interval
        self._max_attempts = max_attempts
        self._retry_delay = retry_delay
        self._acquire_timeout = acquire_timeout
        self._sleep = sleep
        self._task: asyncio.Task | None = None
        self._closing = False
        self._last_drop_warning = 0.0
        self.written = 0
        self.dropped = 0
        self.lost = 0

    # --- public API ---
    def log(self, record: UsageRecord) -> bool:
        """Queue a record. Never blocks, never raises. False if it was dropped."""
        if self._closing:
            self.dropped += 1
            return False
        try:
            self._queue.put_nowait(record)
        except asyncio.QueueFull:
            self.dropped += 1
            now = time.monotonic()
            if now - self._last_drop_warning > 10:
                self._last_drop_warning = now
                logger.warning("usage_log_queue_full dropped_total=%d", self.dropped)
            return False
        return True

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="usage-logger")

    async def stop(self, timeout: float = 10.0) -> None:
        """Flush what is queued (up to `timeout` seconds), then stop."""
        task, self._task = self._task, None
        if task is None:
            return
        self._closing = True
        try:
            await asyncio.wait_for(self._queue.put(_STOP), timeout)
            await asyncio.wait_for(task, timeout)
        except asyncio.TimeoutError:
            logger.error(
                "usage logging: shutdown timed out with about %d records unwritten",
                self._queue.qsize(),
            )
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        logger.info(
            "usage logging stopped written=%d dropped=%d lost=%d",
            self.written,
            self.dropped,
            self.lost,
        )

    # --- the writer ---
    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        stopping = False
        while not stopping:
            item = await self._queue.get()
            if item is _STOP:
                break
            batch = [item]
            deadline = loop.time() + self._flush_interval
            while len(batch) < self._batch_size:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), remaining)
                except asyncio.TimeoutError:
                    break
                if item is _STOP:
                    stopping = True
                    break
                batch.append(item)
            try:
                await self._write(batch)
            except Exception:  # belt and braces: the writer must never die
                self.lost += len(batch)
                logger.exception("usage_log_batch_failed records=%d", len(batch))

    async def _insert(self, records: list[UsageRecord]) -> None:
        rows = [r.as_row() for r in records]
        async with self._pool.acquire(timeout=self._acquire_timeout) as conn:
            async with conn.transaction():
                await conn.executemany(INSERT_SQL, rows)

    async def _write(self, batch: list[UsageRecord]) -> None:
        last_error: BaseException | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                await self._insert(batch)
                self.written += len(batch)
                return
            except Exception as exc:
                last_error = exc
                if _is_data_error(exc):
                    break  # retrying cannot fix bad data
                if attempt < self._max_attempts:
                    logger.warning(
                        "usage_log_write_retry records=%d attempt=%d/%d error=%s",
                        len(batch),
                        attempt,
                        self._max_attempts,
                        type(exc).__name__,
                    )
                    await self._sleep(self._retry_delay * attempt)

        if _is_data_error(last_error) and len(batch) > 1:
            logger.warning("usage_log_write_isolating records=%d", len(batch))
            for record in batch:
                try:
                    await self._insert([record])
                    self.written += 1
                except Exception as exc:
                    self.lost += 1
                    logger.error(
                        "usage_log_record_lost id=%s error=%s", record.id, type(exc).__name__
                    )
            return

        self.lost += len(batch)
        logger.error(
            "usage_log_write_failed records=%d attempts=%d error=%s",
            len(batch),
            self._max_attempts,
            type(last_error).__name__,
        )


async def start_usage_logging(app) -> None:
    """Create the table and start the writer. Usage logging is disabled, with an error
    in the log, if that is not possible: the gateway still serves requests."""
    app.state.usage_logger = None
    if not settings.usage_log_enabled:
        logger.info("usage logging disabled (USAGE_LOG_ENABLED=false)")
        return
    pool = getattr(app.state, "db_pool", None)
    if pool is None:
        logger.warning("usage logging disabled: no database pool")
        return
    try:
        await ensure_schema(pool)
    except Exception:
        logger.exception("usage logging disabled: could not prepare the usage_logs table")
        return
    usage_logger = UsageLogger(
        pool,
        queue_size=settings.usage_log_queue_size,
        batch_size=settings.usage_log_batch_size,
        flush_interval=settings.usage_log_flush_interval,
    )
    await usage_logger.start()
    app.state.usage_logger = usage_logger
    logger.info(
        "usage logging started batch_size=%d flush_interval=%.1fs queue_size=%d",
        settings.usage_log_batch_size,
        settings.usage_log_flush_interval,
        settings.usage_log_queue_size,
    )


async def stop_usage_logging(app) -> None:
    usage_logger = getattr(app.state, "usage_logger", None)
    app.state.usage_logger = None
    if usage_logger is not None:
        await usage_logger.stop()


# ---------- wiring helpers (none of these can raise into a request) ----------
def submit(app_state, ctx: UsageContext, record: UsageRecord) -> None:
    """Queue a record for this request. Never raises, never blocks."""
    try:
        usage_logger = getattr(app_state, "usage_logger", None)
        if usage_logger is None:
            return
        ctx.logged = True
        usage_logger.log(record)
    except Exception:
        logger.exception("usage logging failed")


def log_error_usage(request, exc: ProviderError) -> None:
    """Called by the ProviderError handler: record a request that ended in an error
    (unless a record was already written for it)."""
    try:
        ctx = getattr(request.state, "usage_ctx", None)
        if ctx is None or ctx.logged:
            return
        record = build_record(
            ctx, status="error", provider=exc.provider, error_code=exc.code
        )
        submit(request.app.state, ctx, record)
    except Exception:
        logger.exception("usage logging failed")


def make_stream_usage_hook(request, ctx: UsageContext, messages):
    """Build the callback that records a streamed request when its stream ends.

    `summary` is a streaming.StreamSummary: outcome (completed | error | disconnected),
    the text streamed, the provider's usage if it reported any, and an error code.
    """
    app_state = request.app.state
    ctx.streamed = True

    def hook(target, fallbacks: int, summary) -> Decimal | None:
        # Return the same price for Redis even if the usage writer is offline.
        cost = None
        try:
            if ctx.logged:
                return
            # If retained text was discarded, count the entire UTF-8 stream
            # using the byte heuristic. Reported provider usage still wins.
            completion_bytes = (
                summary.text_bytes
                if getattr(summary, "text_truncated", False)
                else None
            )
            usage = resolve_usage(
                summary.usage,
                messages,
                summary.text,
                completion_bytes=completion_bytes,
            )
            logger.info(
                "usage provider=%s model=%s prompt=%d completion=%d total=%d source=%s streamed=true",
                target.provider,
                target.model,
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
                usage.source,
            )
            prices = getattr(app_state, "prices", None)
            if prices is not None:
                priced = calculate_cost(prices, target.provider, target.model, usage)
                if priced.priced:
                    cost = priced.amount
            if getattr(app_state, "usage_logger", None) is None:
                return cost
            status = {"completed": "ok", "disconnected": "disconnected"}.get(
                summary.outcome, "error"
            )
            record = build_record(
                ctx,
                status=status,
                provider=target.provider,
                model=target.model,
                fallbacks=fallbacks,
                usage=usage,
                cost=cost,
                error_code=summary.error_code,
            )
            submit(app_state, ctx, record)
        except Exception:
            logger.exception("stream usage logging failed")
        return cost

    return hook
