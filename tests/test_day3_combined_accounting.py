"""Combined HTTP accounting: real gateway/Redis Lua and usage writer.

Redis is exercised using the project's fakeredis test dependency. PostgreSQL
is represented by an async pool double so writes/failures are deterministic.
The Docker smoke test separately verifies actual Redis and PostgreSQL services.
"""

import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import anyio
import fakeredis.aioredis
import httpx
import pytest
from redis.exceptions import ResponseError
from starlette.requests import ClientDisconnect

from app import main
from app.auth import require_api_key
from app.budget import BudgetTracker, FailOpenBudgetTracker
from app.config import settings
from app.pricing import PriceTable, load_prices
from app.provider_health import HealthTracker
from app.providers.base import ProviderError
from app.router import Target
from app.schemas import ChatCompletionChunk, ChatCompletionResponse, Usage
from app.usage_log import UsageLogger


PATH = "/v1/chat/completions"
BODY = {"model": "review-combined", "messages": [{"role": "user", "content": "hi"}]}
MODELS = ("gemini-3.6-flash", "openai/gpt-oss-20b")


class RecordingPool:
    """Minimal asyncpg pool/connection double for the real UsageLogger worker."""

    def __init__(self):
        self.rows = []
        self.fail = False
        self.attempts = 0

    @asynccontextmanager
    async def acquire(self, **kwargs):
        yield self

    @asynccontextmanager
    async def transaction(self):
        yield

    async def executemany(self, sql, rows):
        self.attempts += 1
        if self.fail:
            raise OSError("simulated PostgreSQL outage")
        self.rows.extend(rows)


def completion(model):
    return ChatCompletionResponse(
        id="chatcmpl-review", created=1, model=model,
        choices=[{
            "message": {"role": "assistant", "content": "Hello"},
            "finish_reason": "stop",
        }],
        usage=Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
    )


async def stream(req):
    yield ChatCompletionChunk(
        id="chatcmpl-review-stream", created=1, model=req.model,
        choices=[{"delta": {"content": "Hello"}}],
    )
    yield ChatCompletionChunk(
        id="chatcmpl-review-stream", created=1, model=req.model,
        choices=[{"delta": {}, "finish_reason": "stop"}],
        usage=Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
    )


@pytest.fixture
async def combined(monkeypatch):
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    def clock():
        return datetime(2026, 12, 19, 12, tzinfo=timezone.utc)

    tracker = FailOpenBudgetTracker(BudgetTracker(redis, clock=clock))
    key = SimpleNamespace(
        id=uuid4(),
        daily_budget_usd=Decimal("1"),
        monthly_budget_usd=Decimal("10"),
        rate_limit_per_min=100,
    )
    pool = RecordingPool()
    writer = UsageLogger(
        pool, batch_size=1, flush_interval=0.01, max_attempts=1
    )
    primary = SimpleNamespace(
        chat=AsyncMock(return_value=completion(MODELS[0])),
        stream=Mock(side_effect=stream),
    )
    secondary = SimpleNamespace(
        chat=AsyncMock(return_value=completion(MODELS[1])),
        stream=Mock(side_effect=stream),
    )
    targets = [
        Target(provider="gemini", model=MODELS[0]),
        Target(provider="groq", model=MODELS[1]),
    ]
    price_file = Path(main.__file__).with_name("model_prices.yaml")
    state = {
        "providers": {"gemini": primary, "groq": secondary},
        "router": SimpleNamespace(resolve=lambda model: targets),
        "health": HealthTracker(),
        "prices": load_prices({"gemini", "groq"}, path=price_file),
        "budget_tracker": tracker,
        "breaker_store": None,
        "rate_limiter": None,
        "usage_logger": writer,
    }
    for name, value in state.items():
        monkeypatch.setattr(main.app.state, name, value, raising=False)
    monkeypatch.setitem(main.app.dependency_overrides, require_api_key, lambda: key)
    monkeypatch.setattr(settings, "retry_max_retries", 0)

    await writer.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://test"
        ) as client:
            yield SimpleNamespace(
                client=client, tracker=tracker, key=key, pool=pool,
                writer=writer, primary=primary, secondary=secondary,
            )
    finally:
        await writer.stop()
        await redis.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [False, True])
async def test_success_and_fallback_settle_same_cost_in_both_paths(combined, fallback):
    if fallback:
        combined.primary.chat.side_effect = ProviderError(
            502, "provider_error", "simulated provider failure", True,
            provider="gemini",
        )
    response = await combined.client.post(PATH, json=BODY)
    assert response.status_code == 200, response.text
    cost = Decimal(response.headers["x-gateway-cost-usd"])
    assert await combined.tracker.spent(combined.key.id) == (cost, cost)

    await combined.writer.stop()
    (row,) = combined.pool.rows
    assert row[2] == str(combined.key.id)
    assert row[3] == response.headers["x-request-id"]
    assert row[4] == BODY["model"]
    assert row[5] == ("groq" if fallback else "gemini")
    assert row[6] == MODELS[int(fallback)]
    assert row[7] == "ok"
    assert row[10] == int(fallback)
    assert (row[11], row[12], row[13]) == (5, 2, 7)
    assert row[15] == cost
    assert combined.primary.chat.await_count == 1
    assert combined.secondary.chat.await_count == int(fallback)


@pytest.mark.asyncio
async def test_postgres_failure_does_not_undo_successful_budget_settlement(combined):
    combined.pool.fail = True
    response = await combined.client.post(PATH, json=BODY)
    assert response.status_code == 200, response.text
    cost = Decimal(response.headers["x-gateway-cost-usd"])
    assert await combined.tracker.spent(combined.key.id) == (cost, cost)
    await combined.writer.stop()
    assert combined.pool.attempts == 1
    assert combined.pool.rows == []
    assert combined.writer.lost == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_budget_rejection_never_calls_provider_or_creates_usage_row(combined, streamed):
    await combined.tracker.record(combined.key.id, Decimal("1"))
    response = await combined.client.post(PATH, json={**BODY, "stream": streamed})
    assert response.status_code == 402
    assert response.json()["error"]["code"] == "budget_exceeded"
    await combined.writer.stop()
    assert combined.pool.rows == []
    assert await combined.tracker.spent(combined.key.id) == (Decimal("1"),) * 2
    for provider in (combined.primary, combined.secondary):
        provider.chat.assert_not_called()
        provider.stream.assert_not_called()


@pytest.mark.asyncio
async def test_successful_stream_logs_and_settles_same_cost(combined):
    response = await combined.client.post(PATH, json={**BODY, "stream": True})
    assert response.status_code == 200, response.text
    assert response.text.endswith("data: [DONE]\n\n")
    assert "x-gateway-cost-usd" not in response.headers
    await combined.writer.stop()
    (row,) = combined.pool.rows
    assert row[3] == response.headers["x-request-id"]
    assert row[5:8] == ("gemini", MODELS[0], "ok")
    assert row[9] is True
    assert row[11:14] == (5, 2, 7)
    assert row[14] == "provider"
    assert row[15] > Decimal("0")
    assert await combined.tracker.spent(combined.key.id) == (row[15],) * 2
    combined.primary.stream.assert_called_once()
    combined.secondary.stream.assert_not_called()


async def test_unpriced_stream_skips_settlement(combined, monkeypatch):
    monkeypatch.setattr(main.app.state, "prices", PriceTable({}))
    record = AsyncMock()
    monkeypatch.setattr(combined.tracker, "record", record)
    response = await combined.client.post(PATH, json={**BODY, "stream": True})
    assert response.status_code == 200 and response.text.endswith("data: [DONE]\n\n")
    record.assert_not_called()
    await combined.writer.stop()
    (row,) = combined.pool.rows
    assert row[15] is None


@pytest.mark.parametrize("streamed", [False, True])
async def test_settlement_failure_keeps_response_and_usage(combined, monkeypatch, streamed):
    record = AsyncMock(side_effect=ConnectionError("lost reply"))
    monkeypatch.setattr(combined.tracker, "record", record)
    response = await combined.client.post(PATH, json={**BODY, "stream": streamed})
    assert response.status_code == 200
    if streamed:
        assert response.text.endswith("data: [DONE]\n\n")
    await combined.writer.stop()
    (row,) = combined.pool.rows
    assert row[15] > 0
    record.assert_awaited_once_with(combined.key.id, row[15])


@pytest.mark.parametrize("outcome", ["error", "disconnected", "unstarted"])
async def test_partial_stream_settles_logged_cost_once(combined, monkeypatch, outcome):
    async def partial(req):
        yield ChatCompletionChunk(
            id="partial", created=1, model=req.model,
            choices=[{"delta": {"content": "Partial"}}],
        )
        raise ProviderError(502, "stream_truncated", "failed", False, provider="gemini")

    combined.primary.stream = Mock(side_effect=partial)
    if outcome != "error":
        async def disconnect(self, scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            if outcome == "disconnected":
                await anext(self.body_iterator)
            await send({"type": "http.response.body", "body": b""})

        monkeypatch.setattr("starlette.responses.StreamingResponse.__call__", disconnect)
    response = await combined.client.post(PATH, json={**BODY, "stream": True})
    assert response.status_code == 200
    if outcome == "error":
        assert "stream_truncated" in response.text and "[DONE]" not in response.text
    await combined.writer.stop()
    (row,) = combined.pool.rows
    assert row[7] == ("error" if outcome == "error" else "disconnected")
    assert row[14] == "estimated" and row[15] > 0
    assert await combined.tracker.spent(combined.key.id) == (row[15],) * 2


@pytest.mark.parametrize("streamed", [False, True])
async def test_incomplete_usage_prices_same_estimate(combined, streamed):
    partial = Usage(total_tokens=100)
    if streamed:
        async def incomplete(req):
            async for chunk in stream(req):
                yield chunk.model_copy(update={"usage": partial})

        combined.primary.stream.side_effect = incomplete
    else:
        combined.primary.chat.side_effect = lambda req: completion(req.model).model_copy(
            update={"usage": partial}
        )
    response = await combined.client.post(PATH, json={**BODY, "stream": streamed})
    assert response.status_code == 200
    await combined.writer.stop()
    (row,) = combined.pool.rows
    assert row[14] == "estimated" and row[11] > 0 and row[12] > 0
    assert row[15] > 0
    assert await combined.tracker.spent(combined.key.id) == (row[15],) * 2


async def test_production_stream_exhausts_budget_after_fallback(combined):
    combined.primary.stream.side_effect = ProviderError(
        502, "provider_error", "unavailable", True, provider="gemini"
    )
    # Groq: five input tokens at 0.17 and two output tokens at 0.36 per million.
    cost = Decimal("0.0000015700")
    combined.key.daily_budget_usd = Decimal("0.0001")
    await combined.tracker.record(combined.key.id, combined.key.daily_budget_usd - cost)
    body = {**BODY, "stream": True}
    first = await combined.client.post(PATH, json=body)
    assert first.status_code == 200 and first.text.endswith("data: [DONE]\n\n")
    assert await combined.tracker.spent(combined.key.id) == (combined.key.daily_budget_usd,) * 2
    blocked = await combined.client.post(PATH, json=body)
    assert blocked.status_code == 402
    assert blocked.json()["error"]["budget"] == "daily"
    combined.primary.stream.assert_called_once()
    combined.secondary.stream.assert_called_once()
    await combined.writer.stop()
    (row,) = combined.pool.rows
    assert row[5:7] == ("groq", MODELS[1]) and row[15] == cost


@pytest.mark.parametrize("failure,category", [
    (TypeError, "unexpected"), (ResponseError, "unexpected"), (ConnectionError, "infrastructure"),
])
@pytest.mark.parametrize("streamed", [False, True])
async def test_safe_settlement_diagnostics(combined, monkeypatch, caplog, failure, category, streamed):
    record = AsyncMock(side_effect=failure("sensitive-exception-marker"))
    monkeypatch.setattr(combined.tracker, "record", record)
    response = await combined.client.post(PATH, json={**BODY, "stream": streamed})
    assert response.status_code == 200
    record.assert_awaited_once()
    (entry,) = [r for r in caplog.records if r.name == "gateway.budget" and r.levelname == "ERROR"]
    assert entry.failure_category == category and entry.error_type == failure.__name__
    assert entry.request_id == response.headers["x-request-id"]
    assert entry.streamed is streamed and not entry.retry_attempted and not entry.settlement_confirmed
    assert "sensitive-exception-marker" not in str(vars(entry)) and not entry.exc_info
    await combined.writer.stop()
    assert len(combined.pool.rows) == 1


@pytest.mark.parametrize("writer", ["offline", "failed"])
async def test_stream_writer_failure_does_not_prevent_spend(combined, monkeypatch, writer):
    if writer == "offline":
        monkeypatch.setattr(main.app.state, "usage_logger", None)
    else:
        combined.pool.fail = True
    response = await combined.client.post(PATH, json={**BODY, "stream": True})
    assert response.status_code == 200
    await combined.writer.stop()
    assert combined.pool.rows == [] and combined.pool.attempts == int(writer == "failed")
    daily, monthly = await combined.tracker.spent(combined.key.id)
    assert daily == monthly > 0


@pytest.mark.parametrize("stage", ["headers", "body", "cancel_send", "disconnect", "settlement"])
async def test_real_asgi_stream_cleanup(combined, monkeypatch, stage):
    closed = []
    started = anyio.Event()

    async def tracked(req):
        try:
            async for chunk in stream(req):
                yield chunk
        finally:
            closed.append(True)

    combined.primary.stream.side_effect = tracked
    original = combined.tracker.record

    async def settle(key, cost):
        assert closed == [True]
        if stage == "settlement":
            outer.cancel()
            await anyio.sleep(0)
        return await original(key, cost)

    record = AsyncMock(side_effect=settle)
    monkeypatch.setattr(combined.tracker, "record", record)
    scope = {
        "type": "http", "method": "POST", "path": PATH, "query_string": b"",
        "asgi": {"version": "3.0", "spec_version": "2.3" if stage == "disconnect" else "2.4"},
        "headers": [(b"content-type", b"application/json")], "http_version": "1.1",
    }
    body = json.dumps({**BODY, "stream": True}).encode()

    async def receive():
        nonlocal body
        if body:
            data, body = body, b""
            return {"type": "http.request", "body": data}
        await started.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            assert message["status"] == 200
            if stage == "headers":
                raise OSError("disconnected")
        else:
            if stage != "settlement":
                assert not started.is_set()
            started.set()
            if stage == "body":
                raise OSError("disconnected")
            if stage == "cancel_send":
                outer.cancel()
                await anyio.sleep(0)
            if stage == "disconnect":
                await anyio.sleep_forever()

    with anyio.fail_after(5), anyio.CancelScope() as outer:
        if stage in ("headers", "body"):
            with pytest.raises(ClientDisconnect):
                await main.app(scope, receive, send)
        else:
            await main.app(scope, receive, send)
    assert outer.cancel_called == (stage in ("cancel_send", "settlement"))
    assert closed == [True]
    await combined.writer.stop()
    (row,) = combined.pool.rows
    assert row[7] == ("ok" if stage == "settlement" else "disconnected")
    assert row[15] > 0
    record.assert_awaited_once_with(combined.key.id, row[15])
    assert await combined.tracker.spent(combined.key.id) == (row[15],) * 2


async def test_stream_settlement_deadline_does_not_replay(combined, monkeypatch, caplog):
    from app import streaming

    assert streaming.SETTLEMENT_TIMEOUT_S == 2.0
    monkeypatch.setattr(streaming, "SETTLEMENT_TIMEOUT_S", 0.05)
    original = combined.tracker.record
    finished = anyio.Event()

    async def lost_reply(key, amount):
        await original(key, amount)
        try:
            await anyio.sleep(2)
        finally:
            finished.set()

    record = AsyncMock(side_effect=lost_reply)
    monkeypatch.setattr(combined.tracker, "record", record)
    start = anyio.current_time()
    response = await combined.client.post(PATH, json={**BODY, "stream": True})
    assert response.status_code == 200 and response.text.endswith("data: [DONE]\n\n")
    assert finished.is_set() and anyio.current_time() - start < 1
    assert any(getattr(r, "failure_category", None) == "timeout" for r in caplog.records)
    await combined.writer.stop()
    (row,) = combined.pool.rows
    record.assert_awaited_once_with(combined.key.id, row[15])
    assert await combined.tracker.spent(combined.key.id) == (row[15],) * 2
