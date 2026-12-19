"""Combined HTTP accounting: real gateway/Redis Lua and usage writer.

Redis is exercised using the project's fakeredis test dependency. PostgreSQL
is represented by an async pool double so writes/failures are deterministic.
The Docker smoke test separately verifies actual Redis and PostgreSQL services.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import fakeredis.aioredis
import httpx
import pytest

from app import main
from app.auth import require_api_key
from app.budget import BudgetTracker, FailOpenBudgetTracker
from app.config import settings
from app.pricing import load_prices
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
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "budget_exceeded"
    await combined.writer.stop()
    assert combined.pool.rows == []
    assert await combined.tracker.spent(combined.key.id) == (Decimal("1"),) * 2
    for provider in (combined.primary, combined.secondary):
        provider.chat.assert_not_called()
        provider.stream.assert_not_called()


@pytest.mark.asyncio
async def test_successful_stream_logs_usage_without_new_redis_settlement(combined):
    response = await combined.client.post(PATH, json={**BODY, "stream": True})
    assert response.status_code == 200, response.text
    assert response.text.endswith("data: [DONE]\n\n")
    assert "x-gateway-cost-usd" not in response.headers
    assert await combined.tracker.spent(combined.key.id) == (Decimal("0"),) * 2
    await combined.writer.stop()
    (row,) = combined.pool.rows
    assert row[3] == response.headers["x-request-id"]
    assert row[5:8] == ("gemini", MODELS[0], "ok")
    assert row[9] is True
    assert row[11:14] == (5, 2, 7)
    assert row[14] == "provider"
    assert row[15] > Decimal("0")
    combined.primary.stream.assert_called_once()
    combined.secondary.stream.assert_not_called()
