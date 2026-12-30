"""Chat budget checks and settlement with isolated dependencies."""
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, Mock

import fakeredis.aioredis
import httpx
import pytest
from redis import exceptions as redis_errors
from redis.asyncio import Redis
from starlette.datastructures import State

from app import main, pricing
from app.routing import build_routing
from app.budget import BudgetTracker
from app.pricing import PriceTable
from app.providers.base import ProviderError
from app.router import build_router
from app.schemas import ChatCompletionChunk, ChatCompletionResponse, Usage
from app.security import hash_api_key

PATH = "/v1/chat/completions"
BODY = {"model": "chain", "messages": [{"role": "user", "content": "hi"}]}
PROVIDERS = {"gemini", "groq"}


@pytest.fixture
async def gateway(monkeypatch, fake_pool, valid_key, auth_headers, request):
    @asynccontextmanager
    async def db(app):
        app.state.db_pool = fake_pool
        yield

    row = fake_pool.rows[hash_api_key(valid_key)]
    server = fakeredis.FakeServer()
    redis = fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)
    primary, secondary = AsyncMock(), AsyncMock()
    reply = ChatCompletionResponse(
        id="reply", created=1, model="test", choices=[],
        usage=Usage(prompt_tokens=2, completion_tokens=1, total_tokens=3),
    )
    primary.chat.return_value = secondary.chat.return_value = reply
    router = build_router({
        "models": {"gemini-3.6-flash": "gemini", "openai/gpt-oss-20b": "groq"},
        "groups": {"chain": [
            {"provider": "gemini", "model": "gemini-3.6-flash"},
            {"provider": "groq", "model": "openai/gpt-oss-20b"},
        ]},
    }, PROVIDERS)
    monkeypatch.setattr(main.app, "state", State({"health": main.HealthTracker()}))
    monkeypatch.setattr(main, "db_lifespan", db)
    monkeypatch.setattr(main, "Redis", Mock(from_url=Mock(return_value=redis)))
    monkeypatch.setattr(main, "GroqProvider", lambda: secondary)
    monkeypatch.setattr(main, "GeminiProvider", lambda: primary)
    monkeypatch.setattr(main, "load_router", lambda _: router)
    monkeypatch.setattr(main, "load_routing", lambda router: build_routing({}, router))
    monkeypatch.setattr(main.settings, "redis_url", "redis://fake")
    monkeypatch.setattr(main.settings, "budget_fail_open", getattr(request, "param", True))
    monkeypatch.setattr(main.settings, "retry_max_retries", 1)
    now = datetime(2026, 12, 30, 12, tzinfo=timezone.utc)
    monkeypatch.setattr(pricing, "_utc_today", lambda: date(2026, 12, 30))
    monkeypatch.setattr(main.settings, "prices_path", "")
    monkeypatch.setattr(main, "BudgetTracker", lambda client: BudgetTracker(client, lambda: now))
    async with main.lifespan(main.app):
        tracker = main.app.state.budget_tracker
        tracker.record = AsyncMock(wraps=tracker.record)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://gateway", headers=auth_headers
        ) as client:
            yield client, row, tracker, primary, secondary, server
    assert main.app.state.budget_tracker is None


@pytest.mark.parametrize("period,wait", [("daily", "43200"), ("monthly", "129600")])
async def test_exhaustion_prevents_provider_calls(gateway, period, wait):
    client, row, tracker, primary, secondary, _ = gateway
    row[f"{period}_budget_usd"] = Decimal("0")
    response = await client.post(PATH, json=BODY)
    assert response.status_code == 402
    assert response.headers["retry-after"] == wait
    assert response.json()["error"]["code"] == "budget_exceeded"
    primary.chat.assert_not_called()
    secondary.chat.assert_not_called()
    tracker.record.assert_not_called()


@pytest.mark.parametrize("fallback", [True, False])
async def test_settle_only_final_response_after_retry(gateway, fallback):
    client, row, tracker, primary, secondary, _ = gateway
    error = ProviderError(503, "busy", "busy", True, "gemini")
    primary.chat.side_effect = [error, error if fallback else primary.chat.return_value]
    response = await client.post(PATH, json=BODY)
    assert response.status_code == 200
    assert primary.chat.await_count == 2
    assert secondary.chat.await_count == int(fallback)
    assert response.headers["x-gateway-usage-source"] == "provider"
    # Two prompt tokens and one output token at the December fixture date.
    provider, model, amount = (
        ("groq", "openai/gpt-oss-20b", Decimal("0.0000007000")) if fallback
        else ("gemini", "gemini-3.6-flash", Decimal("0.0000052500"))
    )
    assert response.headers["x-gateway-provider"] == provider
    assert response.headers["x-gateway-model"] == model
    assert response.headers["x-gateway-fallbacks"] == str(int(fallback))
    assert Decimal(response.headers["x-gateway-cost-usd"]) == amount
    tracker.record.assert_awaited_once_with(row["id"], amount)
    assert await tracker.spent(row["id"]) == (amount, amount)


async def test_first_success_exhausts_monthly_budget(gateway):
    client, row, tracker, primary, _, _ = gateway
    row["monthly_budget_usd"] = Decimal("0.0001")
    primary.chat.return_value.usage = Usage(prompt_tokens=1000, completion_tokens=0, total_tokens=1000)
    assert (await client.post(PATH, json=BODY)).status_code == 200
    blocked = await client.post(PATH, json=BODY)
    assert blocked.status_code == 402
    assert blocked.headers["retry-after"] == "129600"
    primary.chat.assert_awaited_once()
    tracker.record.assert_awaited_once()


async def test_authentication_precedes_budget_check(gateway, monkeypatch):
    client, _, tracker, primary, _, _ = gateway
    check = AsyncMock(wraps=tracker.check)
    monkeypatch.setattr(tracker, "check", check)
    response = await client.post(PATH, json=BODY, headers={"Authorization": "Bearer invalid"})
    assert response.status_code == 401
    check.assert_not_called()
    primary.chat.assert_not_called()
    tracker.record.assert_not_called()


async def test_failed_provider_is_not_recorded(gateway):
    client, _, tracker, primary, _, _ = gateway
    primary.chat.side_effect = ProviderError(400, "bad_request", "invalid request")
    assert (await client.post(PATH, json=BODY)).status_code == 400
    tracker.record.assert_not_called()


async def test_unpriced_result_is_not_recorded(gateway):
    client, _, tracker, *_ = gateway
    main.app.state.prices = PriceTable({})
    response = await client.post(PATH, json=BODY)
    assert response.status_code == 200
    assert "x-gateway-cost-usd" not in response.headers
    tracker.record.assert_not_called()


@pytest.mark.parametrize("gateway", [True, False], indirect=True)
async def test_budget_outage(gateway):
    client, row, tracker, primary, _, server = gateway
    row["daily_budget_usd"] = Decimal("1")
    server.connected = False
    try:
        response = await client.post(PATH, json=BODY)
    finally:
        server.connected = True
    if main.settings.budget_fail_open:
        assert response.status_code == 200
        tracker.record.assert_awaited_once()
    else:
        assert response.status_code == 503
        assert response.headers["retry-after"] == "5"
        assert response.json()["error"]["code"] == "budget_unavailable"
        primary.chat.assert_not_called()
        tracker.record.assert_not_called()


async def test_strict_requires_redis_before_startup(monkeypatch):
    monkeypatch.setattr(main.settings, "redis_url", "")
    monkeypatch.setattr(main.settings, "budget_fail_open", False)
    db = Mock()
    monkeypatch.setattr(main, "db_lifespan", db)
    with pytest.raises(ValueError, match="REDIS_URL"):
        async with main.lifespan(main.FastAPI()):
            pytest.fail("unexpected startup")
    db.assert_not_called()


@pytest.mark.parametrize("gateway", [False], indirect=True)
async def test_strict_unlimited_outage_still_attempts_record(gateway, monkeypatch):
    client, _, tracker, _, _, server = gateway
    check = AsyncMock()
    monkeypatch.setattr(tracker, "check", check)
    server.connected = False
    try:
        response = await client.post(PATH, json=BODY)
    finally:
        server.connected = True
    assert response.status_code == 200
    check.assert_not_called()
    tracker.record.assert_awaited_once()


@pytest.mark.parametrize("gateway", [False], indirect=True)
@pytest.mark.parametrize("applied", [True, False])
async def test_settlement_failure_keeps_response_without_replay(gateway, monkeypatch, caplog, applied):
    client, row, tracker, primary, _, _ = gateway
    row["daily_budget_usd"] = Decimal("1")
    inner = tracker._inner
    record = inner.record

    async def fail_settlement(key, amount):
        if applied:
            await record(key, amount)
            raise redis_errors.TimeoutError("reply lost")
        raise redis_errors.ReadOnlyError("write refused")

    write = AsyncMock(side_effect=fail_settlement)
    monkeypatch.setattr(inner, "record", write)
    response = await client.post(PATH, json=BODY)
    assert response.status_code == 200
    primary.chat.assert_awaited_once()
    write.assert_awaited_once()
    amount = Decimal(response.headers["x-gateway-cost-usd"]) if applied else Decimal(0)
    assert await tracker.spent(row["id"]) == (amount, amount)
    assert any(r.levelname == "ERROR" and "settlement unconfirmed" in r.getMessage()
               for r in caplog.records)


@pytest.mark.parametrize("gateway", [True, False], indirect=True)
@pytest.mark.parametrize("period,index", [("daily", 0), ("monthly", 1)])
@pytest.mark.parametrize("stream", [False, True])
async def test_invalid_counter_blocks_chat(gateway, period, index, stream):
    client, row, tracker, primary, secondary, _ = gateway
    row[f"{period}_budget_usd"] = Decimal("1")
    inner = tracker._inner
    keys = inner._keys(row["id"], inner._clock())
    await inner._r.set(keys[index], "corrupt")
    response = await client.post(PATH, json={**BODY, "stream": stream})
    assert response.status_code == 503
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers["retry-after"] == "5"
    assert response.json() == {"error": {
        "message": "Budget service is temporarily unavailable.",
        "type": "server_error", "code": "budget_unavailable",
    }}
    for provider in (primary, secondary):
        provider.chat.assert_not_called()
        provider.stream.assert_not_called()
    tracker.record.assert_not_called()
    assert await inner._r.get(keys[index]) == "corrupt"
    assert not await inner._r.exists(keys[1 - index])


@pytest.mark.parametrize("period,wait", [("daily", "43200"), ("monthly", "129600")])
async def test_exhausted_budget_blocks_stream(gateway, period, wait):
    client, row, tracker, primary, secondary, _ = gateway
    row[f"{period}_budget_usd"] = Decimal("1")
    await tracker._inner.record(row["id"], Decimal("1"))
    response = await client.post(PATH, json={**BODY, "stream": True})
    assert response.status_code == 402
    assert response.json()["error"]["code"] == "budget_exceeded"
    assert response.headers["retry-after"] == wait
    primary.stream.assert_not_called()
    secondary.stream.assert_not_called()
    tracker.record.assert_not_called()


@pytest.mark.parametrize("gateway,outage", [(True, False), (True, True), (False, True)],
                         indirect=["gateway"])
async def test_stream_budget_availability(gateway, outage):
    client, row, tracker, primary, secondary, server = gateway
    row["daily_budget_usd"] = Decimal("1")
    await tracker._inner.record(row["id"], Decimal("0.25"))

    async def chunks(req):
        yield ChatCompletionChunk(id="stream", created=1, model=req.model, choices=[
            {"delta": {"content": "hello"}, "finish_reason": "stop"}
        ])

    primary.stream = Mock(side_effect=chunks)
    server.connected = not outage
    try:
        response = await client.post(PATH, json={**BODY, "stream": True})
    finally:
        server.connected = True
    if outage and not main.settings.budget_fail_open:
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "budget_unavailable"
        assert response.headers["retry-after"] == "5"
        primary.stream.assert_not_called()
        tracker.record.assert_not_called()
        expected = Decimal("0.25")
    else:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert "hello" in response.text and response.text.endswith("data: [DONE]\n\n")
        primary.stream.assert_called_once()
        tracker.record.assert_awaited_once()
        amount = tracker.record.await_args.args[1]
        assert amount > 0
        expected = Decimal("0.25") + (0 if outage else amount)
    secondary.stream.assert_not_called()
    assert await tracker.spent(row["id"]) == (expected,) * 2


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("daily,monthly,wait", [
    (0, None, 43200), (None, 0, 129600), (0, 0, 43200), (1, 0, 129600),
])
async def test_zero_limit_precedes_fail_open(gateway, monkeypatch, daily, monthly, wait, stream):
    client, row, tracker, primary, secondary, server = gateway
    row.update(daily_budget_usd=daily, monthly_budget_usd=monthly)
    read = AsyncMock(side_effect=AssertionError("unexpected Redis access"))
    monkeypatch.setattr(tracker._inner, "_counters", read)
    server.connected = False
    try:
        response = await client.post(PATH, json={**BODY, "stream": stream})
    finally:
        server.connected = True
    assert response.status_code == 402
    assert response.json()["error"]["code"] == "budget_exceeded"
    assert int(response.headers["retry-after"]) == wait
    read.assert_not_called()
    primary.stream.assert_not_called()
    secondary.stream.assert_not_called()
    primary.chat.assert_not_called()
    secondary.chat.assert_not_called()
    tracker.record.assert_not_called()


async def test_zero_limit_without_redis(gateway, monkeypatch):
    client, row, _, primary, *_ = gateway
    monkeypatch.setattr(main.app.state, "budget_tracker", None)
    row["monthly_budget_usd"] = Decimal(0)
    response = await client.post(PATH, json=BODY)
    assert response.status_code == 402
    assert int(response.headers["retry-after"]) > 0
    primary.chat.assert_not_called()


@pytest.mark.parametrize("failure", [
    redis_errors.ResponseError("MISCONF Redis is configured to save RDB snapshots"),
    redis_errors.ResponseError("NOREPLICAS Not enough good replicas to write."),
    redis_errors.ResponseError("The user executing the script can't run this command or subcommand"),
    redis_errors.ResponseError("The user executing the script can't execute this command"),
    redis_errors.ResponseError("The user executing the script has no permissions to run SET"),
    redis_errors.ResponseError(
        "ACL failure in script: User default has no permissions to run the 'set' command "
        "script: 1a7da68fc8c82749ec71e3f2d0a033e475dfb5f2, on @user_script:31."
    ),
    redis_errors.NoPermissionError("EVAL denied"),
    redis_errors.TimeoutError("reply lost"),
    redis_errors.ConnectionError("disconnected"),
    redis_errors.ReadOnlyError("read only"),
])
async def test_settlement_redis_failure_sends_once(gateway, monkeypatch, caplog, failure):
    client, _, tracker, primary, *_ = gateway
    # Real URL parsing and retry policy with in-memory transport doubles only.
    redis = Redis.from_url("redis://localhost?retry_on_timeout=true")
    pool = redis.connection_pool
    conn = pool.make_connection()
    assert redis_errors.TimeoutError in conn.retry_on_error
    send = AsyncMock()
    release = AsyncMock()
    monkeypatch.setattr(conn, "send_command", send)
    monkeypatch.setattr(conn, "read_response", AsyncMock(side_effect=failure))
    monkeypatch.setattr(pool, "get_connection", AsyncMock(return_value=conn))
    monkeypatch.setattr(pool, "release", release)
    monkeypatch.setattr(tracker._inner, "_r", redis)
    response = await client.post(PATH, json=BODY)
    assert response.status_code == 200
    assert response.json()["id"] == "reply"
    assert response.headers["x-gateway-cost-usd"]
    primary.chat.assert_awaited_once()
    tracker.record.assert_awaited_once()
    send.assert_awaited_once()
    assert send.await_args.args[0] == "EVAL"
    release.assert_awaited_once_with(conn)
    assert redis_errors.TimeoutError in conn.retry_on_error
    assert any(r.levelname == "ERROR" and "settlement unconfirmed" in r.getMessage()
               for r in caplog.records)
    if str(failure).startswith(("ACL failure in script:", "The user executing the script")):
        assert any(r.levelname == "ERROR" and r.getMessage() ==
                   "Budget settlement unconfirmed after provider success; no retry (script permission denied)"
                   for r in caplog.records)


async def test_unexpected_lua_error_propagates_after_release(gateway, monkeypatch, caplog):
    _, row, tracker, *_ = gateway
    pool = tracker._inner._r.connection_pool
    conn = AsyncMock()
    failure = redis_errors.ResponseError(
        "Lua redis lib command arguments must be strings or integers script: @user_script:31."
    )
    conn.read_response.side_effect = failure
    release = AsyncMock()
    monkeypatch.setattr(pool, "get_connection", AsyncMock(return_value=conn))
    monkeypatch.setattr(pool, "release", release)
    with pytest.raises(redis_errors.ResponseError) as raised:
        await tracker.record(row["id"], Decimal("0.01"))
    assert raised.value is failure
    conn.send_command.assert_awaited_once()
    release.assert_awaited_once_with(conn)
    assert "settlement unconfirmed" not in caplog.text
