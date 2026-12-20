"""Budget enforcement through HTTP: 402s, headers, recording, streaming, failure policy."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import UUID

import fakeredis.aioredis
import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.responses import StreamingResponse

from app.auth import ApiKey
from app.budget import BudgetTracker, FailOpenBudgetTracker
from app.budget_deps import record_spend, require_budgeted_key
from app.errors import register_error_handlers
from app.middleware import RequestIDMiddleware
from app.ratelimit import TokenBucketLimiter
from app.ratelimit_middleware import RateLimitHeadersMiddleware
from app.security import generate_api_key, hash_api_key

D = Decimal
KEY = str(UUID(int=1))


class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


def make_key(pool, key_id=KEY, daily=None, monthly=None, limit=1000):
    raw = generate_api_key()
    pool.add_key(raw, name=f"key-{key_id}", rate_limit_per_min=limit)
    row = pool.rows[hash_api_key(raw)]
    row.update(id=key_id, daily_budget_usd=daily, monthly_budget_usd=monthly)
    return {"Authorization": f"Bearer {raw}"}


class BrokenInner:
    async def check(self, *a, **k):
        raise ConnectionError("redis down")

    record = check


def build_app(fake_pool, clock=None, tracker="real", fail_open=True):
    app = FastAPI()
    app.add_middleware(RateLimitHeadersMiddleware)
    app.add_middleware(RequestIDMiddleware)
    register_error_handlers(app)
    app.state.db_pool = fake_pool
    redis = fakeredis.aioredis.FakeRedis(server=fakeredis.FakeServer(), decode_responses=True)
    app.state.rate_limiter = TokenBucketLimiter(redis)
    app.state.real_tracker = BudgetTracker(redis, clock=clock or Clock())
    if tracker == "real":
        app.state.budget_tracker = FailOpenBudgetTracker(app.state.real_tracker, fail_open=fail_open)
    elif tracker == "broken":
        app.state.budget_tracker = FailOpenBudgetTracker(BrokenInner(), fail_open=fail_open)

    @app.post("/chat")
    async def chat(request: Request, key: ApiKey = Depends(require_budgeted_key)):
        cost = D(request.headers.get("x-test-cost", "0.01"))
        await record_spend(request, key, cost)             # pretend the provider call just finished
        return {"ok": True}

    @app.post("/chat-stream")
    async def chat_stream(request: Request, key: ApiKey = Depends(require_budgeted_key)):
        cost = D(request.headers.get("x-test-cost", "0.01"))

        async def gen():
            try:
                yield "data: hello\n\n"
                yield "data: [DONE]\n\n"
            finally:
                await record_spend(request, key, cost)     # recorded when the stream is over

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def client_for(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw")


def cost_header(amount):
    return {"X-Test-Cost": str(amount)}


async def test_under_budget_is_allowed_with_remaining_headers(fake_pool):
    headers = make_key(fake_pool, daily=D("1.00"), monthly=D("10.00"))
    async with client_for(build_app(fake_pool)) as c:
        r1 = await c.post("/chat", headers={**headers, **cost_header("0.25")})
        r2 = await c.post("/chat", headers=headers)
    assert r1.status_code == 200
    assert r1.headers["x-budget-daily-remaining"] == "1.000000"              # as of the start of that request
    assert r2.headers["x-budget-daily-remaining"] == "0.750000"
    assert r2.headers["x-budget-monthly-remaining"] == "9.750000"


async def test_exhausted_daily_budget_returns_402_with_reset_info(fake_pool):
    headers = make_key(fake_pool, daily=D("0.50"))
    async with client_for(build_app(fake_pool)) as c:
        await c.post("/chat", headers={**headers, **cost_header("0.50")})
        r = await c.post("/chat", headers=headers)
    assert r.status_code == 402
    err = r.json()["error"]
    assert err["type"] == "budget_error" and err["code"] == "budget_exceeded"
    assert err["budget"] == "daily"
    assert err["reset_at"] == "2026-12-18T00:00:00+00:00"
    assert err["retry_after_s"] > 0
    assert r.headers["x-budget-reset"] == err["reset_at"]
    assert "x-request-id" in r.headers
    assert r.headers["x-budget-daily-remaining"] == "0.000000"


async def test_exhausted_monthly_budget_returns_402(fake_pool):
    headers = make_key(fake_pool, daily=D("100"), monthly=D("1.00"))
    async with client_for(build_app(fake_pool)) as c:
        await c.post("/chat", headers={**headers, **cost_header("1.00")})
        r = await c.post("/chat", headers=headers)
    assert r.status_code == 402
    assert r.json()["error"]["budget"] == "monthly"
    assert r.json()["error"]["reset_at"] == "2027-01-01T00:00:00+00:00"


async def test_budget_resets_the_next_day(fake_pool):
    clock = Clock()
    headers = make_key(fake_pool, daily=D("0.50"), monthly=D("100"))
    async with client_for(build_app(fake_pool, clock=clock)) as c:
        await c.post("/chat", headers={**headers, **cost_header("0.50")})
        assert (await c.post("/chat", headers=headers)).status_code == 402
        clock.now += timedelta(days=1)
        assert (await c.post("/chat", headers=headers)).status_code == 200


async def test_keys_without_budgets_are_unlimited_but_spend_is_still_recorded(fake_pool):
    headers = make_key(fake_pool, daily=None, monthly=None)
    app = build_app(fake_pool)
    async with client_for(app) as c:
        responses = [await c.post("/chat", headers={**headers, **cost_header("5")}) for _ in range(3)]
    assert all(r.status_code == 200 for r in responses)
    assert "x-budget-daily-remaining" not in responses[0].headers
    assert (await app.state.real_tracker.spent(KEY))[0] == D("15")


async def test_each_key_has_its_own_budget(fake_pool):
    a = make_key(fake_pool, KEY, daily=D("0.10"))
    b = make_key(fake_pool, str(UUID(int=2)), daily=D("0.10"))
    async with client_for(build_app(fake_pool)) as c:
        await c.post("/chat", headers={**a, **cost_header("0.10")})
        assert (await c.post("/chat", headers=a)).status_code == 402
        assert (await c.post("/chat", headers=b)).status_code == 200


async def test_unauthenticated_requests_get_401_not_402(fake_pool):
    async with client_for(build_app(fake_pool)) as c:
        r = await c.post("/chat")
    assert r.status_code == 401


async def test_soft_limit_allows_a_bounded_overshoot(fake_pool):
    """Budget 0.10, each request costs 0.04: the third request starts under the limit and ends over it."""
    headers = make_key(fake_pool, daily=D("0.10"))
    async with client_for(build_app(fake_pool)) as c:
        statuses = [(await c.post("/chat", headers={**headers, **cost_header("0.04")})).status_code for _ in range(6)]
    assert statuses == [200, 200, 200, 402, 402, 402]


async def test_streaming_spend_is_recorded_after_the_stream_and_then_enforced(fake_pool):
    headers = make_key(fake_pool, daily=D("0.05"))
    app = build_app(fake_pool)
    async with client_for(app) as c:
        r = await c.post("/chat-stream", headers={**headers, **cost_header("0.05")})
        assert r.status_code == 200 and "data: [DONE]" in r.text
        assert (await app.state.real_tracker.spent(KEY))[0] == D("0.05")
        blocked = await c.post("/chat-stream", headers=headers)
    assert blocked.status_code == 402
    assert "data:" not in blocked.text                      # rejected before any streaming started


async def test_fail_open_lets_requests_through_when_redis_is_down(fake_pool):
    headers = make_key(fake_pool, daily=D("0.01"))
    async with client_for(build_app(fake_pool, tracker="broken", fail_open=True)) as c:
        responses = [await c.post("/chat", headers=headers) for _ in range(3)]
    assert all(r.status_code == 200 for r in responses)     # recording failures never break the response


async def test_fail_closed_returns_503_when_redis_is_down(fake_pool):
    headers = make_key(fake_pool, daily=D("0.01"))
    async with client_for(build_app(fake_pool, tracker="broken", fail_open=False)) as c:
        r = await c.post("/chat", headers=headers)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "budget_unavailable"
    assert int(r.headers["retry-after"]) > 0


async def test_negative_cost_does_not_fail_the_request_or_change_spend(fake_pool):
    headers = make_key(fake_pool, daily=D("1"))
    app = build_app(fake_pool)
    async with client_for(app) as c:
        r = await c.post("/chat", headers={**headers, **cost_header("-3")})
    assert r.status_code == 200
    assert (await app.state.real_tracker.spent(KEY))[0] == D("0")


async def test_no_tracker_configured_means_no_enforcement(fake_pool):
    headers = make_key(fake_pool, daily=D("0.01"))
    async with client_for(build_app(fake_pool, tracker=None)) as c:
        responses = [await c.post("/chat", headers={**headers, **cost_header("5")}) for _ in range(3)]
    assert all(r.status_code == 200 for r in responses)
    assert "x-budget-daily-remaining" not in responses[0].headers


async def test_rate_limit_still_applies_before_the_budget(fake_pool):
    headers = make_key(fake_pool, daily=D("100"), limit=2)
    async with client_for(build_app(fake_pool)) as c:
        statuses = [(await c.post("/chat", headers=headers)).status_code for _ in range(3)]
    assert statuses == [200, 200, 429]


async def test_rate_limit_precedes_exhausted_budget(fake_pool):
    headers = make_key(fake_pool, daily=D("0"), limit=1)
    async with client_for(build_app(fake_pool)) as client:
        invalid = await client.post("/chat")
        first = await client.post("/chat", headers=headers)
        second = await client.post("/chat", headers=headers)
    assert invalid.status_code == 401
    assert first.status_code == 402
    assert first.headers["x-ratelimit-remaining"] == "0"
    assert first.headers["x-budget-daily-remaining"] == "0.000000"
    assert second.status_code == 429
    assert second.json()["error"]["code"] == "rate_limit_exceeded"
    assert "x-budget-reset" not in second.headers


async def test_headers_round_down_without_changing_balance(fake_pool):
    headers = make_key(fake_pool, daily=D("1"), monthly=D("2"))
    app = build_app(fake_pool)
    async with client_for(app) as client:
        await client.post("/chat", headers={**headers, **cost_header("0.0000000001")})
        response = await client.post("/chat", headers={**headers, **cost_header("0")})
    assert response.headers["x-budget-daily-remaining"] == "0.999999"
    assert response.headers["x-budget-monthly-remaining"] == "1.999999"
    assert await app.state.real_tracker.spent(KEY) == (D("0.0000000001"),) * 2
