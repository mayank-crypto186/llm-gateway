"""/v1/providers/status reports circuit-breaker state."""
import asyncio
import time

import fakeredis.aioredis
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.breaker import BreakerConfig
from app.breaker_store import FailOpenBreakerStore, RedisBreakerStore
from app.config import settings
from app.provider_health import HealthTracker
from app.routes_status import router


def build_status_app(fake_pool, breaker_store=None):
    app = FastAPI()
    app.include_router(router)
    app.state.db_pool = fake_pool
    app.state.health = HealthTracker()
    app.state.health.record_success("groq", 100)
    app.state.health.record_success("gemini", 100)
    if breaker_store is not None:
        app.state.breaker_store = breaker_store
    return app


def make_redis_store():
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    return RedisBreakerStore(client)


async def open_breaker(store, provider, *, opened_at):
    cfg = BreakerConfig.from_settings()
    for offset in range(cfg.failure_threshold):
        await store.record_failure(provider, cfg, opened_at + offset, None)
    return cfg


def provider_states(response):
    body = response.json()
    return {item["provider"]: item["breaker_state"] for item in body["data"]}


def test_status_reports_closed_breaker(fake_pool, auth_headers):
    store = make_redis_store()
    app = build_status_app(fake_pool, FailOpenBreakerStore(store))

    response = TestClient(app).get(
        "/v1/providers/status", headers=auth_headers
    )

    assert response.status_code == 200
    assert provider_states(response) == {"gemini": "closed", "groq": "closed"}


def test_status_reports_open_breaker(fake_pool, auth_headers):
    store = make_redis_store()
    asyncio.run(open_breaker(store, "gemini", opened_at=time.time()))
    app = build_status_app(fake_pool, FailOpenBreakerStore(store))

    response = TestClient(app).get(
        "/v1/providers/status", headers=auth_headers
    )

    assert response.status_code == 200
    assert provider_states(response) == {"gemini": "open", "groq": "closed"}


def test_status_reports_half_open_after_probe_acquire(fake_pool, auth_headers):
    store = make_redis_store()
    cfg = BreakerConfig.from_settings()
    opened_at = time.time() - cfg.cooldown_seconds - cfg.failure_threshold - 1
    asyncio.run(open_breaker(store, "gemini", opened_at=opened_at))
    permit = asyncio.run(store.acquire("gemini", cfg, time.time()))
    assert permit.allowed and permit.probe and permit.probe_id is not None
    app = build_status_app(fake_pool, FailOpenBreakerStore(store))

    response = TestClient(app).get(
        "/v1/providers/status", headers=auth_headers
    )

    assert response.status_code == 200
    assert provider_states(response) == {
        "gemini": "half_open",
        "groq": "closed",
    }


def test_status_reports_unknown_when_snapshot_fails(fake_pool, auth_headers):
    class BrokenSnapshotStore:
        async def snapshot(self, *_args):
            raise ConnectionError("redis unavailable")

    app = build_status_app(
        fake_pool,
        FailOpenBreakerStore(BrokenSnapshotStore()),
    )

    response = TestClient(app).get(
        "/v1/providers/status", headers=auth_headers
    )

    assert response.status_code == 200
    assert provider_states(response) == {"gemini": "unknown", "groq": "unknown"}


def test_status_reports_unknown_when_no_breaker_store(fake_pool, auth_headers):
    app = build_status_app(fake_pool)

    response = TestClient(app).get(
        "/v1/providers/status", headers=auth_headers
    )

    assert response.status_code == 200
    assert provider_states(response) == {"gemini": "unknown", "groq": "unknown"}


def test_status_reports_disabled_when_store_exists(
    fake_pool, auth_headers, monkeypatch
):
    monkeypatch.setattr(settings, "breaker_enabled", False)
    app = build_status_app(
        fake_pool,
        FailOpenBreakerStore(make_redis_store()),
    )

    response = TestClient(app).get(
        "/v1/providers/status", headers=auth_headers
    )

    assert response.status_code == 200
    assert provider_states(response) == {"gemini": "disabled", "groq": "disabled"}
