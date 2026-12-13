import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import routes_status
from app.errors import register_error_handlers
from app.provider_health import HealthTracker
from app.routes_status import router as status_router


class Pool:
    """Wraps the fake key pool and adds fetchval for the readiness check."""

    def __init__(self, base, ping="ok"):
        self.base, self.ping = base, ping

    async def fetchrow(self, *a):
        return await self.base.fetchrow(*a)

    async def fetchval(self, query):
        if self.ping == "error":
            raise ConnectionError("db down")
        if self.ping == "slow":
            await asyncio.sleep(5)
        return 1


class FakeRedis:
    def __init__(self, ok=True):
        self.ok = ok

    async def ping(self):
        if not self.ok:
            raise ConnectionError("redis down")
        return True


def build(fake_pool, ping="ok", redis=None):
    app = FastAPI()
    register_error_handlers(app)
    app.include_router(status_router)
    app.state.db_pool = Pool(fake_pool, ping)
    app.state.health = HealthTracker()
    if redis is not None:
        app.state.redis = redis
    return app


def test_ready_ok_without_auth(fake_pool):
    r = TestClient(build(fake_pool)).get("/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "checks": {"postgres": "ok", "redis": "not_configured"}}


def test_ready_503_when_postgres_fails(fake_pool):
    r = TestClient(build(fake_pool, ping="error")).get("/ready")
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["postgres"].startswith("error")


def test_ready_503_when_postgres_is_slow(fake_pool, monkeypatch):
    monkeypatch.setattr(routes_status, "READY_TIMEOUT_S", 0.1)
    r = TestClient(build(fake_pool, ping="slow")).get("/ready")
    assert r.status_code == 503
    assert r.json()["checks"]["postgres"] == "timeout"


def test_ready_checks_redis_when_configured(fake_pool):
    ok = TestClient(build(fake_pool, redis=FakeRedis(True))).get("/ready")
    assert ok.status_code == 200 and ok.json()["checks"]["redis"] == "ok"
    bad = TestClient(build(fake_pool, redis=FakeRedis(False))).get("/ready")
    assert bad.status_code == 503 and bad.json()["checks"]["redis"].startswith("error")


def test_provider_status_requires_api_key(fake_pool):
    r = TestClient(build(fake_pool)).get("/v1/providers/status")
    assert r.status_code == 401


def test_provider_status_reports_providers(fake_pool, auth_headers):
    app = build(fake_pool)
    app.state.health.record_success("groq", 150)
    for _ in range(5):
        app.state.health.record_failure("gemini", "ConnectError")
    r = TestClient(app).get("/v1/providers/status", headers=auth_headers)
    assert r.status_code == 200
    body = r.json()
    by_name = {p["provider"]: p for p in body["data"]}
    assert by_name["groq"]["status"] == "healthy"
    assert by_name["gemini"]["status"] == "down"
    assert by_name["gemini"]["last_error"] == "ConnectError"
    assert body["overall"] == "degraded"


def test_provider_status_empty_is_unknown(fake_pool, auth_headers):
    r = TestClient(build(fake_pool)).get("/v1/providers/status", headers=auth_headers)
    assert r.json() == {"object": "list", "overall": "unknown", "data": []}
