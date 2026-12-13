"""/v1/providers/status now includes the breaker state."""
import fakeredis.aioredis
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.breaker_store import FailOpenBreakerStore, RedisBreakerStore
from app.errors import register_error_handlers
from app.provider_health import HealthTracker
from app.routes_status import router


def test_status_includes_breaker_state(fake_pool, auth_headers):
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = RedisBreakerStore(client)

    app = FastAPI()
    register_error_handlers(app)
    app.include_router(router)
    app.state.db_pool = fake_pool
    app.state.health = HealthTracker()
    app.state.breaker_store = FailOpenBreakerStore(store)
    app.state.health.record_success("groq", 100)
    app.state.health.record_success("gemini", 100)

    tc = TestClient(app)
    import asyncio
    asyncio.run(_open(store, "gemini"))

    body = tc.get("/v1/providers/status", headers=auth_headers).json()
    by_name = {p["provider"]: p for p in body["data"]}
    assert by_name["groq"]["breaker_state"] == "closed"
    assert by_name["gemini"]["breaker_state"] == "open"


async def _open(store, provider):
    for _ in range(3):
        await store.record_failure(provider, 3)
