"""Auth tests use a fake DB pool, so they run without Postgres."""
from decimal import Decimal

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.auth import ApiKey, require_api_key
from app.errors import register_error_handlers
from app.routes_models import router as models_router
from app.security import generate_api_key, hash_api_key


class FakePool:
    """Mimics asyncpg pool.fetchrow for the api_keys lookup."""

    def __init__(self):
        self.rows = {}  # key_hash -> dict (only active keys are returned)

    def add_key(self, raw_key, revoked=False, **extra):
        if not revoked:
            self.rows[hash_api_key(raw_key)] = {
                "id": "11111111-1111-1111-1111-111111111111",
                "name": "test-key",
                "rate_limit_per_min": extra.get("rate_limit_per_min", 60),
                "daily_budget_usd": extra.get("daily_budget_usd"),
            }

    async def fetchrow(self, query, key_hash):
        return self.rows.get(key_hash)


@pytest.fixture
def setup():
    app = FastAPI()
    register_error_handlers(app)
    app.include_router(models_router)

    @app.get("/whoami")
    async def whoami(key: ApiKey = Depends(require_api_key)):
        return {"name": key.name, "rate_limit": key.rate_limit_per_min,
                "budget": str(key.daily_budget_usd) if key.daily_budget_usd is not None else None}

    pool = FakePool()
    app.state.db_pool = pool
    return TestClient(app), pool


def test_missing_header_returns_401(setup):
    client, _ = setup
    r = client.get("/v1/models")
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "missing_api_key"
    assert r.headers["www-authenticate"] == "Bearer"


def test_wrong_scheme_returns_401(setup):
    client, _ = setup
    r = client.get("/v1/models", headers={"Authorization": "Basic abc"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "missing_api_key"


def test_unknown_key_returns_401(setup):
    client, _ = setup
    r = client.get("/v1/models", headers={"Authorization": "Bearer gw_nope"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"


def test_revoked_key_returns_401(setup):
    client, pool = setup
    key = generate_api_key()
    pool.add_key(key, revoked=True)
    r = client.get("/v1/models", headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"


def test_valid_key_lists_models_in_openai_format(setup):
    client, pool = setup
    key = generate_api_key()
    pool.add_key(key)
    r = client.get("/v1/models", headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "list"
    assert len(body["data"]) >= 1
    assert all(m["object"] == "model" and "id" in m for m in body["data"])


def test_dependency_returns_key_limits(setup):
    client, pool = setup
    key = generate_api_key()
    pool.add_key(key, rate_limit_per_min=120, daily_budget_usd=Decimal("2.5"))
    r = client.get("/whoami", headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 200
    assert r.json() == {"name": "test-key", "rate_limit": 120, "budget": "2.5"}


def test_bearer_scheme_is_case_insensitive(setup):
    client, pool = setup
    key = generate_api_key()
    pool.add_key(key)
    r = client.get("/v1/models", headers={"Authorization": f"bearer {key}"})
    assert r.status_code == 200
