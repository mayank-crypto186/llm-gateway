import dataclasses
import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from app.cache import KEY_PREFIX, ExactCache
from tests.helpers.fake_redis import FakeRedis
import httpx
import pytest
import pytest_asyncio

from app.admin_store import KeyRecord, KeyUsage
from app.config import settings
from app.main import app as gateway_app
from app.security import hash_api_key

ADMIN_TOKEN = "admin-token-for-tests-" + "x" * 30
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


class InMemoryKeyStore:
    """Behaves like PostgresKeyStore, in memory."""

    def __init__(self):
        self.keys: dict[str, KeyRecord] = {}
        self.hashes: dict[str, str] = {}
        self.usage: KeyUsage | None = None
        self._next = 0
        self._clock = datetime(2026, 12, 1, tzinfo=timezone.utc)

    async def create(self, *, name, key_hash, prefix, rate_limit, daily_budget, monthly_budget):
        self._next += 1
        self._clock += timedelta(minutes=1)
        key_id = str(self._next)
        record = KeyRecord(
            id=key_id,
            name=name,
            prefix=prefix,
            created_at=self._clock,
            revoked=False,
            rate_limit=rate_limit,
            daily_budget=daily_budget,
            monthly_budget=monthly_budget,
        )
        self.keys[key_id] = record
        self.hashes[key_id] = key_hash
        return record

    async def get(self, key_id):
        return self.keys.get(key_id)

    async def list(self, *, include_revoked, limit, offset):
        items = sorted(self.keys.values(), key=lambda k: k.created_at, reverse=True)
        if not include_revoked:
            items = [k for k in items if not k.revoked]
        return items[offset : offset + limit]

    async def revoke(self, key_id):
        record = self.keys.get(key_id)
        if record is None:
            return None
        if not record.revoked:
            record = dataclasses.replace(record, revoked=True)
            self.keys[key_id] = record
        return record

    async def usage_summary(self, key_id, day_start, month_start):
        return self.usage


@pytest_asyncio.fixture
async def store(monkeypatch):
    monkeypatch.setattr(settings, "admin_token", ADMIN_TOKEN)
    store = InMemoryKeyStore()
    gateway_app.state.key_store = store
    yield store
    gateway_app.state.key_store = None


@pytest_asyncio.fixture
async def client():
    transport = httpx.ASGITransport(app=gateway_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def create(client, **body):
    resp = await client.post("/admin/keys", headers=AUTH, json={"name": "k", **body})
    assert resp.status_code == 201, resp.text
    return resp.json()


# ---------- the admin API is off unless configured ----------
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method, path",
    [
        ("GET", "/admin/keys"),
        ("POST", "/admin/keys"),
        ("GET", "/admin/keys/1"),
        ("POST", "/admin/keys/1/revoke"),
    ],
)
@pytest.mark.parametrize("token", ["", "too-short"])
async def test_the_admin_api_is_disabled_without_a_long_enough_token(
    client, monkeypatch, method, path, token
):
    monkeypatch.setattr(settings, "admin_token", token)
    kwargs = {"json": {"name": "k"}} if method == "POST" and path == "/admin/keys" else {}
    resp = await client.request(method, path, headers={"Authorization": f"Bearer {token}"}, **kwargs)
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "admin_disabled"


# ---------- authentication ----------
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong-token"},
        {"Authorization": f"Basic {ADMIN_TOKEN}"},
        {"Authorization": "Bearer"},
        {"Authorization": f"Bearer {ADMIN_TOKEN}x"},
        {"Authorization": f"Bearer {ADMIN_TOKEN[:-1]}"},
    ],
)
async def test_a_missing_or_wrong_token_is_401(client, store, headers):
    resp = await client.get("/admin/keys", headers=headers)
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"] == "Bearer"
    error = resp.json()["error"]
    assert (error["code"], error["type"]) == ("invalid_admin_token", "authentication_error")


@pytest.mark.asyncio
async def test_authentication_comes_before_validation(client, store):
    resp = await client.post("/admin/keys", json={})  # invalid body, no token
    assert resp.status_code == 401
    assert store.keys == {}


@pytest.mark.asyncio
async def test_a_failed_login_is_logged_without_the_token(client, store, caplog):
    caplog.set_level(logging.WARNING)
    await client.get("/admin/keys", headers={"Authorization": "Bearer secret-wrong-token-value"})
    assert any("admin_auth_failed" in m for m in caplog.messages)
    assert "secret-wrong-token-value" not in caplog.text


@pytest.mark.asyncio
async def test_the_api_reports_503_when_there_is_no_database(client, monkeypatch):
    monkeypatch.setattr(settings, "admin_token", ADMIN_TOKEN)
    gateway_app.state.key_store = None
    resp = await client.get("/admin/keys", headers=AUTH)
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "admin_unavailable"


# ---------- create ----------
@pytest.mark.asyncio
async def test_create_returns_the_key_once_and_stores_only_its_hash(client, store):
    resp = await client.post(
        "/admin/keys",
        headers=AUTH,
        json={"name": "  my key  ", "rate_limit": 60, "daily_budget": "1.5", "monthly_budget": "20"},
    )
    assert resp.status_code == 201
    assert resp.headers["cache-control"] == "no-store"
    body = resp.json()
    raw = body["key"]
    assert body["name"] == "my key"  # whitespace is trimmed
    assert body["revoked"] is False
    assert body["rate_limit"] == 60
    assert Decimal(body["daily_budget"]) == Decimal("1.5")
    assert Decimal(body["monthly_budget"]) == Decimal("20")
    assert body["prefix"] and body["prefix"] in raw
    assert store.hashes[body["id"]] == hash_api_key(raw)
    assert hash_api_key(raw) not in resp.text  # the hash is never exposed
    assert "key_hash" not in body


@pytest.mark.asyncio
async def test_optional_settings_may_be_left_out(client, store):
    body = await create(client)
    assert (body["rate_limit"], body["daily_budget"], body["monthly_budget"]) == (None, None, None)


@pytest.mark.asyncio
async def test_every_key_is_different(client, store):
    first, second = await create(client), await create(client)
    assert first["id"] != second["id"]
    assert first["key"] != second["key"]


@pytest.mark.asyncio
async def test_the_raw_key_is_never_logged(client, store, caplog):
    caplog.set_level(logging.DEBUG)
    body = await create(client, name="logged key")
    assert any("admin_key_created" in m and body["id"] in m for m in caplog.messages)
    assert body["key"] not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"name": ""},
        {"name": "   "},
        {"name": "x" * 101},
        {"name": "bad\nname"},
        {"name": "k", "rate_limit": 0},
        {"name": "k", "rate_limit": -5},
        {"name": "k", "daily_budget": "-1"},
        {"name": "k", "monthly_budget": "abc"},
        {"name": "k", "daily_budget": "0.00000000001"},
        {"name": "k", "daily_budget": "0.00001"},
        {"name": "k", "monthly_budget": "0.00001"},
        {"name": "k", "daily_budget": "1000000"},
        {"name": "k", "monthly_budget": "100000000"},# more than 10 decimals
        {"name": "k", "surprise": 1},
    ],
)
async def test_invalid_requests_create_nothing(client, store, bad):
    resp = await client.post("/admin/keys", headers=AUTH, json=bad)
    assert resp.status_code in (400, 422)
    assert store.keys == {}


# ---------- list ----------
@pytest.mark.asyncio
async def test_list_returns_newest_first_without_secrets(client, store):
    for name in ("a", "b", "c"):
        await create(client, name=name)
    resp = await client.get("/admin/keys", headers=AUTH)
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    assert [k["name"] for k in body["data"]] == ["c", "b", "a"]
    assert all("key" not in k and "key_hash" not in k for k in body["data"])
    assert not any(h in resp.text for h in store.hashes.values())


@pytest.mark.asyncio
async def test_list_pagination_and_filtering(client, store):
    ids = [(await create(client, name=n))["id"] for n in ("a", "b", "c")]
    await client.post(f"/admin/keys/{ids[0]}/revoke", headers=AUTH)

    page = (await client.get("/admin/keys?limit=2", headers=AUTH)).json()
    assert (len(page["data"]), page["has_more"], page["limit"]) == (2, True, 2)
    last = (await client.get("/admin/keys?limit=2&offset=2", headers=AUTH)).json()
    assert (len(last["data"]), last["has_more"]) == (1, False)

    active = (await client.get("/admin/keys?include_revoked=false", headers=AUTH)).json()
    assert [k["name"] for k in active["data"]] == ["c", "b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["limit=0", "limit=201", "offset=-1"])
async def test_list_rejects_bad_paging(client, store, query):
    resp = await client.get(f"/admin/keys?{query}", headers=AUTH)
    assert resp.status_code in (400, 422)


# ---------- inspect ----------
@pytest.mark.asyncio
async def test_inspect_shows_the_key_and_its_usage(client, store):
    created = await create(client, daily_budget="5")
    store.usage = KeyUsage(
        day_requests=2,
        day_tokens=30,
        day_cost=Decimal("0.0001"),
        month_requests=5,
        month_tokens=100,
        month_cost=Decimal("0.0005"),
        total_requests=9,
        total_tokens=500,
        total_cost=Decimal("0.0100000000"),
        unpriced_requests=1,
        last_used_at=datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc),
    )
    resp = await client.get(f"/admin/keys/{created['id']}", headers=AUTH)
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"] == "k" and body["daily_budget"] == "5"
    assert "key" not in body and "key_hash" not in body  # the raw key is never shown again
    usage = body["usage"]
    assert usage["day"] == {"requests": 2, "tokens": 30, "cost_usd": "0.0001"}
    assert usage["month"]["cost_usd"] == "0.0005"
    assert usage["total"] == {"requests": 9, "tokens": 500, "cost_usd": "0.0100000000"}
    assert usage["unpriced_requests"] == 1
    assert usage["last_used_at"].startswith("2026-12-20T10:00")
    day_start = datetime.fromisoformat(
        usage["day_starts_at"].replace("Z", "+00:00")
    )
    month_start = datetime.fromisoformat(
        usage["month_starts_at"].replace("Z", "+00:00")
    )

    assert day_start.utcoffset() == timedelta(0)
    assert month_start.utcoffset() == timedelta(0)

    assert day_start == day_start.replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    assert month_start == day_start.replace(day=1)
    assert month_start <= day_start


@pytest.mark.asyncio
async def test_inspect_without_a_usage_table_has_null_usage(client, store):
    created = await create(client)
    store.usage = None
    body = (await client.get(f"/admin/keys/{created['id']}", headers=AUTH)).json()
    assert body["usage"] is None


@pytest.mark.asyncio
async def test_inspecting_an_unknown_key_is_404(client, store):
    resp = await client.get("/admin/keys/999", headers=AUTH)
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "key_not_found"


# ---------- revoke ----------
@pytest.mark.asyncio
async def test_revoke_marks_the_key_revoked(client, store):
    created = await create(client)
    resp = await client.post(f"/admin/keys/{created['id']}/revoke", headers=AUTH)
    assert resp.status_code == 200
    assert resp.json()["revoked"] is True
    inspected = (await client.get(f"/admin/keys/{created['id']}", headers=AUTH)).json()
    assert inspected["revoked"] is True  # still inspectable after revocation


@pytest.mark.asyncio
async def test_revoking_twice_is_fine(client, store):
    created = await create(client)
    first = await client.post(f"/admin/keys/{created['id']}/revoke", headers=AUTH)
    second = await client.post(f"/admin/keys/{created['id']}/revoke", headers=AUTH)
    assert (first.status_code, second.status_code) == (200, 200)
    assert second.json()["revoked"] is True


@pytest.mark.asyncio
async def test_revoking_an_unknown_key_is_404(client, store):
    resp = await client.post("/admin/keys/999/revoke", headers=AUTH)
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "key_not_found"


@pytest.mark.asyncio
async def test_revocation_is_logged(client, store, caplog):
    caplog.set_level(logging.INFO)
    created = await create(client, name="to-revoke")
    await client.post(f"/admin/keys/{created['id']}/revoke", headers=AUTH)
    assert any("admin_key_revoked" in m and created["id"] in m for m in caplog.messages)


@pytest.mark.asyncio
async def test_a_revoked_key_does_not_affect_the_others(client, store):
    first, second = await create(client, name="a"), await create(client, name="b")
    await client.post(f"/admin/keys/{first['id']}/revoke", headers=AUTH)
    assert (await client.get(f"/admin/keys/{second['id']}", headers=AUTH)).json()["revoked"] is False

@pytest.mark.asyncio
async def test_maximum_supported_budget_values_are_accepted(
    client, store
):
    resp = await client.post(
        "/admin/keys",
        headers=AUTH,
        json={
            "name": "maximum-budget-test",
            "daily_budget": "999999.9999",
            "monthly_budget": "99999999.9999",
        },
    )

    assert resp.status_code == 201

    body = resp.json()

    assert Decimal(body["daily_budget"]) == Decimal(
        "999999.9999"
    )
    assert Decimal(body["monthly_budget"]) == Decimal(
        "99999999.9999"
    )

# ---------- cache purge ----------
@pytest_asyncio.fixture
async def cache_redis():
    redis = FakeRedis()
    for i in range(3):
        redis.data[f"{KEY_PREFIX}{i:064x}"] = b"x"
    redis.data["cb:gemini"] = b"breaker state"
    gateway_app.state.cache = ExactCache(
        redis, ttl=60, max_ttl=3600, max_entry_bytes=1000, timeout=1.0,
        scope="key", max_temperature=0.0, allow_opt_in=True,
    )
    yield redis
    gateway_app.state.cache = None


@pytest.mark.asyncio
async def test_purge_needs_the_admin_token(client, store, cache_redis):
    assert (await client.post("/admin/cache/purge")).status_code == 401
    assert len(cache_redis.data) == 4


@pytest.mark.asyncio
async def test_purge_deletes_cached_answers_and_nothing_else(client, store, cache_redis, caplog):
    caplog.set_level(logging.INFO)
    resp = await client.post("/admin/cache/purge", headers=AUTH)
    assert resp.status_code == 200
    assert resp.json() == {"deleted": 3}
    assert list(cache_redis.data) == ["cb:gemini"]
    assert any("admin_cache_purged" in m and "deleted=3" in m for m in caplog.messages)


@pytest.mark.asyncio
async def test_purge_when_the_cache_is_disabled(client, store):
    gateway_app.state.cache = None
    resp = await client.post("/admin/cache/purge", headers=AUTH)
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "cache_disabled"


@pytest.mark.asyncio
async def test_purge_reports_a_redis_failure_without_leaking_details(client, store, cache_redis):
    cache_redis.error = ConnectionError("redis://secret-host:6379 refused")
    resp = await client.post("/admin/cache/purge", headers=AUTH)
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "cache_unavailable"
    assert "secret-host" not in resp.text

@pytest.mark.asyncio
async def test_purge_also_clears_semantic_pointers(client, store, cache_redis, monkeypatch):
    from app.semantic import SemanticHook
    from tests.helpers.semantic_stub import SemanticStub

    backend = SemanticStub()
    backend.rows["pointer"] = None
    monkeypatch.setattr(gateway_app.state, "semantic", SemanticHook(backend), raising=False)
    resp = await client.post("/admin/cache/purge", headers=AUTH)
    assert resp.status_code == 200
    assert resp.json() == {"deleted": 3, "semantic_deleted": 1}
    assert not backend.rows
    assert list(cache_redis.data) == ["cb:gemini"]
