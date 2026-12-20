import re
from datetime import datetime, timezone
from decimal import Decimal

import asyncpg
import pytest

from app import admin_store
from app.admin_store import PostgresKeyStore, UnsupportedFieldError

ACTUAL_COLUMNS = dict(admin_store.COLUMNS)
ACTUAL_REVOKED_IS_TIMESTAMP = admin_store.REVOKED_IS_TIMESTAMP
ACTUAL_BUDGET_TYPE = admin_store.BUDGET_TYPE

DEFAULT_COLUMNS = {
    "id": "id",
    "name": "name",
    "key_hash": "key_hash",
    "prefix": "key_prefix",
    "created_at": "created_at",
    "revoked": "revoked",
    "rate_limit": "rpm_limit",
    "daily_budget": "daily_budget",
    "monthly_budget": "monthly_budget",
}


@pytest.fixture(autouse=True)
def default_schema(monkeypatch):
    """These tests describe the default schema, whatever the app's COLUMNS block says."""
    monkeypatch.setattr(admin_store, "COLUMNS", dict(DEFAULT_COLUMNS))
    monkeypatch.setattr(admin_store, "REVOKED_IS_TIMESTAMP", False)
    monkeypatch.setattr(admin_store, "BUDGET_TYPE", Decimal)


def row(**overrides):
    values = dict(
        id="7",
        name="k",
        prefix="gw_abc",
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        revoked=False,
        rate_limit=60,
        daily_budget=Decimal("1.5"),
        monthly_budget=Decimal("20"),
    )
    values.update(overrides)
    return values


class RecordingConn:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def _next(self, kind, sql, args):
        self.calls.append((kind, sql, args))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def fetchrow(self, sql, *args):
        return self._next("fetchrow", sql, args)

    async def fetch(self, sql, *args):
        return self._next("fetch", sql, args)


class _Acquire:
    def __init__(self, conn):
        self.conn = conn

    async def __aenter__(self):
        return self.conn

    async def __aexit__(self, *exc):
        return False


class RecordingPool:
    def __init__(self, conn):
        self.conn = conn

    def acquire(self):
        return _Acquire(self.conn)


def store_with(*script):
    conn = RecordingConn(script)
    return PostgresKeyStore(RecordingPool(conn)), conn


# ---------- create ----------
@pytest.mark.asyncio
async def test_create_inserts_only_the_given_settings():
    store, conn = store_with(row())
    await store.create(
        name="n", key_hash="h", prefix="gw_abc",
        rate_limit=None, daily_budget=None, monthly_budget=Decimal("5"),
    )
    _, sql, args = conn.calls[0]
    insert_part = sql.split("VALUES")[0]
    assert sql.startswith("INSERT INTO api_keys")
    assert args == ("n", "h", "gw_abc", Decimal("5"))
    assert "rpm_limit" not in insert_part and "daily_budget" not in insert_part
    placeholders = re.findall(r"\$\d+", sql.split("VALUES")[1].split("RETURNING")[0])
    assert placeholders == ["$1", "$2", "$3", "$4"]
    assert "RETURNING" in sql


@pytest.mark.asyncio
async def test_create_rejects_a_setting_the_table_has_no_column_for(monkeypatch):
    monkeypatch.setitem(admin_store.COLUMNS, "daily_budget", None)
    store, conn = store_with(row())
    with pytest.raises(UnsupportedFieldError):
        await store.create(
            name="n", key_hash="h", prefix=None,
            rate_limit=None, daily_budget=Decimal("1"), monthly_budget=None,
        )
    assert conn.calls == []


@pytest.mark.asyncio
async def test_create_returns_a_record_without_the_hash():
    store, conn = store_with(row())
    record = await store.create(
        name="n", key_hash="secret-hash", prefix="gw_abc",
        rate_limit=60, daily_budget=None, monthly_budget=None,
    )
    assert record.id == "7"
    assert "secret-hash" not in repr(record)
    assert "key_hash AS" not in conn.calls[0][1].split("RETURNING")[1]


# ---------- read ----------
@pytest.mark.asyncio
async def test_list_is_parameterized_and_never_selects_the_hash():
    store, conn = store_with([row(), row(id="8")])
    records = await store.list(include_revoked=True, limit=10, offset=20)
    _, sql, args = conn.calls[0]
    assert args == (10, 20)
    assert "LIMIT $1 OFFSET $2" in sql
    assert "id::text AS id" in sql
    assert "key_hash" not in sql
    assert [r.id for r in records] == ["7", "8"]


@pytest.mark.asyncio
async def test_list_can_leave_out_revoked_keys():
    store, conn = store_with([])
    await store.list(include_revoked=False, limit=5, offset=0)
    assert "WHERE NOT COALESCE(revoked, FALSE)" in conn.calls[0][1]


@pytest.mark.asyncio
async def test_a_hostile_id_is_a_parameter_never_part_of_the_sql():
    hostile = "1'; DROP TABLE api_keys; --"
    store, conn = store_with(None)
    assert await store.get(hostile) is None
    _, sql, args = conn.calls[0]
    assert args == (hostile,)
    assert "DROP" not in sql and "::text = $1" in sql


@pytest.mark.asyncio
async def test_float_budgets_become_decimals():
    store, _ = store_with(row(daily_budget=1.5, monthly_budget=None))
    record = await store.get("7")
    assert record.daily_budget == Decimal("1.5") and record.monthly_budget is None


# ---------- revoke ----------
@pytest.mark.asyncio
async def test_revoke_updates_then_falls_back_to_a_read():
    store, conn = store_with(None, row(revoked=True))  # nothing updated: already revoked
    record = await store.revoke("7")
    assert record.revoked is True
    update_sql = conn.calls[0][1]
    assert update_sql.startswith("UPDATE api_keys SET revoked = TRUE")
    assert "NOT COALESCE(revoked, FALSE)" in update_sql
    assert conn.calls[1][1].startswith("SELECT")


@pytest.mark.asyncio
async def test_revoking_an_unknown_key_returns_none():
    store, _ = store_with(None, None)
    assert await store.revoke("nope") is None


@pytest.mark.asyncio
async def test_a_timestamp_style_revoked_column(monkeypatch):
    monkeypatch.setattr(admin_store, "REVOKED_IS_TIMESTAMP", True)
    monkeypatch.setitem(admin_store.COLUMNS, "revoked", "revoked_at")
    store, conn = store_with(row(revoked=True))
    await store.revoke("7")
    sql = conn.calls[0][1]
    assert "SET revoked_at = now()" in sql
    assert "(revoked_at IS NOT NULL) AS revoked" in sql
    assert "NOT (revoked_at IS NOT NULL)" in sql


# ---------- usage ----------
@pytest.mark.asyncio
async def test_usage_is_none_when_the_table_does_not_exist():
    store, _ = store_with(asyncpg.UndefinedTableError("relation does not exist"))
    now = datetime.now(timezone.utc)
    assert await store.usage_summary("7", now, now) is None


@pytest.mark.asyncio
async def test_usage_summary_maps_the_row():
    usage_row = dict(
        day_requests=1, day_tokens=2, day_cost=Decimal("0.1"),
        month_requests=3, month_tokens=4, month_cost=Decimal("0.2"),
        total_requests=5, total_tokens=6, total_cost=Decimal("0.3"),
        unpriced_requests=0, last_used_at=None,
    )
    store, conn = store_with(usage_row)
    now = datetime.now(timezone.utc)
    usage = await store.usage_summary("7", now, now)
    assert (usage.day_requests, usage.total_cost) == (1, Decimal("0.3"))
    assert conn.calls[0][2][0] == "7"  # the key id is passed as text

def test_production_mapping_matches_gateway_schema():
    assert ACTUAL_COLUMNS == {
        "id": "id",
        "name": "name",
        "key_hash": "key_hash",
        "prefix": "key_prefix",
        "created_at": "created_at",
        "revoked": "revoked_at",
        "rate_limit": "rate_limit_per_min",
        "daily_budget": "daily_budget_usd",
        "monthly_budget": "monthly_budget_usd",
    }

    assert ACTUAL_REVOKED_IS_TIMESTAMP is True
    assert ACTUAL_BUDGET_TYPE is Decimal