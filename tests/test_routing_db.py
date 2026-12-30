"""Real PostgreSQL regression, isolated in a schema rolled back after the test."""
import os
from contextlib import asynccontextmanager
from uuid import uuid4

import asyncpg
import pytest

from app.usage_log import INSERT_SQL, SCHEMA_SQL, UsageRecord, ensure_schema


@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL"),
    reason="set TEST_DATABASE_URL to run against a real Postgres",
)
async def test_routing_schema_upgrades_legacy_usage_rows_and_persists_decision():
    conn = await asyncpg.connect(os.environ["TEST_DATABASE_URL"])
    schema = "pytest_routing_" + uuid4().hex

    class SingleConnectionPool:
        @asynccontextmanager
        async def acquire(self):
            yield conn

    try:
        tx = conn.transaction()
        await tx.start()
        try:
            # No changes to public usage_logs. DDL and rows are rolled back,
            # including when an assertion fails.
            await conn.execute(f'CREATE SCHEMA "{schema}"')
            await conn.execute(f'SET LOCAL search_path TO "{schema}"')
            legacy_sql = SCHEMA_SQL.split("ALTER TABLE usage_logs ADD COLUMN IF NOT EXISTS route_tier TEXT;")[0]
            await conn.execute(legacy_sql)
            legacy_id = uuid4()
            await conn.execute(
                """INSERT INTO usage_logs (id, created_at, key_id, requested_model, status)
                   VALUES ($1, now(), 'legacy', 'default', 'ok')""",
                legacy_id,
            )
            pool = SingleConnectionPool()
            await ensure_schema(pool)
            await ensure_schema(pool)  # idempotent schema upgrade
            old = await conn.fetchrow(
                "SELECT route_tier, route_rule FROM usage_logs WHERE id=$1", legacy_id
            )
            assert tuple(old) == (None, None)

            record = UsageRecord(
                key_id="routing-test", requested_model="auto", status="ok",
                provider="groq", model="openai/gpt-oss-20b",
                route_tier="cheap", route_rule="short-and-simple",
            )
            await conn.execute(INSERT_SQL, *record.as_row())
            row = await conn.fetchrow(
                """SELECT requested_model, provider, model, route_tier, route_rule
                   FROM usage_logs WHERE id=$1""", record.id
            )
            assert tuple(row) == ("auto", "groq", "openai/gpt-oss-20b", "cheap", "short-and-simple")
        finally:
            await tx.rollback()
    finally:
        await conn.close()
