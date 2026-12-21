import os
from datetime import datetime, timezone
from decimal import Decimal

import asyncpg
import pytest
import pytest_asyncio

from app.admin_store import COLUMNS, TABLE, PostgresKeyStore
from app.security import display_prefix, generate_api_key, hash_api_key

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        not os.environ.get("TEST_DATABASE_URL"),
        reason="set TEST_DATABASE_URL to run against a real Postgres",
    ),
]


@pytest_asyncio.fixture
async def pool():
    pool = await asyncpg.create_pool(os.environ["TEST_DATABASE_URL"], min_size=1, max_size=2)
    yield pool
    async with pool.acquire() as conn:
        await conn.execute(f"DELETE FROM {TABLE} WHERE {COLUMNS['name']} LIKE 'pytest-admin-%'")
    await pool.close()


async def test_round_trip_against_the_real_table(pool):
    store = PostgresKeyStore(pool)
    raw = generate_api_key()
    created = await store.create(
        name="pytest-admin-1",
        key_hash=hash_api_key(raw),
        prefix=display_prefix(raw),
        rate_limit=30,
        daily_budget=Decimal("1.5"),
        monthly_budget=Decimal("10"),
    )
    assert created.name == "pytest-admin-1" and created.revoked is False
    assert created.rate_limit == 30 and created.daily_budget == Decimal("1.5")

    assert (await store.get(created.id)).id == created.id
    assert created.id in [r.id for r in await store.list(include_revoked=True, limit=200, offset=0)]

    revoked = await store.revoke(created.id)
    again = await store.revoke(created.id)  # idempotent
    assert revoked.revoked is True and again.revoked is True
    assert created.id not in [r.id for r in await store.list(include_revoked=False, limit=200, offset=0)]
    assert await store.revoke("no-such-id-at-all") is None

    now = datetime.now(timezone.utc)
    usage = await store.usage_summary(created.id, now, now)
    assert usage is None or usage.total_requests == 0  # a fresh key has no usage