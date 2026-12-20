"""Storage for the admin API: reads and writes the api_keys table.

Every query is parameterized. The only text put into SQL is the table and column names
below, which are constants (never request data). The key hash is never selected, and key
ids are compared as text (`id::text = $1`) so this works for any id type.
"""

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Protocol

import asyncpg

# ---------------------------------------------------------------------------
# The api_keys table. Check your schema with `\d api_keys` and adjust this block.
# ---------------------------------------------------------------------------
TABLE = "api_keys"

COLUMNS = {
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

REVOKED_IS_TIMESTAMP = True

BUDGET_TYPE = Decimal  # use float if the budget columns are DOUBLE PRECISION
# ---------------------------------------------------------------------------

_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")
for _name in (TABLE, *(c for c in COLUMNS.values() if c)):
    if not _IDENTIFIER.match(_name):
        raise RuntimeError(f"invalid SQL identifier in admin_store: {_name!r}")


class UnsupportedFieldError(ValueError):
    """A setting was requested that the api_keys table has no column for."""


@dataclass(frozen=True)
class KeyRecord:
    id: str
    name: str
    prefix: str | None
    created_at: datetime | None
    revoked: bool
    rate_limit: int | None
    daily_budget: Decimal | None
    monthly_budget: Decimal | None


@dataclass(frozen=True)
class KeyUsage:
    """Spend and traffic of one key, from usage_logs."""

    day_requests: int
    day_tokens: int
    day_cost: Decimal
    month_requests: int
    month_tokens: int
    month_cost: Decimal
    total_requests: int
    total_tokens: int
    total_cost: Decimal
    unpriced_requests: int  # successful requests whose cost is unknown (NULL)
    last_used_at: datetime | None


class KeyStore(Protocol):
    async def create(
        self,
        *,
        name: str,
        key_hash: str,
        prefix: str | None,
        rate_limit: int | None,
        daily_budget: Decimal | None,
        monthly_budget: Decimal | None,
    ) -> KeyRecord: ...

    async def get(self, key_id: str) -> KeyRecord | None: ...

    async def list(
        self, *, include_revoked: bool, limit: int, offset: int
    ) -> list[KeyRecord]: ...

    async def revoke(self, key_id: str) -> KeyRecord | None: ...

    async def usage_summary(
        self, key_id: str, day_start: datetime, month_start: datetime
    ) -> KeyUsage | None: ...


# ---------- SQL pieces (built per call, so they follow COLUMNS) ----------
def _revoked_sql() -> str:
    column = COLUMNS["revoked"]
    return f"({column} IS NOT NULL)" if REVOKED_IS_TIMESTAMP else f"COALESCE({column}, FALSE)"


def _set_revoked_sql() -> str:
    column = COLUMNS["revoked"]
    return f"{column} = now()" if REVOKED_IS_TIMESTAMP else f"{column} = TRUE"


def _optional(logical: str, alias: str) -> str:
    column = COLUMNS[logical]
    return f"{column} AS {alias}" if column else f"NULL AS {alias}"


def select_list() -> str:
    c = COLUMNS
    return ", ".join(
        [
            f"{c['id']}::text AS id",
            f"{c['name']} AS name",
            _optional("prefix", "prefix"),
            f"{c['created_at']} AS created_at",
            f"{_revoked_sql()} AS revoked",
            _optional("rate_limit", "rate_limit"),
            _optional("daily_budget", "daily_budget"),
            _optional("monthly_budget", "monthly_budget"),
        ]
    )


def _decimal(value) -> Decimal | None:
    if value is None:
        return None
    return value if isinstance(value, Decimal) else Decimal(str(value))


def record_from_row(row) -> KeyRecord:
    return KeyRecord(
        id=row["id"],
        name=row["name"],
        prefix=row["prefix"],
        created_at=row["created_at"],
        revoked=bool(row["revoked"]),
        rate_limit=row["rate_limit"],
        daily_budget=_decimal(row["daily_budget"]),
        monthly_budget=_decimal(row["monthly_budget"]),
    )


USAGE_SQL = """
SELECT
    count(*) FILTER (WHERE created_at >= $2)                                  AS day_requests,
    COALESCE(sum(total_tokens) FILTER (WHERE created_at >= $2), 0)            AS day_tokens,
    COALESCE(sum(cost_usd) FILTER (WHERE created_at >= $2), 0)                AS day_cost,
    count(*) FILTER (WHERE created_at >= $3)                                  AS month_requests,
    COALESCE(sum(total_tokens) FILTER (WHERE created_at >= $3), 0)            AS month_tokens,
    COALESCE(sum(cost_usd) FILTER (WHERE created_at >= $3), 0)                AS month_cost,
    count(*)                                                                  AS total_requests,
    COALESCE(sum(total_tokens), 0)                                            AS total_tokens,
    COALESCE(sum(cost_usd), 0)                                                AS total_cost,
    count(*) FILTER (WHERE cost_usd IS NULL AND status <> 'error')            AS unpriced_requests,
    max(created_at)                                                           AS last_used_at
FROM usage_logs
WHERE key_id = $1
"""


class PostgresKeyStore:
    def __init__(self, pool) -> None:
        self._pool = pool

    async def create(
        self, *, name, key_hash, prefix, rate_limit, daily_budget, monthly_budget
    ) -> KeyRecord:
        columns = [COLUMNS["name"], COLUMNS["key_hash"]]
        values: list = [name, key_hash]
        if COLUMNS["prefix"] and prefix is not None:
            columns.append(COLUMNS["prefix"])
            values.append(prefix)
        # Only the settings that were given are inserted, so the table's own defaults apply
        # to the rest, exactly as when the column is left out of any other INSERT.
        for logical, value in (
            ("rate_limit", rate_limit),
            ("daily_budget", daily_budget),
            ("monthly_budget", monthly_budget),
        ):
            if value is None:
                continue
            if not COLUMNS[logical]:
                raise UnsupportedFieldError(logical)
            columns.append(COLUMNS[logical])
            values.append(value if logical == "rate_limit" else BUDGET_TYPE(value))
        placeholders = ", ".join(f"${i}" for i in range(1, len(values) + 1))
        sql = (
            f"INSERT INTO {TABLE} ({', '.join(columns)}) "
            f"VALUES ({placeholders}) RETURNING {select_list()}"
        )
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(sql, *values)
        return record_from_row(row)

    async def get(self, key_id: str) -> KeyRecord | None:
        sql = f"SELECT {select_list()} FROM {TABLE} WHERE {COLUMNS['id']}::text = $1"
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(sql, key_id)
        return record_from_row(row) if row else None

    async def list(self, *, include_revoked: bool, limit: int, offset: int) -> list[KeyRecord]:
        where = "" if include_revoked else f"WHERE NOT {_revoked_sql()} "
        sql = (
            f"SELECT {select_list()} FROM {TABLE} {where}"
            f"ORDER BY {COLUMNS['created_at']} DESC, {COLUMNS['id']}::text DESC "
            f"LIMIT $1 OFFSET $2"
        )
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, limit, offset)
        return [record_from_row(row) for row in rows]

    async def revoke(self, key_id: str) -> KeyRecord | None:
        """Revoke a key. Idempotent: an already revoked key is returned unchanged.
        None means no such key."""
        update = (
            f"UPDATE {TABLE} SET {_set_revoked_sql()} "
            f"WHERE {COLUMNS['id']}::text = $1 AND NOT {_revoked_sql()} "
            f"RETURNING {select_list()}"
        )
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(update, key_id)
            if row is None:  # nothing updated: already revoked, or no such key
                row = await conn.fetchrow(
                    f"SELECT {select_list()} FROM {TABLE} WHERE {COLUMNS['id']}::text = $1",
                    key_id,
                )
        return record_from_row(row) if row else None

    async def usage_summary(
        self, key_id: str, day_start: datetime, month_start: datetime
    ) -> KeyUsage | None:
        """None when usage logging has never created the usage_logs table."""
        try:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow(USAGE_SQL, key_id, day_start, month_start)
        except asyncpg.UndefinedTableError:
            return None
        return KeyUsage(
            day_requests=row["day_requests"],
            day_tokens=row["day_tokens"],
            day_cost=_decimal(row["day_cost"]),
            month_requests=row["month_requests"],
            month_tokens=row["month_tokens"],
            month_cost=_decimal(row["month_cost"]),
            total_requests=row["total_requests"],
            total_tokens=row["total_tokens"],
            total_cost=_decimal(row["total_cost"]),
            unpriced_requests=row["unpriced_requests"],
            last_used_at=row["last_used_at"],
        )