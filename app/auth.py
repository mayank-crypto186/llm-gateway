
"""API key authentication as a FastAPI dependency.

Usage in a route:
    from app.auth import require_api_key, ApiKey

    @router.get("/something")
    async def something(key: ApiKey = Depends(require_api_key)):
        ...

Later weeks use the fields on ApiKey (rate limit, budget) in the limiter.
"""

from dataclasses import dataclass
from decimal import Decimal

import asyncpg
from fastapi import Request

from app.errors import GatewayError
from app.security import hash_api_key


@dataclass(frozen=True)
class ApiKey:
    id: str
    name: str
    rate_limit_per_min: int
    daily_budget_usd: Decimal | None
    monthly_budget_usd: Decimal | None = None


def _unauthorized(message: str, code: str) -> GatewayError:
    return GatewayError(
        status_code=401,
        message=message,
        err_type="authentication_error",
        code=code,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _database_unavailable() -> GatewayError:
    return GatewayError(
        status_code=503,
        message="Authentication service is temporarily unavailable.",
        err_type="server_error",
        code="database_unavailable",
    )


async def require_api_key(request: Request) -> ApiKey:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")

    if scheme.lower() != "bearer" or not token.strip():
        raise _unauthorized(
            "Missing API key. Send 'Authorization: Bearer <key>'.",
            "missing_api_key",
        )

    key_hash = hash_api_key(token.strip())
    pool = request.app.state.db_pool

    try:
        row = await pool.fetchrow(
            """
            SELECT id, name, rate_limit_per_min, daily_budget_usd, monthly_budget_usd
            FROM api_keys
            WHERE key_hash = $1 AND revoked_at IS NULL
            """,
            key_hash,
        )
    except (
        asyncpg.PostgresError,
        asyncpg.InterfaceError,
        OSError,
        TimeoutError,
    ):
        raise _database_unavailable() from None

    if row is None:
        # Same response for unknown and revoked keys.
        raise _unauthorized("Invalid API key.", "invalid_api_key")

    return ApiKey(
        id=str(row["id"]),
        name=row["name"],
        rate_limit_per_min=row["rate_limit_per_min"],
        daily_budget_usd=row["daily_budget_usd"],
        monthly_budget_usd=row.get("monthly_budget_usd"),
    )
