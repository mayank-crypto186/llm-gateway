
"""Operational endpoints.

GET /ready                checks Postgres and Redis.
GET /v1/providers/status  per-provider health and circuit-breaker state.
"""

import asyncio

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.auth import ApiKey, require_api_key
from app.breaker import BreakerConfig, CircuitBreakers
from app.provider_health import HealthTracker

router = APIRouter()
READY_TIMEOUT_S = 1.0


async def _check(coro) -> str:
    try:
        await asyncio.wait_for(coro, timeout=READY_TIMEOUT_S)
        return "ok"
    except asyncio.TimeoutError:
        return "timeout"
    except Exception as exc:  # noqa: BLE001
        return f"error: {type(exc).__name__}"


@router.get("/ready")
async def ready(request: Request):
    checks = {
        "postgres": await _check(
            request.app.state.db_pool.fetchval("SELECT 1")
        )
    }

    redis = getattr(request.app.state, "redis", None)
    checks["redis"] = (
        await _check(redis.ping())
        if redis is not None
        else "not_configured"
    )

    failed = [
        name
        for name, result in checks.items()
        if result not in ("ok", "not_configured")
    ]

    body = {
        "status": "not_ready" if failed else "ready",
        "checks": checks,
    }

    return JSONResponse(
        status_code=503 if failed else 200,
        content=body,
    )




@router.get("/v1/providers/status")
async def providers_status(
    request: Request,
    _: ApiKey = Depends(require_api_key),
):
    tracker: HealthTracker = request.app.state.health
    result = tracker.snapshot()

    breaker_store = getattr(
        request.app.state,
        "breaker_store",
        None,
    )
    breakers = (
        CircuitBreakers(
            store=breaker_store,
            config=BreakerConfig.from_settings(),
        )
        if breaker_store is not None
        else None
    )

    for provider_details in result["data"]:
        provider = provider_details["provider"]
        provider_details["breaker_state"] = (
            await breakers.state_name(provider)
            if breakers is not None
            else "unknown"
        )

    return result
