"""Operational endpoints.

GET /health               liveness: the process is up (no dependencies checked). Person A's route.
GET /ready                readiness: Postgres (and Redis, when configured) respond. No auth.
GET /v1/providers/status  per-provider health. Needs an API key.

Liveness vs readiness: a failing liveness check means "restart me"; a failing readiness check means
"don't send me traffic yet". Mixing them up causes restart loops when a database blips.
"""
import asyncio

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.auth import ApiKey, require_api_key
from app.provider_health import HealthTracker

router = APIRouter()
READY_TIMEOUT_S = 1.0


async def _check(coro) -> str:
    try:
        await asyncio.wait_for(coro, timeout=READY_TIMEOUT_S)
        return "ok"
    except asyncio.TimeoutError:
        return "timeout"
    except Exception as exc:  # noqa: BLE001 - any failure means "not ready"
        return f"error: {type(exc).__name__}"


@router.get("/ready")
async def ready(request: Request):
    checks = {"postgres": await _check(request.app.state.db_pool.fetchval("SELECT 1"))}
    redis = getattr(request.app.state, "redis", None)
    checks["redis"] = await _check(redis.ping()) if redis is not None else "not_configured"

    failed = [name for name, result in checks.items() if result not in ("ok", "not_configured")]
    body = {"status": "not_ready" if failed else "ready", "checks": checks}
    return JSONResponse(status_code=503 if failed else 200, content=body)


@router.get("/v1/providers/status")
async def providers_status(request: Request, _: ApiKey = Depends(require_api_key)):
    tracker: HealthTracker = request.app.state.health
    return tracker.snapshot()
