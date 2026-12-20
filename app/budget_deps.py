"""Check chat budgets after authentication and rate limiting."""
import logging
from decimal import Decimal

from fastapi import Depends, Request
from redis import exceptions as redis_errors

from app.auth import ApiKey
from app.budget import zero_budget_decision
from app.errors import GatewayError
from app.ratelimit_deps import require_rate_limited_key

log = logging.getLogger("gateway.budget")


async def require_budgeted_key(
    request: Request, key: ApiKey = Depends(require_rate_limited_key)
) -> ApiKey:
    daily = getattr(key, "daily_budget_usd", None)
    monthly = getattr(key, "monthly_budget_usd", None)
    if daily is None and monthly is None:
        return key

    tracker = getattr(request.app.state, "budget_tracker", None)
    if tracker is None:
        decision = zero_budget_decision(daily, monthly)
        if decision is None:
            return key
    else:
        decision = await tracker.check(key.id, daily, monthly)

    request.state.budget = decision
    if decision.allowed:
        return key

    headers = {"Retry-After": str(decision.retry_after_s)}
    if decision.reason == "unavailable":
        raise GatewayError(
            503, "Budget service is temporarily unavailable.", "server_error",
            "budget_unavailable", headers=headers,
        )

    reset = decision.reset_at.isoformat()
    raise GatewayError(
        402, f"{decision.reason.capitalize()} budget exceeded. It resets at {reset}.",
        "budget_error", "budget_exceeded",
        headers={**headers, "X-Budget-Reset": reset},
        extra={"budget": decision.reason, "reset_at": reset, "retry_after_s": decision.retry_after_s},
    )


async def record_spend(request: Request, key: ApiKey, cost: Decimal | None) -> None:
    """Attempt one settlement. Never replay an ambiguous post-provider write."""
    if cost is None:
        return
    # The gateway log factory already attaches the request ID.
    context = {
        "streamed": getattr(getattr(request.state, "usage_ctx", None), "streamed", False),
        "settlement_confirmed": False,
        "retry_attempted": False,
    }
    if not cost.is_finite() or cost < 0:
        log.error("Invalid cost, spend not recorded", extra={**context, "failure_category": "validation"})
        return
    request.state.cost_usd = cost
    tracker = getattr(request.app.state, "budget_tracker", None)
    if tracker is None:
        return
    try:
        await tracker.record(key.id, cost)
    except (redis_errors.ConnectionError, redis_errors.TimeoutError, ConnectionError, TimeoutError) as exc:
        log.error("Settlement infrastructure failure; no retry",
                  extra={**context, "failure_category": "infrastructure", "error_type": type(exc).__name__})
    except Exception as exc:
        # Final response boundary only. Never include provider data or exception text.
        log.error("Unexpected settlement defect; no retry",
                  extra={**context, "failure_category": "unexpected", "error_type": type(exc).__name__})
