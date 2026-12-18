"""Authenticate before charging one token per limited HTTP request."""

import logging

from fastapi import Depends, Request

from app.auth import ApiKey, require_api_key
from app.errors import GatewayError

log = logging.getLogger("gateway.ratelimit")


async def require_rate_limited_key(
    request: Request, key: ApiKey = Depends(require_api_key)
) -> ApiKey:
    limiter = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        return key

    decision = await limiter.check(
        key.id, key.rate_limit_per_min, burst=getattr(request.app.state, "rate_limit_burst", None)
    )
    request.state.rate_limit = decision
    if not decision.allowed:
        wait = decision.retry_after_s
        log.info("rate limited", extra={"retry_after_s": wait})
        raise GatewayError(
            status_code=429,
            message=f"Rate limit exceeded. Retry after {wait} seconds.",
            err_type="rate_limit_error",
            code="rate_limit_exceeded",
            headers={"Retry-After": str(wait)},
        )
    return key
