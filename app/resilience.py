
import asyncio
import logging
import random
from typing import Awaitable, Callable, Sequence, TypeVar

from app.config import settings
from app.providers.base import ProviderError
from app.router import Target

logger = logging.getLogger("gateway.resilience")

T = TypeVar("T")


def compute_delay(
    retry_index: int,
    base_delay: float,
    max_delay: float,
    rng: Callable[[], float] = random.random,
) -> float:
    """Exponential backoff with full jitter."""
    ceiling = min(max_delay, base_delay * (2**retry_index))
    return rng() * ceiling


async def call_with_retries(
    fn: Callable[[], Awaitable[T]],
    *,
    provider: str,
    max_retries: int | None = None,
    base_delay: float | None = None,
    max_delay: float | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: Callable[[], float] = random.random,
) -> T:
    """Retry retryable provider errors."""
    max_retries = (
        settings.retry_max_retries if max_retries is None else max_retries
    )
    base_delay = (
        settings.retry_base_delay if base_delay is None else base_delay
    )
    max_delay = (
        settings.retry_max_delay if max_delay is None else max_delay
    )

    attempt = 0

    while True:
        try:
            return await fn()

        except ProviderError as err:
            err.attempts = attempt + 1

            if not err.retryable:
                if attempt > 0:
                    logger.warning(
                        "provider_giving_up provider=%s attempts=%d code=%s reason=not_retryable",
                        provider, attempt + 1, err.code,
                    )
                raise

            if attempt >= max_retries:
                if max_retries > 0:
                    logger.warning(
                        "provider_giving_up provider=%s attempts=%d code=%s reason=retries_exhausted",
                        provider, attempt + 1, err.code,
                    )
                raise

            wait = compute_delay(attempt, base_delay, max_delay, rng)

            if err.retry_after is not None:
                if err.retry_after > max_delay:
                    logger.warning(
                        "provider_giving_up provider=%s attempts=%d code=%s reason=retry_after_too_long",
                        provider, attempt + 1, err.code,
                    )
                    raise
                wait = max(wait, err.retry_after)

            logger.warning(
                "provider_retry provider=%s failed_attempt=%d/%d code=%s wait=%.2fs",
                provider, attempt + 1, max_retries + 1, err.code, wait,
            )

            await sleep(wait)
            attempt += 1


async def call_with_breaker(
    fn: Callable[[], Awaitable[T]],
    *,
    provider: str,
    breaker_store,
    **retry_kwargs,
) -> T:
    """Run a provider call through the Redis-backed circuit breaker."""

    decision = await breaker_store.allow(
        provider,
        cooldown_s=settings.breaker_cooldown_seconds,
        max_probes=settings.breaker_max_probes,
    )

    if not decision.allowed:
        raise ProviderError(
            503,
            "circuit_breaker_open",
            f"Circuit breaker is {decision.state} for provider {provider}",
            retryable=False,
            provider=provider,
        )

    try:
        result = await call_with_retries(
            fn,
            provider=provider,
            **retry_kwargs,
        )

    except ProviderError as err:
        # Do not count client errors or breaker rejections as provider failures.
        if err.code != "circuit_breaker_open" and (
            err.retryable
            or err.code in {"provider_auth_error", "missing_api_key"}
            or err.upstream_status == 404
        ):
            await breaker_store.record_failure(
                provider,
                threshold=settings.breaker_failure_threshold,
            )
        raise

    await breaker_store.record_success(provider)
    return result


async def call_with_fallback(
    targets: Sequence[Target],
    attempt: Callable[[Target], Awaitable[T]],
    *,
    breaker_store=None,
    extra_fallback_codes: frozenset[str] = frozenset(),
    **retry_kwargs,
) -> tuple[T, Target, int]:
    """Try each target in order, with retries and optional circuit breaker."""

    if not targets:
        raise ValueError("call_with_fallback needs at least one target")

    last_error: ProviderError | None = None

    for index, target in enumerate(targets):
        try:
            if breaker_store is not None:
                value = await call_with_breaker(
                    lambda t=target: attempt(t),
                    provider=target.provider,
                    breaker_store=breaker_store,
                    **retry_kwargs,
                )
            else:
                value = await call_with_retries(
                    lambda t=target: attempt(t),
                    provider=target.provider,
                    **retry_kwargs,
                )

            return value, target, index

        except ProviderError as err:
            if not (
                err.fallback_eligible
                or err.code in extra_fallback_codes
                or err.code == "circuit_breaker_open"
            ):
                raise

            last_error = err

            if index + 1 < len(targets):
                nxt = targets[index + 1]
                logger.warning(
                    "provider_fallback from=%s/%s to=%s/%s code=%s",
                    target.provider,
                    target.model,
                    nxt.provider,
                    nxt.model,
                    err.code,
                )
            else:
                logger.warning(
                    "fallback_exhausted targets=%d last_provider=%s last_code=%s",
                    len(targets),
                    target.provider,
                    err.code,
                )

    assert last_error is not None
    raise last_error
