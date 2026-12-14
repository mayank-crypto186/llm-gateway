
import asyncio
import logging
import random
from typing import Awaitable, Callable, Sequence, TypeVar

from app.config import settings
from app.breaker import BreakerConfig, CircuitBreakers
from app.providers.base import ProviderError
from app.router import Target

logger = logging.getLogger("gateway.resilience")

T = TypeVar("T")


def _retry_log_fields(
    provider: str,
    err: ProviderError,
    *,
    wait: float | None = None,
    **context,
) -> dict:
    """Build consistent structured fields for retry and fallback records."""
    return {
        "provider": provider,
        "attempts": err.attempts,
        "upstream_status": err.upstream_status,
        "retry_after": err.retry_after,
        "retry_delay": err.retry_delay,
        "wait": wait,
        "code": err.code,
        **context,
    }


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
    retry_delay = 0.0

    while True:
        try:
            return await fn()

        except ProviderError as err:
            err.attempts = attempt + 1
            err.retry_delay = retry_delay

            if not err.retryable:
                if attempt > 0:
                    logger.warning(
                        "provider_giving_up provider=%s attempts=%d code=%s reason=not_retryable",
                        provider, attempt + 1, err.code,
                        extra=_retry_log_fields(provider, err, reason="not_retryable"),
                    )
                raise

            if attempt >= max_retries:
                if max_retries > 0:
                    logger.warning(
                        "provider_giving_up provider=%s attempts=%d code=%s reason=retries_exhausted",
                        provider, attempt + 1, err.code,
                        extra=_retry_log_fields(provider, err, reason="retries_exhausted"),
                    )
                raise

            wait = compute_delay(attempt, base_delay, max_delay, rng)

            if err.retry_after is not None:
                if err.retry_after > max_delay:
                    logger.warning(
                        "provider_giving_up provider=%s attempts=%d code=%s reason=retry_after_too_long",
                        provider, attempt + 1, err.code,
                        extra=_retry_log_fields(provider, err, reason="retry_after_too_long"),
                    )
                    raise
                wait = max(wait, err.retry_after)

            logger.warning(
                "provider_retry provider=%s failed_attempt=%d/%d code=%s wait=%.2fs",
                provider, attempt + 1, max_retries + 1, err.code, wait,
                extra=_retry_log_fields(
                    provider,
                    err,
                    wait=wait,
                    failed_attempt=attempt + 1,
                    max_attempts=max_retries + 1,
                ),
            )

            await sleep(wait)
            retry_delay += wait
            attempt += 1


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

    breakers = (
        CircuitBreakers(
            store=breaker_store,
            config=BreakerConfig.from_settings(),
        )
        if breaker_store is not None
        else None
    )

    last_error: ProviderError | None = None

    for index, target in enumerate(targets):
        try:
            async def invoke_attempt(t=target):
                if breakers is None:
                    return await attempt(t)

                async with breakers.guard(t.provider):
                    # `attempt` owns provider health tracking. It is invoked
                    # only after breaker acquisition, once per real attempt.
                    return await attempt(t)

            value = await call_with_retries(
                invoke_attempt,
                provider=target.provider,
                **retry_kwargs,
            )

            return value, target, index

        except ProviderError as err:
            if not (
                err.fallback_eligible
                or err.code in extra_fallback_codes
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
                    extra=_retry_log_fields(
                        target.provider,
                        err,
                        target_model=target.model,
                        fallback_provider=nxt.provider,
                        fallback_model=nxt.model,
                    ),
                )
            else:
                logger.warning(
                    "fallback_exhausted targets=%d last_provider=%s last_code=%s",
                    len(targets),
                    target.provider,
                    err.code,
                    extra=_retry_log_fields(
                        target.provider,
                        err,
                        target_model=target.model,
                        targets=len(targets),
                    ),
                )

    assert last_error is not None
    raise last_error
