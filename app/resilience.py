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
    """Exponential backoff with full jitter.

    The ceiling doubles with each retry up to max_delay,
    and the actual wait is a random value between zero
    and the ceiling.
    """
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
    """Call fn, retrying while it raises a retryable ProviderError.

    Non-retryable errors are raised immediately.
    Retry-After is respected within the configured delay limit.
    Cancellation is not caught.
    """
    max_retries = (
        settings.retry_max_retries
        if max_retries is None
        else max_retries
    )
    base_delay = (
        settings.retry_base_delay
        if base_delay is None
        else base_delay
    )
    max_delay = (
        settings.retry_max_delay
        if max_delay is None
        else max_delay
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
                        "provider_giving_up provider=%s "
                        "attempts=%d code=%s reason=not_retryable",
                        provider,
                        attempt + 1,
                        err.code,
                    )
                raise

            if attempt >= max_retries:
                if max_retries > 0:
                    logger.warning(
                        "provider_giving_up provider=%s "
                        "attempts=%d code=%s reason=retries_exhausted",
                        provider,
                        attempt + 1,
                        err.code,
                    )
                raise

            wait = compute_delay(
                attempt, base_delay, max_delay, rng
            )

            if err.retry_after is not None:
                if err.retry_after > max_delay:
                    logger.warning(
                        "provider_giving_up provider=%s attempts=%d code=%s "
                        "reason=retry_after_too_long retry_after=%.1fs max=%.1fs",
                        provider,
                        attempt + 1,
                        err.code,
                        err.retry_after,
                        max_delay,
                    )
                    raise

                wait = max(wait, err.retry_after)

            logger.warning(
                "provider_retry provider=%s failed_attempt=%d/%d code=%s "
                "upstream_status=%s wait=%.2fs",
                provider,
                attempt + 1,
                max_retries + 1,
                err.code,
                err.upstream_status,
                wait,
                extra={
                    "provider": provider,
                    "attempt": attempt + 1,
                    "max_attempts": max_retries + 1,
                    "error_code": err.code,
                    "wait_seconds": round(wait, 3),
                },
            )

            await sleep(wait)
            attempt += 1


async def call_with_fallback(
    targets: Sequence[Target],
    attempt: Callable[[Target], Awaitable[T]],
    *,
    extra_fallback_codes: frozenset[str] = frozenset(),
    **retry_kwargs,
) -> tuple[T, Target, int]:
    """Try each target in order until one succeeds.

    Each target gets its own retries through call_with_retries.

    A fallback is attempted when an error is globally eligible
    or its code is explicitly included in extra_fallback_codes.

    Additional codes are disabled by default. Streaming requests
    enable empty and truncated stream errors only while opening
    the stream, before the first chunk is returned.

    If every target fails, the last error is raised.

    Returns:
        (result, successful target, number of targets skipped)
    """
    if not targets:
        raise ValueError(
            "call_with_fallback needs at least one target"
        )

    last_error: ProviderError | None = None

    for index, target in enumerate(targets):
        try:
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
            ):
                raise

            last_error = err

            if index + 1 < len(targets):
                nxt = targets[index + 1]

                logger.warning(
                    "provider_fallback from=%s/%s to=%s/%s "
                    "code=%s upstream_status=%s attempts=%d",
                    target.provider,
                    target.model,
                    nxt.provider,
                    nxt.model,
                    err.code,
                    err.upstream_status,
                    err.attempts,
                    extra={
                        "from_provider": target.provider,
                        "to_provider": nxt.provider,
                        "error_code": err.code,
                    },
                )

            else:
                logger.warning(
                    "fallback_exhausted targets=%d "
                    "last_provider=%s last_code=%s",
                    len(targets),
                    target.provider,
                    err.code,
                )

    assert last_error is not None
    raise last_error