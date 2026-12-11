import asyncio
import logging
import random
from typing import Awaitable, Callable, TypeVar

from app.config import settings
from app.providers.base import ProviderError

logger = logging.getLogger("gateway.resilience")

T = TypeVar("T")


def compute_delay(
    retry_index: int,
    base_delay: float,
    max_delay: float,
    rng: Callable[[], float] = random.random,
) -> float:
    """Exponential backoff with full jitter.

    The ceiling doubles with each retry (base, 2*base, 4*base, ...) up to
    max_delay, and the actual wait is a random value between 0 and the ceiling.
    The randomness spreads clients out, so many requests that failed together
    don't all retry at the same moment (a retry storm).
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
    """Call `fn`, retrying while it raises a retryable ProviderError.

    - Only ProviderError with retryable=True is retried; everything else
      (client errors, auth errors, other exceptions) is raised immediately.
    - If the provider sent Retry-After, wait at least that long. If it asked
      for longer than max_delay, stop retrying and raise (a fallback provider
      is a better use of that time).
    - `sleep` and `rng` are parameters so tests can run without real waiting.
    - Cancellation (for example a client disconnect during a wait) is not caught.
    """
    max_retries = settings.retry_max_retries if max_retries is None else max_retries
    base_delay = settings.retry_base_delay if base_delay is None else base_delay
    max_delay = settings.retry_max_delay if max_delay is None else max_delay

    attempt = 0  # 0-based index of the attempt in progress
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
                        "provider_giving_up provider=%s attempts=%d code=%s "
                        "reason=retry_after_too_long retry_after=%.1fs max=%.1fs",
                        provider, attempt + 1, err.code, err.retry_after, max_delay,
                    )
                    raise
                wait = max(wait, err.retry_after)

            logger.warning(
                "provider_retry provider=%s failed_attempt=%d/%d code=%s "
                "upstream_status=%s wait=%.2fs",
                provider, attempt + 1, max_retries + 1, err.code,
                err.upstream_status, wait,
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