"""Atomic, per-API-key request limits shared by gateway instances."""

import logging
from dataclasses import dataclass
from uuid import UUID

from redis import exceptions as redis_errors
from redis.asyncio import Redis

from app.redis_client import provider_ratelimit_key, ratelimit_key

log = logging.getLogger("gateway.ratelimit")

# Match api_keys.rate_limit_per_min (PostgreSQL INTEGER). Even scaled by
# 60,000 plus five seconds of clock lag, values stay below Lua's 2**53.
_MAX_INPUT = 2**31 - 1
_MAX_ROLLBACK_MS = 5000

# One token is 60,000 units so each millisecond adds exactly limit_per_min
# units. This preserves fractional refill across repeated rejected requests.
_TOKEN_BUCKET = """
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
local max_lag = tonumber(ARGV[4])
if now < 0 or now > 9007199254740991 - max_lag then
    return redis.error_reply('ERR invalid Redis clock')
end
local lag = 0
local capacity = tonumber(ARGV[1]) * 60000
local rate = tonumber(ARGV[2])
local cost = tonumber(ARGV[3]) * 60000
local state = redis.call('HMGET', KEYS[1], 'units', 'ts')
local units = capacity
if redis.call('EXISTS', KEYS[1]) == 1 then
    if not state[1] or not state[2] then
        return redis.error_reply('ERR incomplete rate limit bucket')
    end
    local balance = tonumber(state[1])
    local previous = tonumber(state[2])
    if not balance or balance < 0 or balance > tonumber(ARGV[5]) or balance % 1 ~= 0 then
        return redis.error_reply('ERR invalid rate limit balance')
    end
    -- A larger rollback is indistinguishable from corrupt future state.
    if not previous or previous < 0 or previous % 1 ~= 0 or previous > now + max_lag then
        return redis.error_reply('ERR invalid rate limit timestamp')
    end
    lag = math.max(0, previous - now)
    now = now + lag
    -- Bound the product even for a very old timestamp.
    local elapsed = math.min(now - previous, math.ceil(capacity / rate))
    units = math.min(capacity, balance + elapsed * rate)
end

local allowed = 0
local retry = 0
if units >= cost then
    units = units - cost
    allowed = 1
else
    retry = math.ceil((cost - units + lag * rate) / (rate * 1000))
end

redis.call('HSET', KEYS[1], 'units', string.format('%.0f', units), 'ts', string.format('%.0f', now))
redis.call('EXPIRE', KEYS[1], math.ceil(capacity / (rate * 1000)) + 60)
local reset = math.ceil((capacity - units + lag * rate) / (rate * 1000))
return {allowed, math.floor(units / 60000), retry, reset, lag}
"""


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int | None  # Unknown when Redis is unavailable.
    retry_after_s: int
    reset_after_s: int


class TokenBucketLimiter:
    def __init__(self, client: Redis) -> None:
        self._script = client.register_script(_TOKEN_BUCKET)

    async def check(
        self, api_key_id: str | UUID, limit_per_min: int, burst: int | None = None, cost: int = 1
    ) -> RateLimitDecision:
        """Charge one request, allowing a full minute's burst by default."""
        return await self._charge(ratelimit_key(api_key_id), limit_per_min, burst, cost)

    async def check_provider(self, provider: str, key_id: str, rpm: int) -> RateLimitDecision:
        return await self._charge(provider_ratelimit_key(provider, key_id), rpm, None, 1)

    async def _charge(self, bucket: str, limit_per_min: int, burst: int | None, cost: int) -> RateLimitDecision:
        capacity = limit_per_min if burst is None else burst
        for name, value in (("limit_per_min", limit_per_min), ("burst", capacity), ("cost", cost)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
            if value > _MAX_INPUT:
                raise ValueError(f"{name} must not exceed {_MAX_INPUT}")
        if cost > capacity:
            raise ValueError("cost exceeds bucket capacity")

        result = await self._script(
            keys=[bucket],
            args=[capacity, limit_per_min, cost, _MAX_ROLLBACK_MS, _MAX_INPUT * 60000],
        )
        if not isinstance(result, (list, tuple)) or len(result) != 5 or any(
            type(n) is not int or n < 0 for n in result
        ):
            raise ValueError("Invalid rate limiter response")
        allowed, remaining, retry, reset, lag_ms = result
        if (
            allowed not in (0, 1)
            or lag_ms > _MAX_ROLLBACK_MS
            or (allowed and (remaining > capacity - cost or retry != 0))
            or (not allowed and (remaining >= cost or not 0 < retry <= reset))
            or reset == 0
        ):
            raise ValueError("Inconsistent rate limiter response")

        # The balance is floored and both waits are rounded up. All three
        # reported values must admit the same underlying balance in units.
        per_second = limit_per_min * 1000
        low = remaining * 60000
        high = (remaining + 1) * 60000 - 1
        if allowed:
            high = min(high, (capacity - cost) * 60000)
        waits = [(capacity, reset)]
        if not allowed:
            waits.append((cost, retry))
        for target, seconds in waits:
            target_units = target * 60000 + lag_ms * limit_per_min
            low = max(low, target_units - seconds * per_second)
            high = min(high, target_units - (seconds - 1) * per_second - 1)
        if low > high:
            raise ValueError("Inconsistent rate limiter timing")
        return RateLimitDecision(bool(allowed), capacity, remaining, retry, reset)


class FailOpenRateLimiter:
    """Allow requests during connectivity failures, preserving other errors."""

    def __init__(self, inner: TokenBucketLimiter) -> None:
        self._inner = inner

    async def check(
        self, api_key_id: str | UUID, limit_per_min: int, burst: int | None = None, cost: int = 1
    ) -> RateLimitDecision:
        try:
            return await self._inner.check(api_key_id, limit_per_min, burst, cost)
        except (redis_errors.AuthenticationError, redis_errors.AuthorizationError):
            # Both inherit from Redis ConnectionError but indicate configuration errors.
            raise
        except (redis_errors.ConnectionError, redis_errors.TimeoutError, ConnectionError, TimeoutError) as exc:
            log.warning("Rate limiter unavailable, failing open (%s)", type(exc).__name__)
            return RateLimitDecision(True, burst or limit_per_min, None, 0, 0)
