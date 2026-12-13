"""Circuit breaker state, shared across gateway instances through Redis.

Person A's breaker logic (policy) decides the thresholds and what counts as a failure, then calls
this store (mechanism) for atomic state changes:

    decision = await store.allow("groq", cooldown_s=30)
    if not decision.allowed:
        -> skip this provider (fall back to the next one)
    try:
        resp = await call_groq()
        await store.record_success("groq")
    except ProviderError:
        await store.record_failure("groq", threshold=5)

States: closed (normal) -> open (after `threshold` consecutive failures; requests are skipped)
        -> half_open (after `cooldown_s`, a limited number of probe requests are allowed)
        -> closed (probe succeeds) or open again (probe fails).

Each transition runs as one Lua script inside Redis, so two gateway instances can never both win
the same probe or corrupt the failure count. The scripts use Redis's own clock (TIME), so instances
with skewed clocks still agree on when a cooldown ends.
"""
import logging
from dataclasses import dataclass

from app.redis_client import breaker_key

log = logging.getLogger("gateway.breaker")

KEY_TTL_SECONDS = 3600  # idle breaker keys clean themselves up

_NOW = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
"""

# ARGV: cooldown_ms, max_probes, ttl      returns {allowed (1/0), state}
_ALLOW = _NOW + """
local state = redis.call('HGET', KEYS[1], 'state')
if not state then state = 'closed' end
local cooldown = tonumber(ARGV[1])
local max_probes = tonumber(ARGV[2])

if state == 'closed' then
  return {1, 'closed'}
end

if state == 'open' then
  local opened = tonumber(redis.call('HGET', KEYS[1], 'opened_at')) or 0
  if now - opened >= cooldown then
    redis.call('HSET', KEYS[1], 'state', 'half_open', 'probes', 1, 'half_open_at', now)
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]))
    return {1, 'half_open'}
  end
  return {0, 'open'}
end

-- half_open: allow a limited number of probes. If probes never report back (e.g. a crashed
-- instance), allow a fresh probe once another cooldown has passed so the breaker cannot get stuck.
local probes = tonumber(redis.call('HGET', KEYS[1], 'probes')) or 0
local since = tonumber(redis.call('HGET', KEYS[1], 'half_open_at')) or 0
if probes < max_probes then
  redis.call('HINCRBY', KEYS[1], 'probes', 1)
  return {1, 'half_open'}
end
if now - since >= cooldown then
  redis.call('HSET', KEYS[1], 'probes', 1, 'half_open_at', now)
  return {1, 'half_open'}
end
return {0, 'half_open'}
"""

# ARGV: threshold, ttl                     returns new state
_FAILURE = _NOW + """
local state = redis.call('HGET', KEYS[1], 'state')
if not state then state = 'closed' end
local threshold = tonumber(ARGV[1])

if state == 'half_open' then
  redis.call('HSET', KEYS[1], 'state', 'open', 'opened_at', now, 'probes', 0)
  redis.call('EXPIRE', KEYS[1], tonumber(ARGV[2]))
  return 'open'
end
if state == 'open' then
  return 'open'   -- a late failure from a request started before the breaker opened
end

local failures = redis.call('HINCRBY', KEYS[1], 'failures', 1)
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[2]))
if failures >= threshold then
  redis.call('HSET', KEYS[1], 'state', 'open', 'opened_at', now, 'probes', 0)
  return 'open'
end
return 'closed'
"""

# ARGV: ttl                                returns new state
_SUCCESS = """
local state = redis.call('HGET', KEYS[1], 'state')
if not state then state = 'closed' end
if state == 'half_open' then
  redis.call('HSET', KEYS[1], 'state', 'closed', 'failures', 0, 'probes', 0)
  redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1]))
  return 'closed'
end
if state == 'closed' then
  redis.call('HSET', KEYS[1], 'failures', 0)   -- failures must be consecutive
  return 'closed'
end
return 'open'   -- a late success while open does not close the breaker
"""


@dataclass(frozen=True)
class BreakerDecision:
    allowed: bool
    state: str


class RedisBreakerStore:
    def __init__(self, client):
        self._r = client
        self._allow = client.register_script(_ALLOW)
        self._failure = client.register_script(_FAILURE)
        self._success = client.register_script(_SUCCESS)

    async def allow(self, provider: str, cooldown_s: float, max_probes: int = 1) -> BreakerDecision:
        allowed, state = await self._allow(
            keys=[breaker_key(provider)], args=[int(cooldown_s * 1000), max_probes, KEY_TTL_SECONDS])
        return BreakerDecision(bool(allowed), state)

    async def record_failure(self, provider: str, threshold: int) -> str:
        return await self._failure(keys=[breaker_key(provider)], args=[threshold, KEY_TTL_SECONDS])

    async def record_success(self, provider: str) -> str:
        return await self._success(keys=[breaker_key(provider)], args=[KEY_TTL_SECONDS])

    async def get(self, provider: str) -> dict:
        data = await self._r.hgetall(breaker_key(provider))
        return {
            "state": data.get("state", "closed"),
            "failures": int(data.get("failures", 0)),
            "opened_at_ms": int(data["opened_at"]) if "opened_at" in data else None,
            "probes": int(data.get("probes", 0)),
        }

    async def reset(self, provider: str) -> None:
        await self._r.delete(breaker_key(provider))


class FailOpenBreakerStore:
    """Wraps a store so a Redis outage never takes the gateway down.

    If Redis is unreachable the breaker cannot protect anything, so requests are allowed through
    (retries and timeouts still apply). A broken safety net must not become the outage.
    """

    def __init__(self, inner):
        self._inner = inner

    async def allow(self, provider: str, cooldown_s: float, max_probes: int = 1) -> BreakerDecision:
        try:
            return await self._inner.allow(provider, cooldown_s, max_probes)
        except Exception as exc:  # noqa: BLE001
            log.warning("breaker store unavailable, failing open", extra={"provider": provider, "error": type(exc).__name__})
            return BreakerDecision(True, "unknown")

    async def record_failure(self, provider: str, threshold: int) -> str:
        try:
            return await self._inner.record_failure(provider, threshold)
        except Exception as exc:  # noqa: BLE001
            log.warning("breaker store unavailable", extra={"provider": provider, "error": type(exc).__name__})
            return "unknown"

    async def record_success(self, provider: str) -> str:
        try:
            return await self._inner.record_success(provider)
        except Exception as exc:  # noqa: BLE001
            log.warning("breaker store unavailable", extra={"provider": provider, "error": type(exc).__name__})
            return "unknown"

    async def get(self, provider: str) -> dict:
        try:
            return await self._inner.get(provider)
        except Exception:  # noqa: BLE001
            return {"state": "unknown", "failures": 0, "opened_at_ms": None, "probes": 0}

    async def reset(self, provider: str) -> None:
        try:
            await self._inner.reset(provider)
        except Exception:  # noqa: BLE001
            pass
