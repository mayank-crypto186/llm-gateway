"""Redis-backed implementation of the shared circuit-breaker store protocol."""

import logging
from uuid import uuid4

from app.breaker import (
    BreakerConfig,
    BreakerSnapshot,
    Change,
    Permit,
    State,
)
from app.redis_client import breaker_key

log = logging.getLogger("gateway.breaker")
KEY_TTL_SECONDS = 3600


# ARGV: now, cooldown, probe lease, TTL, candidate probe ID
# Returns: allowed, probe, state, before, after, retry_after, failures, probe_id
_ACQUIRE = r"""
local key = KEYS[1]
local now = tonumber(ARGV[1])
local cooldown = tonumber(ARGV[2])
local lease = tonumber(ARGV[3])
local ttl = tonumber(ARGV[4])
local candidate_id = ARGV[5]
local state = redis.call('HGET', key, 'state') or 'closed'
local failures = tonumber(redis.call('HGET', key, 'consecutive_failures')) or 0
local before = state
local opened_at = tonumber(redis.call('HGET', key, 'opened_at'))
local probe_started_at = tonumber(redis.call('HGET', key, 'probe_started_at'))
local retry_after = 0

if state == 'open' then
  opened_at = opened_at or now
  retry_after = cooldown - (now - opened_at)
  if retry_after > 0 then
    redis.call('EXPIRE', key, ttl)
    return {0, 0, state, before, state, string.format('%.17g', retry_after), failures, ''}
  end
  state = 'half_open'
elseif state == 'half_open' and probe_started_at ~= nil then
  retry_after = lease - (now - probe_started_at)
  if retry_after > 0 then
    redis.call('EXPIRE', key, ttl)
    return {0, 0, state, before, state, string.format('%.17g', math.min(retry_after, cooldown)), failures, ''}
  end
end

if state == 'half_open' then
  redis.call('HSET', key,
    'state', 'half_open',
    'consecutive_failures', failures,
    'probe_started_at', now,
    'probe_id', candidate_id)
  redis.call('EXPIRE', key, ttl)
  return {1, 1, 'half_open', before, 'half_open', 0, failures, candidate_id}
end

if redis.call('EXISTS', key) == 0 then
  redis.call('HSET', key, 'state', 'closed', 'consecutive_failures', 0)
end
redis.call('EXPIRE', key, ttl)
return {1, 0, 'closed', before, 'closed', 0, failures, ''}
"""


# ARGV: now, probe_id (empty for an ordinary call), TTL
_SUCCESS = r"""
local key = KEYS[1]
local probe_id = ARGV[2]
local ttl = tonumber(ARGV[3])
local state = redis.call('HGET', key, 'state') or 'closed'

if state == 'half_open' and probe_id ~= '' and
   redis.call('HGET', key, 'probe_id') == probe_id then
  redis.call('HSET', key, 'state', 'closed', 'consecutive_failures', 0)
  redis.call('HDEL', key, 'opened_at', 'probe_started_at', 'probe_id')
  redis.call('EXPIRE', key, ttl)
  return {'half_open', 'closed'}
end
if state == 'closed' and probe_id == '' then
  redis.call('HSET', key, 'state', 'closed', 'consecutive_failures', 0)
  redis.call('EXPIRE', key, ttl)
end
return {state, state}
"""


# ARGV: now, failure threshold, probe_id (empty for ordinary calls), TTL
_FAILURE = r"""
local key = KEYS[1]
local now = tonumber(ARGV[1])
local threshold = tonumber(ARGV[2])
local probe_id = ARGV[3]
local ttl = tonumber(ARGV[4])
local state = redis.call('HGET', key, 'state') or 'closed'
local failures = tonumber(redis.call('HGET', key, 'consecutive_failures')) or 0

if state == 'half_open' then
  if probe_id ~= '' and redis.call('HGET', key, 'probe_id') == probe_id then
    redis.call('HSET', key,
      'state', 'open',
      'opened_at', now,
      'consecutive_failures', failures)
    redis.call('HDEL', key, 'probe_started_at', 'probe_id')
    redis.call('EXPIRE', key, ttl)
    return {'half_open', 'open'}
  end
  return {state, state}
end
if state == 'open' then
  return {state, state}
end
if probe_id ~= '' then
  return {state, state}
end

failures = failures + 1
if failures >= threshold then
  redis.call('HSET', key,
    'state', 'open',
    'opened_at', now,
    'consecutive_failures', failures)
  redis.call('HDEL', key, 'probe_started_at', 'probe_id')
  redis.call('EXPIRE', key, ttl)
  return {'closed', 'open'}
end
redis.call('HSET', key,
  'state', 'closed',
  'consecutive_failures', failures)
redis.call('EXPIRE', key, ttl)
return {'closed', 'closed'}
"""


# ARGV: probe_id (empty for ordinary calls), TTL
_RELEASE = r"""
local key = KEYS[1]
local probe_id = ARGV[1]
local ttl = tonumber(ARGV[2])
if probe_id ~= '' and redis.call('HGET', key, 'state') == 'half_open' and
   redis.call('HGET', key, 'probe_id') == probe_id then
  redis.call('HDEL', key, 'probe_started_at', 'probe_id')
  redis.call('EXPIRE', key, ttl)
end
return 1
"""


# ARGV: now, cooldown
_SNAPSHOT = r"""
local key = KEYS[1]
local now = tonumber(ARGV[1])
local cooldown = tonumber(ARGV[2])
local state = redis.call('HGET', key, 'state') or 'closed'
local failures = tonumber(redis.call('HGET', key, 'consecutive_failures')) or 0
local retry_in = false
if state == 'open' then
  local opened_at = tonumber(redis.call('HGET', key, 'opened_at')) or now
  retry_in = math.max(0, cooldown - (now - opened_at))
end
if retry_in ~= false then
  retry_in = string.format('%.17g', retry_in)
end
return {state, failures, retry_in}
"""


class RedisBreakerStore:
    """Redis store; every state transition is atomic per provider."""

    def __init__(self, client):
        self._r = client
        self._acquire = client.register_script(_ACQUIRE)
        self._success = client.register_script(_SUCCESS)
        self._failure = client.register_script(_FAILURE)
        self._release = client.register_script(_RELEASE)
        self._snapshot = client.register_script(_SNAPSHOT)

    @staticmethod
    def _change(before: str, after: str) -> Change:
        return Change(State(before), State(after))

    async def acquire(self, provider: str, cfg: BreakerConfig, now: float) -> Permit:
        candidate_id = uuid4().hex
        result = await self._acquire(
            keys=[breaker_key(provider)],
            args=[
                now,
                cfg.cooldown_seconds,
                cfg.probe_lease_seconds,
                KEY_TTL_SECONDS,
                candidate_id,
            ],
        )
        allowed, probe, _state, before, after, retry_after, _failures, probe_id = result
        probe_id = probe_id or None
        return Permit(
            allowed=bool(int(allowed)),
            probe=bool(int(probe)),
            retry_after=float(retry_after),
            change=self._change(before, after),
            probe_id=probe_id,
        )

    async def record_success(
        self,
        provider: str,
        cfg: BreakerConfig,
        now: float,
        probe_id: str | None,
    ) -> Change:
        result = await self._success(
            keys=[breaker_key(provider)],
            args=[now, probe_id or "", KEY_TTL_SECONDS],
        )
        return self._change(*result)

    async def record_failure(
        self,
        provider: str,
        cfg: BreakerConfig,
        now: float,
        probe_id: str | None,
    ) -> Change:
        result = await self._failure(
            keys=[breaker_key(provider)],
            args=[now, cfg.failure_threshold, probe_id or "", KEY_TTL_SECONDS],
        )
        return self._change(*result)

    async def release(self, provider: str, probe_id: str | None) -> None:
        await self._release(
            keys=[breaker_key(provider)],
            args=[probe_id or "", KEY_TTL_SECONDS],
        )

    async def snapshot(
        self,
        provider: str,
        cfg: BreakerConfig,
        now: float,
    ) -> BreakerSnapshot:
        state, failures, retry_in = await self._snapshot(
            keys=[breaker_key(provider)],
            args=[now, cfg.cooldown_seconds],
        )
        return BreakerSnapshot(
            state=State(state),
            consecutive_failures=int(failures),
            retry_in=None if retry_in is False or retry_in is None else float(retry_in),
        )


class FailOpenBreakerStore:
    """Allow provider calls when Redis is unavailable."""

    def __init__(self, inner):
        self._inner = inner

    async def acquire(self, provider: str, cfg: BreakerConfig, now: float) -> Permit:
        try:
            return await self._inner.acquire(provider, cfg, now)
        except Exception:
            log.exception("breaker store unavailable (acquire) provider=%s; allowing", provider)
            return Permit(True)

    async def record_success(
        self,
        provider: str,
        cfg: BreakerConfig,
        now: float,
        probe_id: str | None,
    ) -> Change:
        try:
            return await self._inner.record_success(provider, cfg, now, probe_id)
        except Exception:
            log.exception("breaker store unavailable (success) provider=%s", provider)
            return Change(State.CLOSED, State.CLOSED)

    async def record_failure(
        self,
        provider: str,
        cfg: BreakerConfig,
        now: float,
        probe_id: str | None,
    ) -> Change:
        try:
            return await self._inner.record_failure(provider, cfg, now, probe_id)
        except Exception:
            log.exception("breaker store unavailable (failure) provider=%s", provider)
            return Change(State.CLOSED, State.CLOSED)

    async def release(self, provider: str, probe_id: str | None) -> None:
        try:
            await self._inner.release(provider, probe_id)
        except Exception:
            log.exception("breaker store unavailable (release) provider=%s", provider)

    async def snapshot(
        self,
        provider: str,
        cfg: BreakerConfig,
        now: float,
    ) -> BreakerSnapshot:
        try:
            return await self._inner.snapshot(provider, cfg, now)
        except Exception:
            log.exception("breaker store unavailable (snapshot) provider=%s", provider)
            # CircuitBreakers.state_name() catches this and reports "unknown".
            raise
