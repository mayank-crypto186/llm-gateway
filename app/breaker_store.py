"""Redis implementation of the shared ``BreakerStore`` contract.

The application policy and its public result dataclasses live in ``app.breaker``
on Person A's branch. This module keeps small local result types only so Person
B's branch remains importable until those changes are integrated; when the
shared module is available, all returned objects use its exact classes.
"""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

log = logging.getLogger("gateway.breaker")
KEY_TTL_SECONDS = 3600


class _State(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class _Change:
    before: _State
    after: _State

    @property
    def changed(self) -> bool:
        return self.before is not self.after


@dataclass(frozen=True)
class _Permit:
    allowed: bool
    probe: bool = False
    retry_after: float = 0.0
    change: _Change = field(default_factory=lambda: _Change(_State.CLOSED, _State.CLOSED))


@dataclass(frozen=True)
class _Snapshot:
    state: _State
    consecutive_failures: int
    retry_in: float | None


def _contract_types():
    """Resolve Person A's types lazily, allowing this branch to run standalone."""
    try:
        module = importlib.import_module("app.breaker")
    except ModuleNotFoundError as exc:
        if exc.name != "app.breaker":
            raise
        return _State, _Permit, _Change, _Snapshot, Any
    return module.State, module.Permit, module.Change, module.BreakerSnapshot, module.BreakerConfig


# Resolve names for runtime type introspection as well as method annotations.
State, Permit, Change, BreakerSnapshot, BreakerConfig = _contract_types()


def _key(provider: str) -> str:
    # The shared contract names circuit breaker keys ``cb:{provider}``.
    return f"cb:{provider}"


# All timestamps and durations are seconds supplied by the caller. Redis does
# not consult its own clock, so stores share the caller's clock semantics.
_ACQUIRE = r"""
local key = KEYS[1]
local now = tonumber(ARGV[1])
local cooldown = tonumber(ARGV[2])
local lease = tonumber(ARGV[3])
local ttl = tonumber(ARGV[4])
local state = redis.call('HGET', key, 'state') or 'closed'
local failures = tonumber(redis.call('HGET', key, 'consecutive_failures')) or 0
local before = state
local opened = tonumber(redis.call('HGET', key, 'opened_at'))
local probe_at = tonumber(redis.call('HGET', key, 'probe_started_at'))
local retry = 0

if state == 'open' then
  opened = opened or now
  retry = cooldown - (now - opened)
  if retry > 0 then
    redis.call('EXPIRE', key, ttl)
    return {0, 0, state, before, state, retry, failures, ''}
  end
  state = 'half_open'
  probe_at = nil
elseif state == 'half_open' and probe_at ~= nil then
  retry = lease - (now - probe_at)
  if retry > 0 then
    redis.call('EXPIRE', key, ttl)
    return {0, 0, state, before, state, math.min(retry, cooldown), failures, ''}
  end
  probe_at = nil
end

if state == 'half_open' then
  redis.call('HSET', key, 'state', state, 'consecutive_failures', failures,
    'probe_started_at', now)
  redis.call('HDEL', key, 'opened_at')
  redis.call('EXPIRE', key, ttl)
  return {1, 1, state, before, state, 0, failures, ''}
end

if redis.call('EXISTS', key) == 0 then
  redis.call('HSET', key, 'state', 'closed', 'consecutive_failures', 0)
end
redis.call('EXPIRE', key, ttl)
return {1, 0, 'closed', before, 'closed', 0, failures, ''}
"""

_SUCCESS = r"""
local key = KEYS[1]
local now = tonumber(ARGV[1])
local probe = tonumber(ARGV[2]) == 1
local ttl = tonumber(ARGV[3])
local state = redis.call('HGET', key, 'state') or 'closed'
local failures = tonumber(redis.call('HGET', key, 'consecutive_failures')) or 0

if state == 'half_open' and probe then
  redis.call('HSET', key, 'state', 'closed', 'consecutive_failures', 0)
  redis.call('HDEL', key, 'opened_at', 'probe_started_at')
  redis.call('EXPIRE', key, ttl)
  return {'half_open', 'closed'}
end
if state == 'closed' and not probe then
  redis.call('HSET', key, 'state', 'closed', 'consecutive_failures', 0)
  redis.call('HDEL', key, 'opened_at', 'probe_started_at')
  redis.call('EXPIRE', key, ttl)
end
return {state, state}
"""

_FAILURE = r"""
local key = KEYS[1]
local now = tonumber(ARGV[1])
local threshold = tonumber(ARGV[2])
local probe = tonumber(ARGV[3]) == 1
local ttl = tonumber(ARGV[4])
local state = redis.call('HGET', key, 'state') or 'closed'
local failures = tonumber(redis.call('HGET', key, 'consecutive_failures')) or 0

if state == 'half_open' then
  if probe then
    redis.call('HSET', key, 'state', 'open', 'opened_at', now,
      'consecutive_failures', failures)
    redis.call('HDEL', key, 'probe_started_at')
    redis.call('EXPIRE', key, ttl)
    return {'half_open', 'open'}
  end
  return {state, state}
end
if state == 'open' then
  return {state, state}
end
if probe then
  return {state, state}
end

failures = failures + 1
if failures >= threshold then
  redis.call('HSET', key, 'state', 'open', 'opened_at', now,
    'consecutive_failures', failures)
  redis.call('HDEL', key, 'probe_started_at')
  redis.call('EXPIRE', key, ttl)
  return {'closed', 'open'}
end
redis.call('HSET', key, 'state', 'closed', 'consecutive_failures', failures)
redis.call('EXPIRE', key, ttl)
return {'closed', 'closed'}
"""

_RELEASE = r"""
local key = KEYS[1]
local probe = tonumber(ARGV[1]) == 1
local ttl = tonumber(ARGV[2])
if probe and redis.call('HGET', key, 'state') == 'half_open' then
  redis.call('HDEL', key, 'probe_started_at')
  redis.call('EXPIRE', key, ttl)
end
return 1
"""

_SNAPSHOT = r"""
local key = KEYS[1]
local now = tonumber(ARGV[1])
local cooldown = tonumber(ARGV[2])
local state = redis.call('HGET', key, 'state') or 'closed'
local failures = tonumber(redis.call('HGET', key, 'consecutive_failures')) or 0
local retry = false
if state == 'open' then
  local opened = tonumber(redis.call('HGET', key, 'opened_at')) or now
  retry = math.max(0, cooldown - (now - opened))
end
return {state, failures, retry}
"""


class RedisBreakerStore:
    """Redis implementation with atomic per-provider transitions."""

    def __init__(self, client):
        self._r = client
        self._acquire = client.register_script(_ACQUIRE)
        self._success = client.register_script(_SUCCESS)
        self._failure = client.register_script(_FAILURE)
        self._release = client.register_script(_RELEASE)
        self._snapshot = client.register_script(_SNAPSHOT)
    @staticmethod
    def _change(before, after):
        state_type, _, change_type, _, _ = _contract_types()
        return change_type(state_type(before), state_type(after))

    async def acquire(self, provider: str, cfg: BreakerConfig, now: float) -> Permit:
        state_type, permit_type, _, _, _ = _contract_types()
        result = await self._acquire(
            keys=[_key(provider)],
            args=[now, cfg.cooldown_seconds, cfg.probe_lease_seconds, KEY_TTL_SECONDS],
        )
        allowed, probe, state, before, after, retry, _failures, _unused = result
        return permit_type(
            bool(int(allowed)), bool(int(probe)), float(retry),
            self._change(before, after),
        )

    async def record_success(
        self, provider: str, cfg: BreakerConfig, now: float, probe: bool
    ) -> Change:
        result = await self._success(
            keys=[_key(provider)],
            args=[now, int(probe), KEY_TTL_SECONDS],
        )
        return self._change(*result)

    async def record_failure(
        self, provider: str, cfg: BreakerConfig, now: float, probe: bool
    ) -> Change:
        result = await self._failure(
            keys=[_key(provider)],
            args=[now, cfg.failure_threshold, int(probe), KEY_TTL_SECONDS],
        )
        return self._change(*result)

    async def release(self, provider: str, probe: bool) -> None:
        await self._release(keys=[_key(provider)], args=[int(probe), KEY_TTL_SECONDS])

    async def snapshot(
        self, provider: str, cfg: BreakerConfig, now: float
    ) -> BreakerSnapshot:
        state_type, _, _, snapshot_type, _ = _contract_types()
        state, failures, retry = await self._snapshot(
            keys=[_key(provider)], args=[now, cfg.cooldown_seconds]
        )
        return snapshot_type(
            state_type(state), int(failures),
            None if retry is False or retry is None else float(retry)
        )


class FailOpenBreakerStore:
    """Allow calls through when Redis is unavailable; log storage failures."""

    def __init__(self, inner):
        self._inner = inner

    async def acquire(self, provider: str, cfg: BreakerConfig, now: float) -> Permit:
        try:
            return await self._inner.acquire(provider, cfg, now)
        except Exception:
            log.exception("breaker store unavailable (acquire) provider=%s; allowing", provider)
            _, permit_type, _, _, _ = _contract_types()
            return permit_type(True)

    async def record_success(
        self, provider: str, cfg: BreakerConfig, now: float, probe: bool
    ) -> Change:
        try:
            return await self._inner.record_success(provider, cfg, now, probe)
        except Exception:
            log.exception("breaker store unavailable (success) provider=%s", provider)
            return self._unchanged()

    async def record_failure(
        self, provider: str, cfg: BreakerConfig, now: float, probe: bool
    ) -> Change:
        try:
            return await self._inner.record_failure(provider, cfg, now, probe)
        except Exception:
            log.exception("breaker store unavailable (failure) provider=%s", provider)
            return self._unchanged()

    async def release(self, provider: str, probe: bool) -> None:
        try:
            await self._inner.release(provider, probe)
        except Exception:
            log.exception("breaker store unavailable (release) provider=%s", provider)

    async def snapshot(
        self, provider: str, cfg: BreakerConfig, now: float
    ) -> BreakerSnapshot:
        try:
            return await self._inner.snapshot(provider, cfg, now)
        except Exception:
            log.exception("breaker store unavailable (snapshot) provider=%s", provider)
            # CircuitBreakers.state_name() maps this failure to "unknown".
            raise

    @staticmethod
    def _unchanged():
        state_type, _, change_type, _, _ = _contract_types()
        return change_type(state_type.CLOSED, state_type.CLOSED)
