"""Provider credentials, local leases and shared Redis cooldowns.

Reservations and releases are synchronous within one event loop. Redis uses
stable fingerprints so rotating the configured list never moves a cooldown
to a different credential. Only display IDs appear in diagnostics.
"""
import hashlib
import logging
import math
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from uuid import uuid4

from redis import exceptions as redis_errors

from app.redis_client import keycooldown_key, provider_ratelimit_key

log = logging.getLogger("gateway.provider_keys")

MAX_COOLDOWN_S = 3600
INVALID_KEY_COOLDOWN_S = 3600
DEFAULT_COOLDOWN_S = 30
_REDIS_ERRORS = (redis_errors.RedisError, ConnectionError, TimeoutError)
# Concurrent short 429s must not shorten an existing invalid-key cooldown.
_EXTEND = """
local ttl = redis.call('PTTL', KEYS[1])
if ttl == -2 or (ttl >= 0 and ttl < tonumber(ARGV[1])) then
    redis.call('SET', KEYS[1], '1', 'PX', ARGV[1])
end
return 1
"""


class RpmUnavailable(Exception):
    """Provider quota enforcement could not establish admission."""


def _rpm_failure(exc: Exception) -> RpmUnavailable:
    if isinstance(exc, (redis_errors.AuthenticationError, redis_errors.AuthorizationError,
                        redis_errors.NoPermissionError)):
        reason = "access denied"
    elif isinstance(exc, (redis_errors.ConnectionError, redis_errors.TimeoutError, ConnectionError, TimeoutError)):
        reason = "connection unavailable"
    else:
        reason = "configuration or script failure"
    log.error("Provider RPM check failed: %s", reason)
    return RpmUnavailable("Provider RPM check failed: " + reason)


# One atomic script. Preflight expiry and deletion on an absent probe key:
# Redis does not roll back earlier writes when a later ACL check fails.
_RPM_PROBE = """
if redis.call('EXISTS', KEYS[1]) ~= 0 then return 0 end
local clock = redis.call('TIME')
redis.call('HMGET', KEYS[1], 'units', 'ts')
redis.call('EXPIRE', KEYS[1], 10)
redis.call('DEL', KEYS[1])
redis.call('HSET', KEYS[1], 'units', '1', 'ts', clock[1])
local expiry = redis.pcall('EXPIRE', KEYS[1], 10)
local ttl = redis.pcall('PTTL', KEYS[1])
local removed = redis.call('DEL', KEYS[1])
if expiry ~= 1 or type(ttl) ~= 'number' or ttl <= 0 then return 0 end
return removed
"""


async def verify_rpm_redis(redis, provider: str) -> None:
    """Exercise the admission commands without charging a credential."""
    token = "probe:" + uuid4().hex
    try:
        probe = redis.register_script(_RPM_PROBE)
        if not callable(probe) or await probe(keys=[provider_ratelimit_key(provider, token)]) != 1:
            raise ValueError("Invalid Redis script capability")
        if await redis.pttl(keycooldown_key(provider, token)) != -2:
            raise ValueError("Invalid Redis cooldown probe")
    except _REDIS_ERRORS + (AttributeError, TypeError, ValueError) as exc:
        raise _rpm_failure(exc) from None


class NoKeyAvailable(Exception):
    def __init__(self, provider: str, retry_after_s: float):
        super().__init__(f"no API key available for {provider}; retry in about {retry_after_s:.0f}s")
        self.provider = provider
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class ProviderKey:
    id: str
    secret: str = field(repr=False)          # never shown in repr(), logs or error messages
    rpm: int | None = None                   # the provider's per-minute limit for this key, if known

    def __post_init__(self):
        if not self.secret or any(not 33 <= ord(c) <= 126 for c in self.secret):
            raise ValueError("Invalid provider credential format")
        if self.rpm is not None and (type(self.rpm) is not int or not 1 <= self.rpm < 2**31):
            raise ValueError("Invalid provider RPM")

    @property
    def storage_id(self) -> str:
        return hashlib.sha256(self.secret.encode()).hexdigest()

    def __str__(self) -> str:
        return self.id


def load_provider_keys(provider: str, env_value: str | None, rpm: int | None = None) -> list[ProviderKey]:
    """Parse 'key1,key2, key3' (for example the GROQ_API_KEYS environment variable) into ProviderKeys."""
    seen, keys = set(), []
    for raw in re.split(r"[,\s]+", env_value or ""):
        if raw and raw not in seen:
            seen.add(raw)
            keys.append(ProviderKey(f"{provider}-{len(keys) + 1}", raw, rpm))
    if not keys:
        raise ValueError(f"no API keys configured for {provider}")
    return keys


class KeyLease:
    def __init__(self, pool: "KeyPool", key: ProviderKey):
        self._pool, self.key, self._released = pool, key, False

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.release()
        return False

    def release(self) -> None:
        if not self._released:                 # safe to call twice
            self._released = True
            self._pool._in_flight[self.key.id] -= 1

    async def mark_rate_limited(self, retry_after_s: float | str | None = None) -> float:
        """The provider answered 429: rest this key for as long as it asked (or a default)."""
        try:
            seconds = float(retry_after_s) if retry_after_s is not None else DEFAULT_COOLDOWN_S
        except (TypeError, ValueError, OverflowError):
            seconds = DEFAULT_COOLDOWN_S
        if not math.isfinite(seconds) or seconds < 0:
            seconds = DEFAULT_COOLDOWN_S
        self._pool._stats[self.key.id]["rate_limited"] += 1
        seconds = max(0.05, min(seconds, MAX_COOLDOWN_S))
        await self._pool._start_cooldown(self.key, seconds)
        return seconds

    async def mark_invalid(self) -> None:
        """The provider answered 401/403: the key is revoked or wrong. Rest it for an hour and shout about it."""
        log.error("provider key rejected as invalid", extra={"provider": self._pool.provider, "provider_key_id": self.key.id})
        self._pool._stats[self.key.id]["invalid"] += 1
        await self._pool._start_cooldown(self.key, INVALID_KEY_COOLDOWN_S)


class PoolAvailability:
    """Live health view. Holds only display IDs, deadlines and the pool clock.

    Health reads are synchronous and never refresh Redis or decide admission.
    """

    def __init__(self, ids, clock):
        self._ids = tuple(ids)
        self._clock = clock
        self.cooldowns: dict[str, float] = {}
        self.persistent: dict[str, object] = {}
        self.rpm_until: dict[str, float] = {}
        self._rpm_turns: dict[str, int] = {}

    def record_rpm(self, key_id: str, turn: int, until: float | None) -> None:
        """Order completed predictions by reservation, even after recovery."""
        if turn <= self._rpm_turns.get(key_id, 0):
            return
        self._rpm_turns[key_id] = turn
        if until is None:
            self.rpm_until.pop(key_id, None)
        else:
            self.rpm_until[key_id] = until

    def wait_s(self, *, include_rpm: bool = True) -> float:
        now = self._clock()
        earliest = min(
            (max(self.cooldowns.get(k, now), self.rpm_until.get(k, now) if include_rpm else now)
             for k in self._ids if k not in self.persistent),
            default=math.inf,
        )
        return max(0.0, earliest - now)


class KeyPool:
    def __init__(self, provider: str, keys: list[ProviderKey], strategy: str = "least_loaded", redis=None,
                 limiter=None, clock=time.monotonic):
        if not keys:
            raise ValueError("a KeyPool needs at least one key")
        if len({k.id for k in keys}) != len(keys):
            raise ValueError("key ids must be unique")
        if len({k.secret for k in keys}) != len(keys):
            raise ValueError("duplicate provider credentials")
        if strategy not in ("least_loaded", "round_robin"):
            raise ValueError("strategy must be 'least_loaded' or 'round_robin'")
        self.provider, self.keys, self.strategy = provider, list(keys), strategy
        self._redis, self._limiter, self._clock = redis, limiter, clock
        self._in_flight = {k.id: 0 for k in keys}
        self.availability = PoolAvailability(self._in_flight, clock)
        self._local_cooldown = self.availability.cooldowns
        self._persistent = self.availability.persistent
        self._stats = {k.id: {"requests": 0, "rate_limited": 0, "invalid": 0} for k in keys}
        self._sequence = 0
        self._last_admitted = {k.id: 0 for k in keys}
        self._pending = {k.id: set() for k in keys}

    def bind_redis(self, redis, limiter):
        """Borrow the gateway client for this lifespan without owning its shutdown."""
        self._redis, self._limiter = redis, limiter

    def cooldown_wait_s(self) -> float:
        """Earliest local eligibility, or infinity until persistent quarantine clears."""
        return self.availability.wait_s(include_rpm=False)

    # ---- choosing a key ----

    @asynccontextmanager
    async def lease(self):
        lease = await self.acquire()
        try:
            yield lease
        finally:
            lease.release()

    async def acquire(self) -> KeyLease:
        await self._refresh_cooldowns()
        waits = []
        tried = set()
        while len(tried) < len(self.keys):
            # Other admissions may have completed while a prediction was pending.
            key = next(k for k in self._ordered() if k.id not in tried)
            tried.add(key.id)
            if key.id in self._persistent:
                waits.append(DEFAULT_COOLDOWN_S)
                continue
            left = self._local_cooldown.get(key.id, 0) - self._clock()
            if left > 0:
                waits.append(left)
                continue
            lease = KeyLease(self, key)
            self._in_flight[key.id] += 1
            # Reserve a turn synchronously. A failed turn disappears in finally.
            self._sequence += 1
            turn = self._sequence
            self._pending[key.id].add(turn)
            admitted = False
            try:
                if key.rpm:
                    # Estimate from prediction start so delayed delivery cannot
                    # restart the wait. Admission still uses this request's decision.
                    started = self._clock()
                    decision = await self._predicted_limit(key)
                    if not decision.allowed:
                        wait = max(1, decision.retry_after_s)
                        self.availability.record_rpm(key.id, turn, started + wait)
                        waits.append(wait)
                        continue
                    self.availability.record_rpm(key.id, turn, None)
                    # Observe peer cooldowns through this final PTTL snapshot.
                    # Dispatch is not atomic with Redis: later cooldowns can race it.
                    if self._redis is not None:
                        observed = self._persistent.get(key.id)
                        try:
                            ms = await self._redis.pttl(keycooldown_key(self.provider, key.storage_id))
                        except _REDIS_ERRORS as exc:
                            raise _rpm_failure(exc) from None
                        else:
                            self._remember(key, ms, observed)
                    if key.id in self._persistent:
                        waits.append(DEFAULT_COOLDOWN_S)
                        continue
                    left = self._local_cooldown.get(key.id, 0) - self._clock()
                    if left > 0:
                        waits.append(left)
                        continue
                self._stats[key.id]["requests"] += 1
                self._last_admitted[key.id] = max(turn, self._last_admitted[key.id])
                admitted = True
                return lease
            finally:
                self._pending[key.id].remove(turn)
                if not admitted:
                    lease.release()
        raise NoKeyAvailable(self.provider, min(waits))

    def _ordered(self) -> list[ProviderKey]:
        def priority(key: ProviderKey):
            # Rotate least recently scheduled first, independent of completion order.
            load = self._in_flight[key.id] if self.strategy == "least_loaded" else 0
            last = max(self._last_admitted[key.id], max(self._pending[key.id], default=0))
            return load, last

        return sorted(self.keys, key=priority)

    async def _predicted_limit(self, key: ProviderKey):
        check = getattr(self._limiter, "check_provider", None)
        if not callable(check):
            raise RpmUnavailable("Provider RPM limiter is not configured")
        try:
            decision = await check(self.provider, key.storage_id, key.rpm)
        except _REDIS_ERRORS + (ValueError,) as exc:
            raise _rpm_failure(exc) from None
        if type(getattr(decision, "allowed", None)) is not bool:
            raise RpmUnavailable("Invalid provider RPM decision")
        return decision

    # ---- cooldowns (Redis, shared by every instance; memory as a fallback) ----

    def _remember(self, key: ProviderKey, ms: int, observed: object | None) -> None:
        if ms == -1:
            self._persistent[key.id] = object()
            return
        if ms < -2:
            raise ValueError("Invalid Redis cooldown TTL")
        # Only a successful read started after the latest quarantine can clear it.
        # Overlapping reads cannot establish Redis execution order, so retain
        # conflicting quarantine evidence until a subsequent read confirms removal.
        if observed is not None and self._persistent.get(key.id) is observed:
            del self._persistent[key.id]
        if ms == -2:  # absent
            return
        seconds = max(1, ms) / 1000
        self._local_cooldown[key.id] = max(self._local_cooldown.get(key.id, 0), self._clock() + seconds)

    async def _refresh_cooldowns(self) -> None:
        # Remember cooldowns learned from peers through a subsequent outage.
        if self._redis is not None:
            try:
                pipe = self._redis.pipeline()
                for k in self.keys:
                    pipe.pttl(keycooldown_key(self.provider, k.storage_id))
                observed = self._persistent.copy()
                ttls = await pipe.execute()
                for k, ms in zip(self.keys, ttls, strict=True):
                    self._remember(k, ms, observed.get(k.id))
            except _REDIS_ERRORS as exc:
                log.warning("provider key cooldowns unavailable, using local state", extra={"error": type(exc).__name__})

    async def _start_cooldown(self, key: ProviderKey, seconds: float) -> None:
        self._local_cooldown[key.id] = max(self._local_cooldown.get(key.id, 0), self._clock() + seconds)
        log.warning("provider key resting", extra={"provider": self.provider, "provider_key_id": key.id,
                                                    "seconds": round(seconds, 1)})
        if self._redis is not None:
            try:
                await self._redis.eval(_EXTEND, 1, keycooldown_key(self.provider, key.storage_id),
                                       math.ceil(seconds * 1000))
            except _REDIS_ERRORS as exc:
                log.warning("could not share the cooldown through Redis", extra={"error": type(exc).__name__})

    def stats(self) -> dict:
        return {kid: {**s, "in_flight": self._in_flight[kid]} for kid, s in self._stats.items()}
