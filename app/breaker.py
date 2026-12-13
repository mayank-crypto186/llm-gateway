"""Circuit breaker: stop sending requests to a provider that keeps failing.

CLOSED     normal operation; consecutive provider failures are counted.
OPEN       after `failure_threshold` consecutive failures: calls are rejected at
           once (no network call) until `cooldown_seconds` have passed.
HALF_OPEN  after the cooldown: exactly one probe call is let through. Success
           closes the circuit; failure reopens it with a fresh cooldown.

State lives in a BreakerStore. The in-memory store below is per process; a Redis
store implements the same protocol so all instances share one view. Times are
wall-clock seconds (time.time) so they mean the same on every instance.
"""

import logging
import math
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import AsyncIterator, Awaitable, Callable, Protocol, TypeVar

from app.config import settings
from app.providers.base import ProviderError

logger = logging.getLogger("gateway.breaker")

T = TypeVar("T")


class State(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class BreakerConfig:
    enabled: bool = True
    failure_threshold: int = 5
    cooldown_seconds: float = 30.0
    probe_lease_seconds: float = 90.0

    def __post_init__(self):
        if self.failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if self.cooldown_seconds <= 0:
            raise ValueError("cooldown_seconds must be positive")
        if self.probe_lease_seconds <= 0:
            raise ValueError("probe_lease_seconds must be positive")

    @classmethod
    def from_settings(cls) -> "BreakerConfig":
        return cls(
            enabled=settings.breaker_enabled,
            failure_threshold=settings.breaker_failure_threshold,
            cooldown_seconds=settings.breaker_cooldown_seconds,
            probe_lease_seconds=settings.breaker_probe_lease_seconds,
        )


@dataclass(frozen=True)
class BreakerState:
    state: State = State.CLOSED
    consecutive_failures: int = 0
    opened_at: float | None = None
    probe_started_at: float | None = None  # set while a half-open probe is in flight


@dataclass(frozen=True)
class Change:
    before: State
    after: State

    @property
    def changed(self) -> bool:
        return self.before is not self.after


def _same(s: BreakerState) -> Change:
    return Change(s.state, s.state)


@dataclass(frozen=True)
class Permit:
    allowed: bool
    probe: bool = False
    retry_after: float = 0.0
    change: Change = field(default_factory=lambda: Change(State.CLOSED, State.CLOSED))


@dataclass(frozen=True)
class BreakerSnapshot:
    state: State
    consecutive_failures: int
    retry_in: float | None  # seconds until a probe is allowed, when open


# ---------- the state machine (pure functions) ----------
def step_acquire(
    s: BreakerState, cfg: BreakerConfig, now: float
) -> tuple[BreakerState, Permit]:
    if s.state is State.OPEN:
        opened_at = s.opened_at if s.opened_at is not None else now
        remaining = cfg.cooldown_seconds - (now - opened_at)
        if remaining > 0:
            return s, Permit(False, False, remaining, _same(s))
        entered = replace(s, state=State.HALF_OPEN, probe_started_at=None)
    else:
        entered = s

    if entered.state is State.HALF_OPEN:
        if entered.probe_started_at is not None:
            lease_left = cfg.probe_lease_seconds - (now - entered.probe_started_at)
            if lease_left > 0:  # a probe is in flight: wait for it
                return entered, Permit(
                    False,
                    False,
                    min(lease_left, cfg.cooldown_seconds),
                    Change(s.state, entered.state),
                )
            # the probe was lost (for example its instance died): allow a new one
        probing = replace(entered, probe_started_at=now)
        return probing, Permit(True, True, 0.0, Change(s.state, State.HALF_OPEN))

    return entered, Permit(True, False, 0.0, _same(entered))


def step_success(
    s: BreakerState, cfg: BreakerConfig, now: float, probe: bool
) -> tuple[BreakerState, Change]:
    if s.state is State.HALF_OPEN:
        if probe:
            return BreakerState(), Change(State.HALF_OPEN, State.CLOSED)
        return s, _same(s)  # a stale result from before the circuit opened
    if s.state is State.CLOSED and not probe:
        return replace(s, consecutive_failures=0), _same(s)
    return s, _same(s)


def step_failure(
    s: BreakerState, cfg: BreakerConfig, now: float, probe: bool
) -> tuple[BreakerState, Change]:
    if s.state is State.HALF_OPEN:
        if probe:
            reopened = replace(
                s, state=State.OPEN, opened_at=now, probe_started_at=None
            )
            return reopened, Change(State.HALF_OPEN, State.OPEN)
        return s, _same(s)
    if s.state is State.CLOSED and not probe:
        failures = s.consecutive_failures + 1
        if failures >= cfg.failure_threshold:
            opened = BreakerState(State.OPEN, failures, now, None)
            return opened, Change(State.CLOSED, State.OPEN)
        return replace(s, consecutive_failures=failures), _same(s)
    return s, _same(s)  # already open: do not extend the cooldown


def step_release(s: BreakerState, probe: bool) -> BreakerState:
    """A call ended without a verdict (client error, cancellation): free the probe slot."""
    if probe and s.state is State.HALF_OPEN:
        return replace(s, probe_started_at=None)
    return s


def make_snapshot(s: BreakerState, cfg: BreakerConfig, now: float) -> BreakerSnapshot:
    retry_in = None
    if s.state is State.OPEN and s.opened_at is not None:
        retry_in = max(0.0, cfg.cooldown_seconds - (now - s.opened_at))
    return BreakerSnapshot(s.state, s.consecutive_failures, retry_in)


# ---------- stores ----------
class BreakerStore(Protocol):
    """Every method must be atomic per provider. `now` is supplied by the caller."""

    async def acquire(self, provider: str, cfg: BreakerConfig, now: float) -> Permit: ...

    async def record_success(
        self, provider: str, cfg: BreakerConfig, now: float, probe: bool
    ) -> Change: ...

    async def record_failure(
        self, provider: str, cfg: BreakerConfig, now: float, probe: bool
    ) -> Change: ...

    async def release(self, provider: str, probe: bool) -> None: ...

    async def snapshot(
        self, provider: str, cfg: BreakerConfig, now: float
    ) -> BreakerSnapshot: ...


class InMemoryBreakerStore:
    """Per-process state. Atomic because no method awaits between read and write."""

    def __init__(self) -> None:
        self._states: dict[str, BreakerState] = {}

    def _get(self, provider: str) -> BreakerState:
        return self._states.get(provider, BreakerState())

    async def acquire(self, provider, cfg, now) -> Permit:
        new, permit = step_acquire(self._get(provider), cfg, now)
        self._states[provider] = new
        return permit

    async def record_success(self, provider, cfg, now, probe) -> Change:
        new, change = step_success(self._get(provider), cfg, now, probe)
        self._states[provider] = new
        return change

    async def record_failure(self, provider, cfg, now, probe) -> Change:
        new, change = step_failure(self._get(provider), cfg, now, probe)
        self._states[provider] = new
        return change

    async def release(self, provider, probe) -> None:
        self._states[provider] = step_release(self._get(provider), probe)

    async def snapshot(self, provider, cfg, now) -> BreakerSnapshot:
        return make_snapshot(self._get(provider), cfg, now)


# ---------- the breaker used by the app ----------
class CircuitBreakers:
    def __init__(
        self,
        store: BreakerStore | None = None,
        config: BreakerConfig | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.store: BreakerStore = store or InMemoryBreakerStore()
        self.config = config or BreakerConfig.from_settings()
        self.clock = clock

    # --- internals (a store failure never breaks a request: fail open) ---
    def _log(self, provider: str, change: Change) -> None:
        if not change.changed:
            return
        if change.after is State.OPEN:
            logger.warning(
                "breaker_opened provider=%s previous=%s threshold=%d cooldown=%.0fs",
                provider, change.before.value,
                self.config.failure_threshold, self.config.cooldown_seconds,
            )
        elif change.after is State.HALF_OPEN:
            logger.info("breaker_half_open provider=%s probing", provider)
        else:
            logger.info(
                "breaker_closed provider=%s previous=%s", provider, change.before.value
            )

    async def _acquire(self, provider: str) -> Permit:
        try:
            permit = await self.store.acquire(provider, self.config, self.clock())
        except Exception:
            logger.exception("breaker store failed (acquire) provider=%s; allowing", provider)
            return Permit(True)
        self._log(provider, permit.change)
        if not permit.allowed:
            wait = max(1, math.ceil(permit.retry_after))
            raise ProviderError(
                503,
                "provider_circuit_open",
                f"{provider} is temporarily unavailable (circuit open); retry in about {wait}s",
                False,
                provider,
                retry_after=permit.retry_after,
            )
        return permit

    async def _record(self, provider: str, permit: Permit, ok: bool) -> None:
        try:
            record = self.store.record_success if ok else self.store.record_failure
            change = await record(provider, self.config, self.clock(), permit.probe)
        except Exception:
            logger.exception("breaker store failed (record) provider=%s", provider)
            return
        self._log(provider, change)

    async def _release(self, provider: str, permit: Permit) -> None:
        try:
            await self.store.release(provider, permit.probe)
        except Exception:
            logger.exception("breaker store failed (release) provider=%s", provider)

    # --- public API ---
    @asynccontextmanager
    async def guard(self, provider: str) -> AsyncIterator[None]:
        """Wrap one provider call.

        Raises ProviderError(provider_circuit_open) without running the body when
        the circuit is open. Otherwise the body's outcome is recorded: success,
        a failure that counts against the provider, or no verdict (client
        errors, cancellations and bugs just free the half-open probe slot).
        """
        if not self.config.enabled:
            yield
            return
        permit = await self._acquire(provider)
        try:
            yield
        except ProviderError as err:
            if err.counts_against_provider:
                await self._record(provider, permit, ok=False)
            else:
                await self._release(provider, permit)
            raise
        except BaseException:
            await self._release(provider, permit)
            raise
        else:
            await self._record(provider, permit, ok=True)

    def wrap(self, attempt: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        """Return `attempt(target)` guarded by that target's provider breaker."""

        async def guarded_attempt(target):
            async with self.guard(target.provider):
                return await attempt(target)

        return guarded_attempt

    async def snapshot(self, provider: str) -> BreakerSnapshot:
        return await self.store.snapshot(provider, self.config, self.clock())

    async def state_name(self, provider: str) -> str:
        """For the status page: closed, open, half_open, disabled or unknown."""
        if not self.config.enabled:
            return "disabled"
        try:
            return (await self.snapshot(provider)).state.value
        except Exception:
            return "unknown"


def guarded(breakers: CircuitBreakers | None, attempt):
    """`attempt` guarded by the breakers, or unchanged when there are none."""
    return attempt if breakers is None else breakers.wrap(attempt)