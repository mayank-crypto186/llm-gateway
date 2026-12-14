"""Circuit-breaker integration tests for provider retries and fallback."""
import asyncio
import time

import pytest

from app.breaker import BreakerConfig, InMemoryBreakerStore, State
from app.breaker_store import FailOpenBreakerStore
from app.config import settings
from app.providers.base import ProviderError
from app.resilience import call_with_fallback
from app.router import Target


GEMINI = Target("gemini", "gemini-model")
GROQ = Target("groq", "groq-model")


async def no_sleep(_seconds: float) -> None:
    return None


def configure_breaker(monkeypatch, *, enabled=True, threshold=5, cooldown=30.0):
    monkeypatch.setattr(settings, "breaker_enabled", enabled)
    monkeypatch.setattr(settings, "breaker_failure_threshold", threshold)
    monkeypatch.setattr(settings, "breaker_cooldown_seconds", cooldown)
    monkeypatch.setattr(settings, "breaker_probe_lease_seconds", 10.0)
    return BreakerConfig.from_settings()


async def open_breaker(store, cfg, provider, *, opened_at=None):
    now = time.time() if opened_at is None else opened_at
    for offset in range(cfg.failure_threshold):
        await store.record_failure(provider, cfg, now + offset, None)


class RecordingStore:
    def __init__(self, inner):
        self.inner = inner
        self.events = []

    async def acquire(self, provider, cfg, now):
        self.events.append("acquire")
        return await self.inner.acquire(provider, cfg, now)

    async def record_success(self, provider, cfg, now, probe_id):
        self.events.append(("success", probe_id))
        return await self.inner.record_success(provider, cfg, now, probe_id)

    async def record_failure(self, provider, cfg, now, probe_id):
        self.events.append(("failure", probe_id))
        return await self.inner.record_failure(provider, cfg, now, probe_id)

    async def release(self, provider, probe_id):
        self.events.append(("release", probe_id))
        return await self.inner.release(provider, probe_id)

    async def snapshot(self, provider, cfg, now):
        return await self.inner.snapshot(provider, cfg, now)


@pytest.mark.asyncio
async def test_each_retry_acquires_and_records_before_next_attempt(monkeypatch):
    cfg = configure_breaker(monkeypatch)
    inner = InMemoryBreakerStore()
    store = RecordingStore(inner)
    attempts = 0

    async def attempt(_target):
        nonlocal attempts
        attempts += 1
        store.events.append("attempt")
        if attempts == 1:
            raise ProviderError(503, "provider_error", "temporary", True)
        return "ok"

    result = await call_with_fallback(
        [GROQ],
        attempt,
        breaker_store=store,
        max_retries=1,
        sleep=no_sleep,
        rng=lambda: 0.0,
    )

    assert result == ("ok", GROQ, 0)
    assert store.events == [
        "acquire",
        "attempt",
        ("failure", None),
        "acquire",
        "attempt",
        ("success", None),
    ]
    snapshot = await inner.snapshot("groq", cfg, time.time())
    assert snapshot.consecutive_failures == 0


@pytest.mark.asyncio
async def test_successful_half_open_probe_closes_breaker(monkeypatch):
    cfg = configure_breaker(monkeypatch, threshold=1, cooldown=0.01)
    store = InMemoryBreakerStore()
    await open_breaker(store, cfg, "groq", opened_at=time.time() - 5)

    async def attempt(_target):
        return "ok"

    result = await call_with_fallback([GROQ], attempt, breaker_store=store)

    assert result == ("ok", GROQ, 0)
    snapshot = await store.snapshot("groq", cfg, time.time())
    assert snapshot.state is State.CLOSED
    assert snapshot.consecutive_failures == 0


@pytest.mark.asyncio
async def test_non_counting_error_releases_half_open_probe(monkeypatch):
    cfg = configure_breaker(monkeypatch, threshold=1, cooldown=0.01)
    store = InMemoryBreakerStore()
    await open_breaker(store, cfg, "groq", opened_at=time.time() - 5)

    async def attempt(_target):
        raise ProviderError(
            404, "provider_bad_request", "model not found", False, "groq", 404
        )

    with pytest.raises(ProviderError) as exc:
        await call_with_fallback([GROQ], attempt, breaker_store=store)

    assert exc.value.upstream_status == 404
    state = store._states["groq"]
    assert state.state is State.HALF_OPEN
    assert state.probe_id is None

    replacement = await store.acquire("groq", cfg, time.time())
    assert replacement.allowed and replacement.probe
    assert replacement.probe_id is not None


@pytest.mark.asyncio
async def test_cancellation_releases_half_open_probe(monkeypatch):
    cfg = configure_breaker(monkeypatch, threshold=1, cooldown=0.01)
    store = InMemoryBreakerStore()
    await open_breaker(store, cfg, "groq", opened_at=time.time() - 5)

    async def attempt(_target):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await call_with_fallback([GROQ], attempt, breaker_store=store)

    state = store._states["groq"]
    assert state.state is State.HALF_OPEN
    assert state.probe_id is None
    assert (await store.acquire("groq", cfg, time.time())).allowed


@pytest.mark.asyncio
async def test_open_circuit_error_code_and_no_provider_attempt(monkeypatch):
    cfg = configure_breaker(monkeypatch, threshold=1, cooldown=60.0)
    store = InMemoryBreakerStore()
    await open_breaker(store, cfg, "groq")
    attempts = []

    async def attempt(target):
        attempts.append(target)
        return "unexpected"

    with pytest.raises(ProviderError) as exc:
        await call_with_fallback([GROQ], attempt, breaker_store=store)

    assert exc.value.code == "provider_circuit_open"
    assert exc.value.fallback_eligible
    assert attempts == []


@pytest.mark.asyncio
async def test_open_circuit_falls_back_to_another_provider(monkeypatch):
    cfg = configure_breaker(monkeypatch, threshold=1, cooldown=60.0)
    store = InMemoryBreakerStore()
    await open_breaker(store, cfg, "gemini")
    attempts = []

    async def attempt(target):
        attempts.append(target)
        return "ok"

    result = await call_with_fallback([GEMINI, GROQ], attempt, breaker_store=store)

    assert result == ("ok", GROQ, 1)
    assert attempts == [GROQ]


@pytest.mark.asyncio
async def test_disabled_breaker_keeps_retry_behavior_without_store_calls(monkeypatch):
    configure_breaker(monkeypatch, enabled=False)

    class StoreThatMustNotBeUsed:
        async def acquire(self, *_args):
            raise AssertionError("disabled breaker acquired a permit")

    attempts = 0

    async def attempt(_target):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ProviderError(503, "provider_error", "temporary", True)
        return "ok"

    result = await call_with_fallback(
        [GROQ],
        attempt,
        breaker_store=StoreThatMustNotBeUsed(),
        max_retries=1,
        sleep=no_sleep,
        rng=lambda: 0.0,
    )

    assert result == ("ok", GROQ, 0)
    assert attempts == 2


@pytest.mark.asyncio
async def test_store_errors_remain_fail_open():
    class BrokenStore:
        async def _fail(self, *_args):
            raise ConnectionError("store unavailable")

        acquire = record_success = record_failure = release = snapshot = _fail

    attempts = []

    async def attempt(target):
        attempts.append(target)
        return "ok"

    result = await call_with_fallback(
        [GROQ],
        attempt,
        breaker_store=FailOpenBreakerStore(BrokenStore()),
    )

    assert result == ("ok", GROQ, 0)
    assert attempts == [GROQ]
