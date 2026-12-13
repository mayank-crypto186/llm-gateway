import asyncio
import logging

import pytest

from app.breaker import (
    BreakerConfig,
    CircuitBreakers,
    InMemoryBreakerStore,
    State,
)
from app.config import settings
from app.providers.base import ProviderError
from app.resilience import call_with_fallback
from app.router import Target

CFG = BreakerConfig(failure_threshold=3, cooldown_seconds=30.0, probe_lease_seconds=90.0)


class FakeClock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def no_sleep(seconds: float) -> None:
    return None


# ---------- store contract: run against every store implementation ----------
# Person B: add the Redis store here so it must behave exactly like this one.
STORE_FACTORIES = {"memory": InMemoryBreakerStore}


@pytest.fixture(params=list(STORE_FACTORIES))
def store(request):
    return STORE_FACTORIES[request.param]()


async def fail(store, provider="p", now=0.0, probe=False):
    return await store.record_failure(provider, CFG, now, probe)


async def open_circuit(store, provider="p", now=0.0):
    for _ in range(CFG.failure_threshold):
        await fail(store, provider, now)


@pytest.mark.asyncio
async def test_closed_breaker_allows_calls(store):
    permit = await store.acquire("p", CFG, 0.0)
    assert permit.allowed and not permit.probe


@pytest.mark.asyncio
async def test_opens_after_threshold_consecutive_failures(store):
    for i in range(2):
        assert not (await fail(store, now=float(i))).changed
    change = await fail(store, now=2.0)
    assert (change.before, change.after) == (State.CLOSED, State.OPEN)
    permit = await store.acquire("p", CFG, 3.0)
    assert not permit.allowed
    assert 0 < permit.retry_after <= 30.0


@pytest.mark.asyncio
async def test_success_resets_the_failure_streak(store):
    await fail(store)
    await fail(store)
    await store.record_success("p", CFG, 0.0, False)
    await fail(store)
    await fail(store)
    assert (await store.acquire("p", CFG, 0.0)).allowed  # only 2 in a row


@pytest.mark.asyncio
async def test_after_the_cooldown_exactly_one_probe_is_allowed(store):
    await open_circuit(store, now=0.0)
    assert not (await store.acquire("p", CFG, 29.0)).allowed
    probe = await store.acquire("p", CFG, 30.0)
    assert probe.allowed and probe.probe
    assert (probe.change.before, probe.change.after) == (State.OPEN, State.HALF_OPEN)
    assert not (await store.acquire("p", CFG, 30.5)).allowed


@pytest.mark.asyncio
async def test_probe_success_closes_the_circuit(store):
    await open_circuit(store, now=0.0)
    await store.acquire("p", CFG, 30.0)
    change = await store.record_success("p", CFG, 31.0, True)
    assert (change.before, change.after) == (State.HALF_OPEN, State.CLOSED)
    permit = await store.acquire("p", CFG, 31.0)
    assert permit.allowed and not permit.probe
    snap = await store.snapshot("p", CFG, 31.0)
    assert (snap.state, snap.consecutive_failures) == (State.CLOSED, 0)


@pytest.mark.asyncio
async def test_probe_failure_reopens_with_a_fresh_cooldown(store):
    await open_circuit(store, now=0.0)
    await store.acquire("p", CFG, 30.0)
    change = await fail(store, now=31.0, probe=True)
    assert (change.before, change.after) == (State.HALF_OPEN, State.OPEN)
    assert not (await store.acquire("p", CFG, 60.0)).allowed  # cooldown runs to 61
    assert (await store.acquire("p", CFG, 61.0)).probe


@pytest.mark.asyncio
async def test_releasing_a_probe_frees_the_slot(store):
    await open_circuit(store, now=0.0)
    await store.acquire("p", CFG, 30.0)
    await store.release("p", True)
    again = await store.acquire("p", CFG, 30.1)
    assert again.allowed and again.probe


@pytest.mark.asyncio
async def test_stale_results_are_ignored(store):
    await open_circuit(store, now=0.0)
    await fail(store, now=20.0)  # late failure while open must not extend the cooldown
    assert (await store.acquire("p", CFG, 30.0)).probe
    assert not (await fail(store, now=31.0)).changed  # non-probe result while half-open
    assert not (await store.record_success("p", CFG, 31.0, False)).changed


@pytest.mark.asyncio
async def test_a_lost_probe_is_replaced_after_the_lease(store):
    await open_circuit(store, now=0.0)
    await store.acquire("p", CFG, 30.0)  # probe that never reports back
    assert not (await store.acquire("p", CFG, 100.0)).allowed  # lease runs to 120
    assert (await store.acquire("p", CFG, 121.0)).probe


@pytest.mark.asyncio
async def test_providers_are_independent(store):
    await open_circuit(store, provider="gemini", now=0.0)
    assert not (await store.acquire("gemini", CFG, 1.0)).allowed
    assert (await store.acquire("groq", CFG, 1.0)).allowed


@pytest.mark.asyncio
async def test_snapshot_reports_state_and_time_to_probe(store):
    await open_circuit(store, now=0.0)
    snap = await store.snapshot("p", CFG, 10.0)
    assert snap.state is State.OPEN
    assert snap.consecutive_failures == 3
    assert snap.retry_in == pytest.approx(20.0)


# ---------- the breaker used by the app ----------
def make_breakers(**overrides):
    clock = FakeClock()
    cfg = BreakerConfig(
        **{
            "failure_threshold": 3,
            "cooldown_seconds": 30.0,
            "probe_lease_seconds": 90.0,
            **overrides,
        }
    )
    return CircuitBreakers(config=cfg, clock=clock), clock


def provider_failure():
    return ProviderError(502, "provider_error", "boom", True, "p", 503)


def client_error():
    return ProviderError(400, "unsupported_message_role", "bad", False, "p")


async def call(breakers, error=None, provider="p"):
    """Run one guarded call that raises `error`, or succeeds."""
    async with breakers.guard(provider):
        if error is not None:
            raise error
        return "ok"


async def trip(breakers, provider="p"):
    for _ in range(breakers.config.failure_threshold):
        with pytest.raises(ProviderError):
            await call(breakers, provider_failure(), provider)


@pytest.mark.asyncio
async def test_provider_failures_open_the_circuit():
    breakers, _ = make_breakers()
    await trip(breakers)
    ran = []
    with pytest.raises(ProviderError) as exc:
        async with breakers.guard("p"):
            ran.append(1)
    err = exc.value
    assert not ran  # the call never ran
    assert (err.status_code, err.code, err.retryable) == (503, "provider_circuit_open", False)
    assert err.provider == "p"
    assert 0 < err.retry_after <= 30.0
    assert err.fallback_eligible is True
    assert err.counts_against_provider is False
    assert err.to_dict()["error"]["type"] == "api_error"


@pytest.mark.asyncio
async def test_client_errors_never_open_the_circuit():
    breakers, _ = make_breakers()
    for _ in range(10):
        with pytest.raises(ProviderError):
            await call(breakers, client_error())
    snap = await breakers.snapshot("p")
    assert snap.state is State.CLOSED
    assert snap.consecutive_failures == 0


@pytest.mark.asyncio
async def test_a_client_error_does_not_reset_a_failure_streak():
    breakers, _ = make_breakers()
    for error in (provider_failure(), provider_failure(), client_error(), provider_failure()):
        with pytest.raises(ProviderError):
            await call(breakers, error)
    assert (await breakers.snapshot("p")).state is State.OPEN


@pytest.mark.asyncio
async def test_cancellation_and_bugs_are_not_counted():
    breakers, _ = make_breakers()
    for _ in range(5):
        with pytest.raises(asyncio.CancelledError):
            await call(breakers, asyncio.CancelledError())
        with pytest.raises(ValueError):
            await call(breakers, ValueError("bug"))
    snap = await breakers.snapshot("p")
    assert (snap.state, snap.consecutive_failures) == (State.CLOSED, 0)


@pytest.mark.asyncio
async def test_a_probe_that_ends_in_a_client_error_frees_the_slot():
    breakers, clock = make_breakers()
    await trip(breakers)
    clock.advance(30)
    with pytest.raises(ProviderError):
        await call(breakers, client_error())  # the probe, with no verdict
    assert await call(breakers) == "ok"  # next call is the probe, and it closes the circuit
    assert (await breakers.snapshot("p")).state is State.CLOSED


@pytest.mark.asyncio
async def test_a_failed_probe_reopens_the_circuit():
    breakers, clock = make_breakers()
    await trip(breakers)
    clock.advance(30)
    with pytest.raises(ProviderError):
        await call(breakers, provider_failure())  # probe fails
    assert (await breakers.snapshot("p")).state is State.OPEN
    with pytest.raises(ProviderError) as exc:
        await call(breakers)
    assert exc.value.code == "provider_circuit_open"


@pytest.mark.asyncio
async def test_a_disabled_breaker_never_opens():
    breakers, _ = make_breakers(enabled=False)
    for _ in range(10):
        with pytest.raises(ProviderError):
            await call(breakers, provider_failure())
    assert await call(breakers) == "ok"
    assert await breakers.state_name("p") == "disabled"


class BrokenStore:
    async def acquire(self, *args, **kwargs):
        raise RuntimeError("store down")

    record_success = record_failure = release = snapshot = acquire


@pytest.mark.asyncio
async def test_a_broken_store_fails_open():
    breakers = CircuitBreakers(store=BrokenStore(), config=CFG, clock=FakeClock())
    assert await call(breakers) == "ok"
    with pytest.raises(ProviderError) as exc:
        await call(breakers, provider_failure())
    assert exc.value.code == "provider_error"  # the real error, not the store's
    assert await breakers.state_name("p") == "unknown"


@pytest.mark.asyncio
async def test_transitions_are_logged(caplog):
    caplog.set_level(logging.INFO, logger="gateway.breaker")
    breakers, clock = make_breakers()
    await trip(breakers)
    clock.advance(30)
    assert await call(breakers) == "ok"
    messages = " | ".join(r.getMessage() for r in caplog.records)
    assert "breaker_opened provider=p" in messages
    assert "breaker_half_open provider=p" in messages
    assert "breaker_closed provider=p" in messages


def test_config_is_validated():
    for bad in ({"failure_threshold": 0}, {"cooldown_seconds": 0}, {"probe_lease_seconds": 0}):
        with pytest.raises(ValueError):
            BreakerConfig(**bad)


def test_config_reads_settings(monkeypatch):
    monkeypatch.setattr(settings, "breaker_failure_threshold", 7)
    monkeypatch.setattr(settings, "breaker_cooldown_seconds", 12.0)
    cfg = BreakerConfig.from_settings()
    assert (cfg.failure_threshold, cfg.cooldown_seconds) == (7, 12.0)


@pytest.mark.parametrize(
    "error, expected",
    [
        (ProviderError(502, "provider_error", "x", True), True),
        (ProviderError(429, "provider_rate_limited", "x", True), True),
        (ProviderError(504, "provider_timeout", "x", True), True),
        (ProviderError(502, "provider_unreachable", "x", True), True),
        (ProviderError(502, "provider_auth_error", "x", False), True),
        (ProviderError(502, "stream_truncated", "x", False), True),
        (ProviderError(502, "empty_response", "x", False), True),
        (ProviderError(502, "invalid_stream_data", "x", False), True),
        (ProviderError(400, "provider_bad_request", "x", False, "p", 400), False),
        (ProviderError(404, "provider_bad_request", "x", False, "p", 404), False),
        (ProviderError(500, "missing_api_key", "x", False), False),
        (ProviderError(400, "content_blocked", "x", False), False),
        (ProviderError(400, "unsupported_content", "x", False), False),
        (ProviderError(404, "model_not_found", "x", False), False),
        (ProviderError(503, "provider_circuit_open", "x", False), False),
    ],
)
def test_counts_against_provider(error, expected):
    assert error.counts_against_provider is expected


# ---------- with retries and fallback ----------
@pytest.mark.asyncio
async def test_circuit_opens_during_retries_and_the_chain_fails_over():
    breakers, clock = make_breakers(failure_threshold=2)
    targets = [Target("gemini", "a"), Target("groq", "b")]
    calls = {"gemini": 0, "groq": 0}

    async def attempt(target):
        calls[target.provider] += 1
        if target.provider == "gemini":
            raise provider_failure()
        return "from-groq"

    retry = {"max_retries": 3, "sleep": no_sleep, "rng": lambda: 0.0}

    value, target, fallbacks = await call_with_fallback(
        targets, breakers.wrap(attempt), **retry
    )
    assert (value, target.provider, fallbacks) == ("from-groq", "groq", 1)
    assert calls == {"gemini": 2, "groq": 1}  # the third attempt was rejected up front

    calls["gemini"] = 0  # the next request skips gemini without calling it
    value, target, fallbacks = await call_with_fallback(
        targets, breakers.wrap(attempt), **retry
    )
    assert (target.provider, fallbacks) == ("groq", 1)
    assert calls["gemini"] == 0

    clock.advance(31)  # after the cooldown a probe goes out and closes the circuit

    async def healthy(target):
        return f"from-{target.provider}"

    value, target, fallbacks = await call_with_fallback(
        targets, breakers.wrap(healthy), **retry
    )
    assert (value, target.provider, fallbacks) == ("from-gemini", "gemini", 0)
    assert (await breakers.snapshot("gemini")).state is State.CLOSED