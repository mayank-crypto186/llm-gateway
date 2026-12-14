
import asyncio
import logging

import pytest

from app.breaker import BreakerConfig, CircuitBreakers, State
from app.config import settings
from app.providers.base import ProviderError


class FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def make_breakers():
    clock = FakeClock()
    cfg = BreakerConfig(
        enabled=True,
        failure_threshold=3,
        cooldown_seconds=30.0,
        probe_lease_seconds=90.0,
    )
    return CircuitBreakers(config=cfg, clock=clock), clock


def provider_failure():
    return ProviderError(
        502, "provider_error", "boom", True, "p", 503
    )


def client_error():
    return ProviderError(
        400, "unsupported_message_role", "bad", False, "p"
    )


async def call(breakers, error=None):
    async with breakers.guard("p"):
        if error is not None:
            raise error
        return "ok"


@pytest.mark.asyncio
async def test_a_client_error_does_not_reset_a_failure_streak():
    breakers, _ = make_breakers()

    for error in (
        provider_failure(),
        provider_failure(),
        client_error(),
        provider_failure(),
    ):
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

    assert snap.state is State.CLOSED
    assert snap.consecutive_failures == 0


@pytest.mark.asyncio
async def test_transitions_are_logged(caplog):
    caplog.set_level(logging.INFO, logger="gateway.breaker")

    breakers, clock = make_breakers()

    for _ in range(3):
        with pytest.raises(ProviderError):
            await call(breakers, provider_failure())

    clock.advance(30)

    assert await call(breakers) == "ok"

    messages = " | ".join(
        record.getMessage() for record in caplog.records
    )

    assert "breaker_opened provider=p" in messages
    assert "breaker_half_open provider=p" in messages
    assert "breaker_closed provider=p" in messages


def test_config_is_validated():
    for bad in (
        {"failure_threshold": 0},
        {"cooldown_seconds": 0},
        {"probe_lease_seconds": 0},
    ):
        with pytest.raises(ValueError):
            BreakerConfig(**bad)


def test_config_reads_settings(monkeypatch):
    monkeypatch.setattr(settings, "breaker_enabled", True)
    monkeypatch.setattr(settings, "breaker_failure_threshold", 7)
    monkeypatch.setattr(settings, "breaker_cooldown_seconds", 12.0)
    monkeypatch.setattr(settings, "breaker_probe_lease_seconds", 45.0)

    cfg = BreakerConfig.from_settings()

    assert cfg.enabled is True
    assert cfg.failure_threshold == 7
    assert cfg.cooldown_seconds == 12.0
    assert cfg.probe_lease_seconds == 45.0
