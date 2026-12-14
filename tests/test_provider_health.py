
import asyncio
import pytest

from app.provider_health import HealthThresholds, HealthTracker
from app.providers.base import ProviderError


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def tracker(clock):
    return HealthTracker(clock=clock)


def status(tracker, provider="groq"):
    return tracker.provider_status(provider)["status"]


def test_unknown_before_any_calls(tracker):
    assert status(tracker) == "unknown"


def test_healthy_after_successes(tracker):
    for _ in range(10):
        tracker.record_success("groq", 120)

    s = tracker.provider_status("groq")
    assert s["status"] == "healthy"
    assert s["window"]["calls"] == 10
    assert s["window"]["error_rate"] == 0.0


def test_degraded_at_moderate_error_rate(tracker):
    # 3 failures in 12 calls = 25%, never 5 in a row
    pattern = [
        True, True, True, False,
        True, True, True, False,
        True, True, True, False
    ]

    for ok in pattern:
        if ok:
            tracker.record_success("groq", 100)
        else:
            tracker.record_failure("groq", "HTTPStatusError")

    assert status(tracker) == "degraded"


def test_down_after_consecutive_failures(tracker):
    for _ in range(5):
        tracker.record_failure("groq", "ConnectError")

    assert status(tracker) == "down"


def test_down_at_high_error_rate_without_long_streak(tracker):
    # 5/8 failures, maximum consecutive streak = 2
    for ok in [True, False, True, False, False, True, False, False]:
        if ok:
            tracker.record_success("groq", 100)
        else:
            tracker.record_failure("groq", "Timeout")

    assert status(tracker) == "down"


def test_error_rate_rules_need_min_calls(tracker):
    tracker.record_failure("groq", "x")
    tracker.record_failure("groq", "x")

    assert tracker.provider_status("groq")["window"]["error_rate"] == 1.0
    assert status(tracker) == "healthy"


def test_recovers_after_successes(tracker):
    for _ in range(5):
        tracker.record_failure("groq", "x")

    assert status(tracker) == "down"

    tracker.record_success("groq", 100)
    assert tracker.provider_status("groq")["consecutive_failures"] == 0

    for _ in range(30):
        tracker.record_success("groq", 100)

    assert status(tracker) == "healthy"


def test_old_calls_age_out_of_the_window(tracker, clock):
    for _ in range(10):
        tracker.record_success("groq", 100)

    clock.advance(61)

    s = tracker.provider_status("groq")
    assert s["window"]["calls"] == 0
    assert s["status"] == "unknown"
    assert s["total_calls"] == 10


def test_latency_percentiles(tracker):
    for ms in range(100, 1100, 100):
        tracker.record_success("groq", ms)

    w = tracker.provider_status("groq")["window"]
    assert w["p50_latency_ms"] == 500
    assert w["p95_latency_ms"] == 1000


def test_degraded_when_p95_is_slow(clock):
    tracker = HealthTracker(
        HealthThresholds(degraded_p95_ms=2000),
        clock=clock
    )

    for _ in range(10):
        tracker.record_success("groq", 3000)

    assert status(tracker) == "degraded"


def test_last_error_and_timestamps(tracker):
    tracker.record_success("groq", 100)
    tracker.record_failure("groq", "ReadTimeout")

    s = tracker.provider_status("groq")
    assert s["last_error"] == "ReadTimeout"
    assert s["last_success_at"] and s["last_failure_at"]


def test_providers_are_independent(tracker):
    for _ in range(5):
        tracker.record_failure("groq", "x")

    tracker.record_success("gemini", 100)

    assert status(tracker, "groq") == "down"
    assert status(tracker, "gemini") == "healthy"


def test_overall_status(tracker):
    assert tracker.snapshot()["overall"] == "unknown"

    tracker.record_success("groq", 100)
    assert tracker.snapshot()["overall"] == "healthy"

    for _ in range(5):
        tracker.record_failure("gemini", "x")

    assert tracker.snapshot()["overall"] == "degraded"

    for _ in range(5):
        tracker.record_failure("groq", "x")

    assert tracker.snapshot()["overall"] == "down"


async def test_track_records_success(tracker):
    async with tracker.track("groq"):
        pass

    s = tracker.provider_status("groq")
    assert s["total_calls"] == 1
    assert s["window"]["calls"] == 1
    assert s["window"]["errors"] == 0
    assert s["window"]["p50_latency_ms"] is not None


async def test_track_records_failure_and_reraises(tracker):
    with pytest.raises(ValueError):
        async with tracker.track("groq"):
            raise ValueError("boom")

    s = tracker.provider_status("groq")
    assert s["window"]["errors"] == 1
    assert s["last_error"] == "provider_error"


async def test_track_upstream_404_is_neutral_provider_call(tracker):
    error = ProviderError(
        404, "provider_bad_request", "not found", False, "groq", 404
    )

    with pytest.raises(ProviderError):
        async with tracker.track("groq"):
            raise error

    snapshot = tracker.provider_status("groq")
    assert snapshot["total_calls"] == 1
    assert snapshot["window"]["calls"] == 1
    assert snapshot["window"]["errors"] == 0
    assert snapshot["consecutive_failures"] == 0
    assert snapshot["window"]["p50_latency_ms"] is None


async def test_track_upstream_auth_error_counts_call_and_failure(tracker):
    error = ProviderError(
        502, "provider_auth_error", "invalid key", False, "groq", 401
    )

    with pytest.raises(ProviderError):
        async with tracker.track("groq"):
            raise error

    snapshot = tracker.provider_status("groq")
    assert snapshot["total_calls"] == 1
    assert snapshot["window"]["calls"] == 1
    assert snapshot["window"]["errors"] == 1
    assert snapshot["consecutive_failures"] == 1
    assert snapshot["last_error"] == "provider_auth_error"


@pytest.mark.parametrize(
    "error",
    [
        ProviderError(400, "provider_bad_request", "invalid request"),
        ProviderError(500, "missing_api_key", "missing key"),
        ProviderError(503, "provider_circuit_open", "circuit open"),
    ],
    ids=["client-error", "missing-api-key", "circuit-open"],
)
async def test_track_excludes_errors_without_upstream_dispatch(tracker, error):
    with pytest.raises(ProviderError):
        async with tracker.track("groq"):
            raise error

    snapshot = tracker.provider_status("groq")
    assert snapshot["total_calls"] == 0
    assert snapshot["window"]["calls"] == 0
    assert snapshot["window"]["errors"] == 0
    assert snapshot["consecutive_failures"] == 0


async def test_track_neutral_upstream_error_preserves_failure_streak(tracker):
    tracker.record_failure("groq", "provider_error")
    error = ProviderError(
        404, "provider_bad_request", "not found", False, "groq", 404
    )

    with pytest.raises(ProviderError):
        async with tracker.track("groq"):
            raise error

    snapshot = tracker.provider_status("groq")
    assert snapshot["total_calls"] == 2
    assert snapshot["window"]["calls"] == 2
    assert snapshot["window"]["errors"] == 1
    assert snapshot["consecutive_failures"] == 1
    assert snapshot["window"]["p50_latency_ms"] is None


async def test_track_ignores_client_cancellation(tracker):
    with pytest.raises(asyncio.CancelledError):
        async with tracker.track("groq"):
            raise asyncio.CancelledError()

    stats = tracker.snapshot()
    assert stats["data"] == []
    assert stats["overall"] == "unknown"


async def test_track_ignores_generator_exit(tracker):
    with pytest.raises(GeneratorExit):
        async with tracker.track("groq"):
            raise GeneratorExit()

    stats = tracker.snapshot()
    assert stats["data"] == []
    assert stats["overall"] == "unknown"
