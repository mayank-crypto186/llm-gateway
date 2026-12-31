
"""Rolling health tracking for upstream providers.

Person A's router/adapters report every provider call here. The status
endpoint and (from Day 4) the circuit breaker read from this tracker.

    tracker = HealthTracker()
    async with tracker.track("groq"):
        resp = await call_groq(...)

Status meanings:
  unknown   No recent data.
  healthy   Working normally.
  degraded  Elevated error rate or slow responses.
  down      At least 3 consecutive failures or a very high error rate.

Classification thresholds:
  - Error-rate rules require at least 5 calls in the rolling window.
  - Error rate >= 20%: degraded.
  - Error rate >= 50%: down.
  - 3 consecutive failures: down, regardless of sample size.
  - p95 latency >= 5000 ms: degraded.

Client-side validation errors and task cancellations are excluded from
provider health statistics.
"""

import asyncio
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

from app.providers.base import ProviderError


@dataclass(frozen=True)
class HealthThresholds:
    window_seconds: float = 60.0

    # Error-rate classification requires sufficient sample size.
    min_calls: int = 5

    degraded_error_rate: float = 0.20
    down_error_rate: float = 0.50

    # Three consecutive failures indicate that the provider may be down.
    down_consecutive_failures: int = 3

    degraded_p95_ms: float = 5000.0


class _ProviderStats:
    def __init__(self):
        self.window = deque(maxlen=500)
        self.pool_wait = None
        self.total_calls = 0
        self.consecutive_failures = 0
        self.last_success_at = None
        self.last_failure_at = None
        self.last_error = None


def _iso(ts):
    if not ts:
        return None

    return datetime.fromtimestamp(
        ts,
        tz=timezone.utc,
    ).isoformat(timespec="seconds")


def _percentile(sorted_values, pct):
    """Calculate the nearest-rank percentile."""
    if not sorted_values:
        return None

    rank = max(
        1,
        -(-len(sorted_values) * pct // 100),
    )

    return sorted_values[int(rank) - 1]


class HealthTracker:
    def __init__(
        self,
        thresholds: HealthThresholds | None = None,
        clock=time.time,
    ):
        self.t = thresholds or HealthThresholds()
        self._clock = clock
        self._stats: dict[str, _ProviderStats] = {}

    def _get(self, provider: str) -> _ProviderStats:
        return self._stats.setdefault(
            provider,
            _ProviderStats(),
        )

    # ---------- Recording ----------

    def record_success(
        self,
        provider: str,
        latency_ms: float,
    ):
        stats = self._get(provider)
        now = self._clock()

        stats.window.append((now, True, latency_ms))
        stats.total_calls += 1
        stats.consecutive_failures = 0
        stats.last_success_at = now

    def record_failure(
        self,
        provider: str,
        error: str = "provider_error",
        latency_ms: float | None = None,
    ):
        stats = self._get(provider)
        now = self._clock()

        stats.window.append((now, False, latency_ms))
        stats.total_calls += 1
        stats.consecutive_failures += 1
        stats.last_failure_at = now
        stats.last_error = error

    def record_neutral_call(self, provider: str):
        """Record a provider response that is neither success nor failure."""
        stats = self._get(provider)
        now = self._clock()

        stats.window.append((now, None, None))
        stats.total_calls += 1

    # ---------- Automatic tracking ----------

    @asynccontextmanager
    async def track(self, provider: str):
        start = time.perf_counter()

        try:
            yield

        except (asyncio.CancelledError, GeneratorExit):
            # Client disconnects and task cancellations are not
            # provider failures.
            raise

        except ProviderError as exc:
            latency_ms = (time.perf_counter() - start) * 1000
            # Never restart a timer on delivery or clear it on a stale success.
            # All attempts for this provider share the same live pool view.
            if exc.pool_wait is not None:
                self._get(provider).pool_wait = exc.pool_wait
            if exc.counts_against_provider:
                self.record_failure(provider, exc.code, latency_ms)
            elif exc.upstream_status is not None:
                # An upstream response proves that the provider was called,
                # even when this outcome is excluded from failure counts.
                self.record_neutral_call(provider)
            raise

        except Exception as exc:
            # Store meaningful error categories instead of exception
            # class names.
            if isinstance(
                exc,
                (asyncio.TimeoutError, TimeoutError),
            ):
                error_code = "provider_timeout"
            else:
                error_code = "provider_error"

            self.record_failure(
                provider,
                error_code,
                (time.perf_counter() - start) * 1000,
            )
            raise

        else:
            self.record_success(
                provider,
                (time.perf_counter() - start) * 1000,
            )

    # ---------- Reading statistics ----------

    def _recent(self, stats: _ProviderStats):
        cutoff = self._clock() - self.t.window_seconds

        return [
            entry
            for entry in stats.window
            if entry[0] >= cutoff
        ]

    def provider_status(self, provider: str) -> dict:
        stats = self._get(provider)
        recent = self._recent(stats)

        calls = len(recent)

        errors = sum(
            1
            for _, success, _ in recent
            if success is False
        )

        error_rate = errors / calls if calls else 0.0

        latencies = sorted(
            latency
            for _, success, latency in recent
            if success is True and latency is not None
        )

        p50 = _percentile(latencies, 50)
        p95 = _percentile(latencies, 95)

        # ---------- Health classification ----------

        if calls == 0:
            status = "unknown"

        elif (
            stats.consecutive_failures
            >= self.t.down_consecutive_failures
        ):
            status = "down"

        elif (
            calls >= self.t.min_calls
            and error_rate >= self.t.down_error_rate
        ):
            status = "down"

        elif (
            calls >= self.t.min_calls
            and error_rate >= self.t.degraded_error_rate
        ) or (
            p95 is not None
            and p95 >= self.t.degraded_p95_ms
        ):
            status = "degraded"

        else:
            status = "healthy"

        if status != "down" and stats.pool_wait is not None and stats.pool_wait() > 0:
            status = "degraded"

        return {
            "provider": provider,
            "status": status,
            "total_calls": stats.total_calls,
            "consecutive_failures": stats.consecutive_failures,
            "window": {
                "seconds": self.t.window_seconds,
                "calls": calls,
                "errors": errors,
                "error_rate": round(error_rate, 3),
                "p50_latency_ms": (
                    round(p50, 1) if p50 is not None else None
                ),
                "p95_latency_ms": (
                    round(p95, 1) if p95 is not None else None
                ),
            },
            "last_success_at": _iso(stats.last_success_at),
            "last_failure_at": _iso(stats.last_failure_at),
            "last_error": stats.last_error,
            "breaker_state": None,
        }

    # ---------- Overall snapshot ----------

    def snapshot(self) -> dict:
        providers = [
            self.provider_status(provider)
            for provider in sorted(self._stats)
        ]

        statuses = {
            provider["status"]
            for provider in providers
        }

        known = statuses - {"unknown"}

        if not providers or not known:
            overall = "unknown"

        elif known == {"down"}:
            overall = "down"

        elif known == {"healthy"}:
            overall = "healthy"

        else:
            overall = "degraded"

        return {
            "object": "list",
            "overall": overall,
            "data": providers,
        }
