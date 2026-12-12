"""Rolling health tracking for upstream providers.

Person A's router/adapters report every provider call here; the status endpoint and (from Day 4)
the circuit breaker read from it.

    tracker = HealthTracker()
    async with tracker.track("groq"):          # records latency and success/failure
        resp = await call_groq(...)             # any exception counts as a failure and is re-raised

or call record_success / record_failure directly.

Status meanings:
  unknown   no recent data
  healthy   working normally
  degraded  elevated error rate or slow
  down      repeated consecutive failures or a very high error rate
"""
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class HealthThresholds:
    window_seconds: float = 60.0
    min_calls: int = 5                  # error-rate rules only apply with at least this many calls in the window
    degraded_error_rate: float = 0.20
    down_error_rate: float = 0.50
    down_consecutive_failures: int = 5
    degraded_p95_ms: float = 5000.0


class _ProviderStats:
    def __init__(self):
        self.window = deque(maxlen=500)   # (timestamp, ok, latency_ms)
        self.total_calls = 0
        self.consecutive_failures = 0
        self.last_success_at = None
        self.last_failure_at = None
        self.last_error = None


def _iso(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds") if ts else None


def _percentile(sorted_values, pct):
    """Nearest-rank percentile of a sorted list."""
    if not sorted_values:
        return None
    rank = max(1, -(-len(sorted_values) * pct // 100))  # ceil
    return sorted_values[int(rank) - 1]


class HealthTracker:
    def __init__(self, thresholds: HealthThresholds | None = None, clock=time.time):
        self.t = thresholds or HealthThresholds()
        self._clock = clock
        self._stats: dict[str, _ProviderStats] = {}

    def _get(self, provider: str) -> _ProviderStats:
        return self._stats.setdefault(provider, _ProviderStats())

    # ---- recording ----
    def record_success(self, provider: str, latency_ms: float):
        s, now = self._get(provider), self._clock()
        s.window.append((now, True, latency_ms))
        s.total_calls += 1
        s.consecutive_failures = 0
        s.last_success_at = now

    def record_failure(self, provider: str, error: str = "error", latency_ms: float | None = None):
        s, now = self._get(provider), self._clock()
        s.window.append((now, False, latency_ms))
        s.total_calls += 1
        s.consecutive_failures += 1
        s.last_failure_at = now
        s.last_error = error

    @asynccontextmanager
    async def track(self, provider: str):
        start = time.perf_counter()
        try:
            yield
        except BaseException as exc:
            self.record_failure(provider, type(exc).__name__, (time.perf_counter() - start) * 1000)
            raise
        else:
            self.record_success(provider, (time.perf_counter() - start) * 1000)

    # ---- reading ----
    def _recent(self, s: _ProviderStats):
        cutoff = self._clock() - self.t.window_seconds
        return [e for e in s.window if e[0] >= cutoff]

    def provider_status(self, provider: str) -> dict:
        s = self._get(provider)
        recent = self._recent(s)
        calls = len(recent)
        errors = sum(1 for _, ok, _ in recent if not ok)
        error_rate = errors / calls if calls else 0.0
        latencies = sorted(lat for _, ok, lat in recent if ok and lat is not None)
        p50, p95 = _percentile(latencies, 50), _percentile(latencies, 95)

        if s.consecutive_failures >= self.t.down_consecutive_failures:
            status = "down"
        elif calls == 0:
            status = "unknown"
        elif calls >= self.t.min_calls and error_rate >= self.t.down_error_rate:
            status = "down"
        elif (calls >= self.t.min_calls and error_rate >= self.t.degraded_error_rate) or \
                (p95 is not None and p95 >= self.t.degraded_p95_ms):
            status = "degraded"
        else:
            status = "healthy"

        return {
            "provider": provider,
            "status": status,
            "total_calls": s.total_calls,
            "consecutive_failures": s.consecutive_failures,
            "window": {
                "seconds": self.t.window_seconds,
                "calls": calls,
                "errors": errors,
                "error_rate": round(error_rate, 3),
                "p50_latency_ms": round(p50, 1) if p50 is not None else None,
                "p95_latency_ms": round(p95, 1) if p95 is not None else None,
            },
            "last_success_at": _iso(s.last_success_at),
            "last_failure_at": _iso(s.last_failure_at),
            "last_error": s.last_error,
            "breaker_state": None,   # filled in on Day 4 when the circuit breaker exists
        }

    def snapshot(self) -> dict:
        providers = [self.provider_status(p) for p in sorted(self._stats)]
        statuses = {p["status"] for p in providers}
        known = statuses - {"unknown"}
        if not providers or not known:
            overall = "unknown"
        elif known == {"down"}:
            overall = "down"
        elif known == {"healthy"}:
            overall = "healthy"
        else:
            overall = "degraded"
        return {"object": "list", "overall": overall, "data": providers}
