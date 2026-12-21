"""Validate production token-bucket response contracts and observed admissions.

Completion prefixes and intervals wholly contained in short time windows give
conservative lower bounds on admissions by those times. Client observations
cannot recover exact server-side admission timestamps.
"""

import heapq
import math
from dataclasses import dataclass, field

from loadtests.quota import plausible_quota, quota_number


@dataclass(frozen=True)
class LimiterModel:
    rpm: int  # the key's limit, requests per minute
    burst: float  # capacity: how many requests a fresh key may send at once
    refill_per_minute: float  # tokens added per minute
    slack: float = 2.0  # measurement tolerance, in requests

    def __post_init__(self):
        values = (self.rpm, self.burst, self.refill_per_minute, self.slack)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("model values must be finite")
        if type(self.rpm) is not int or self.rpm <= 0 or self.burst <= 0 or self.burst != int(self.burst):
            raise ValueError("rpm and integral burst must be positive")
        if self.refill_per_minute < 0 or self.slack < 0:
            raise ValueError("refill_per_minute and slack must not be negative")

    @classmethod
    def token_bucket(cls, rpm, burst=None, refill_per_minute=None, slack=2.0):
        return cls(
            rpm=rpm,
            burst=rpm if burst is None else burst,
            refill_per_minute=rpm if refill_per_minute is None else refill_per_minute,
            slack=slack,
        )

    def max_admitted(self, window_seconds: float) -> float:
        # Redis floors its clock to milliseconds; round the elapsed duration up.
        elapsed = math.ceil(max(window_seconds, 0.0) * 1000) / 1000
        return self.burst + self.refill_per_minute / 60.0 * elapsed + self.slack


@dataclass(frozen=True, slots=True)
class Observation:
    """One request as the client saw it. Times are seconds on one monotonic clock."""

    status: int  # 0 for a connection error or timeout
    started: float
    finished: float
    retry_after: str | None = None
    remaining: str | None = None
    limit: str | None = None
    reset: str | None = None
    error_code: str | None = None
    error_type: str | None = None


def observation_from_headers(status, started, finished, headers, *, error_code=None, error_type=None):
    lowered = {str(key).lower(): str(value) for key, value in headers.items()}
    return Observation(
        status, started, finished, lowered.get("retry-after"),
        lowered.get("x-ratelimit-remaining"), lowered.get("x-ratelimit-limit"),
        lowered.get("x-ratelimit-reset"), error_code, error_type,
    )


def quota_valid(obs, model):
    # Live Locust verification uses the production unit-cost token bucket.
    if model.refill_per_minute != model.rpm:
        return False
    burst, rate = int(model.burst), model.rpm
    if quota_number(obs.limit) != burst:
        return False
    retry = quota_number(obs.retry_after) if obs.status == 429 else None
    return plausible_quota(quota_number(obs.remaining), quota_number(obs.reset), retry, burst, rate)


def short_window_violation(model, admitted, start):
    """Find a conservative prefix or short-window violation, O(n log n).

    A request is counted inside a smaller window only if its *entire* client
    interval is contained in it. Bunched delayed replies alone are not proof.
    """
    ordered = sorted(admitted, key=lambda o: o.finished)
    for i, obs in enumerate(ordered, 1):
        bound = model.max_admitted(obs.finished - start)
        if i > bound:
            return f"over-admission in completion prefix: {i} admitted, bound {bound:.3f}"
    for duration in (0.1, 1.0, 5.0):
        starts = []
        for obs in ordered:
            heapq.heappush(starts, obs.started)
            lower = obs.finished - duration
            while starts and starts[0] < lower:
                heapq.heappop(starts)
            bound = model.max_admitted(duration)
            if len(starts) > bound:
                return (
                    f"over-admission in {duration:g}s contained-request window: "
                    f"{len(starts)} admitted, bound {bound:.3f}"
                )
    return None


@dataclass
class KeyVerdict:
    label: str
    expect_limited: bool
    rpm: int = 0
    total: int = 0
    admitted: int = 0  # everything the limiter let through (2xx and 5xx)
    limited: int = 0  # 429
    provider_errors: int = 0  # 5xx: admitted, but the gateway or provider failed
    unexpected: dict = field(default_factory=dict)  # status -> count
    window_seconds: float = 0.0
    max_allowed: float = 0.0
    problems: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def evaluate_key(label, model, observations, *, expect_limited) -> KeyVerdict:
    """Judge one key's requests. `expect_limited` is True for a key that was pushed past its
    limit, False for a key that stayed below it (any 429 is then a false rejection)."""
    verdict = KeyVerdict(label=label, expect_limited=expect_limited, rpm=model.rpm)
    observed = list(observations)
    verdict.total = len(observed)
    if not observed:
        verdict.problems.append("no requests were recorded for this key")
        return verdict

    if any(not math.isfinite(o.started) or not math.isfinite(o.finished) or o.finished < o.started
           for o in observed):
        verdict.problems.append("invalid observation timestamps")
        return verdict

    bad_quota = invalid_rejections = 0
    admitted_observations = []
    for obs in observed:
        if obs.status == 429:
            if obs.error_code != "rate_limit_exceeded" or obs.error_type != "rate_limit_error":
                invalid_rejections += 1
                continue
            verdict.limited += 1
        elif 200 <= obs.status < 300 or 500 <= obs.status < 600:
            verdict.admitted += 1
            admitted_observations.append(obs)
            if obs.status >= 500:
                verdict.provider_errors += 1
        else:
            verdict.unexpected[obs.status] = verdict.unexpected.get(obs.status, 0) + 1
            continue
        if not quota_valid(obs, model):
            bad_quota += 1

    verdict.window_seconds = max(o.finished for o in observed) - min(o.started for o in observed)
    verdict.max_allowed = model.max_admitted(verdict.window_seconds)

    for status, count in sorted(verdict.unexpected.items()):
        what = "connection errors or timeouts" if status == 0 else f"responses with status {status}"
        verdict.problems.append(
            f"{count} {what}: the test is misconfigured or the gateway failed"
        )
    if verdict.provider_errors:
        verdict.problems.append(
            f"{verdict.provider_errors} responses were 5xx: gateway or fake provider failure"
        )

    if verdict.admitted > verdict.max_allowed:
        verdict.problems.append(
            f"over-admission: {verdict.admitted} requests were admitted, but a correct limiter "
            f"allows at most {verdict.max_allowed:.0f} in {verdict.window_seconds:.1f}s "
            f"(burst {model.burst:g} + {model.refill_per_minute:g}/min + slack {model.slack:g})"
        )

    else:
        violation = short_window_violation(model, admitted_observations, min(o.started for o in observed))
        if violation:
            verdict.problems.append(violation)

    if expect_limited:
        possible = min(verdict.total, model.burst)
        if verdict.admitted < possible - model.slack:
            verdict.problems.append(
                f"under-admission: only {verdict.admitted} requests were admitted, but a fresh "
                f"key should admit its first {possible:g}"
            )
        if not verdict.limited or verdict.total <= verdict.max_allowed:
            verdict.problems.append(
                f"inconclusive: only {verdict.total} requests were sent, and the limiter could "
                f"legitimately admit {verdict.max_allowed:.0f}; send more load (more users or a "
                "longer run)"
            )
    elif verdict.limited:
        verdict.problems.append(
            f"false rejections: {verdict.limited} requests were rate limited although this key "
            "stayed below its limit"
        )

    if invalid_rejections:
        verdict.problems.append(f"{invalid_rejections} unrelated or malformed HTTP 429 responses")
    if bad_quota:
        verdict.problems.append(
            f"{bad_quota} responses had missing, malformed or inconsistent quota headers "
            "(X-RateLimit-Limit, X-RateLimit-Remaining, X-RateLimit-Reset, Retry-After)"
        )
    return verdict


def describe_server_count(verdict: KeyVerdict, count) -> str:
    """Compare the gateway's own usage rows for the key with what the client counted."""
    if count is None:
        return "no server-side count (usage logging or the admin API is unavailable)"
    tolerance = max(2, int(0.02 * max(verdict.total, 1)))
    if abs(count - verdict.admitted) <= tolerance:
        match = "matches the requests admitted"
    elif abs(count - verdict.total) <= tolerance:
        match = "matches the requests sent (rate limited requests are logged too)"
    else:
        match = (
            "matches neither: usage rows can be dropped under load "
            "(look for usage_log_queue_full in the app log)"
        )
    return f"usage_logs has {count} rows; client sent {verdict.total}, admitted {verdict.admitted}: {match}"


def render_report(verdicts, server_counts=None) -> str:
    server_counts = server_counts or {}
    lines = [
        "",
        "Limiter correctness",
        f"{'key':<10} {'limit':>6} {'sent':>7} {'admitted':>9} {'limited':>8} "
        f"{'max allowed':>12} {'window':>8}  result",
    ]
    for v in verdicts:
        lines.append(
            f"{v.label:<10} {v.rpm:>6} {v.total:>7} {v.admitted:>9} {v.limited:>8} "
            f"{v.max_allowed:>12.0f} {v.window_seconds:>7.1f}s  {'PASS' if v.ok else 'FAIL'}"
        )
    for v in verdicts:
        for problem in v.problems:
            lines.append(f"  [{v.label}] PROBLEM: {problem}")
        for warning in v.warnings:
            lines.append(f"  [{v.label}] warning: {warning}")
    if server_counts:
        lines.append("")
        lines.append("Server-side cross-check")
        for v in verdicts:
            lines.append(f"  [{v.label}] {describe_server_count(v, server_counts.get(v.label))}")
    lines.append("")
    lines.append("RESULT: " + ("PASS" if all(v.ok for v in verdicts) else "FAIL"))
    return "\n".join(lines)
