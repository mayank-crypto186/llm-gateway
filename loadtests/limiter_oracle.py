"""Decide whether a per-key rate limiter behaved correctly under load.

Pure functions, no Locust import, so the logic is unit-tested
(tests/test_loadtest_oracle.py) and reusable by other load tools.

The model is a token bucket: a fresh key can send `burst` requests at once, and tokens come
back at `refill_per_minute`. In a run of T seconds a correct limiter admits at most
    burst + refill_per_minute / 60 * T     (plus a small measurement slack)
requests, however many clients send in parallel. Admitting more means requests were counted
wrongly under concurrency (a race). Admitting far fewer than `burst` means requests were
rejected that should not have been.

Other algorithms: a sliding-window limiter is refill_per_minute=0 for runs shorter than a
minute; a fixed-window limiter can legitimately admit up to twice its limit around a window
boundary (burst = 2 x rpm, refill 0).
"""

import re
from dataclasses import dataclass, field

_NUMBER = re.compile(r"^\d+(\.\d+)?$")
_INTEGER = re.compile(r"^\d+$")
MAX_RETRY_AFTER_SECONDS = 61.0  # a key can always send again within about a minute


@dataclass(frozen=True)
class LimiterModel:
    rpm: int  # the key's limit, requests per minute
    burst: float  # capacity: how many requests a fresh key may send at once
    refill_per_minute: float  # tokens added per minute
    slack: float = 2.0  # measurement tolerance, in requests

    def __post_init__(self):
        if self.rpm <= 0:
            raise ValueError("rpm must be positive")
        if self.burst <= 0:
            raise ValueError("burst must be positive")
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
        return self.burst + self.refill_per_minute / 60.0 * max(window_seconds, 0.0) + self.slack


@dataclass(frozen=True, slots=True)
class Observation:
    """One request as the client saw it. Times are seconds on one monotonic clock."""

    status: int  # 0 for a connection error or timeout
    started: float
    finished: float
    retry_after: str | None = None
    remaining: str | None = None  # the "remaining requests" rate limit header, if any


def observation_from_headers(status, started, finished, headers) -> Observation:
    lowered = {str(key).lower(): str(value) for key, value in headers.items()}
    remaining = next(
        (v for k, v in lowered.items() if "ratelimit" in k and "remaining" in k), None
    )
    return Observation(status, started, finished, lowered.get("retry-after"), remaining)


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


def _valid_retry_after(value) -> bool:
    if value is None or not _NUMBER.match(value.strip()):
        return False
    return 0 <= float(value) <= MAX_RETRY_AFTER_SECONDS


def evaluate_key(label, model, observations, *, expect_limited) -> KeyVerdict:
    """Judge one key's requests. `expect_limited` is True for a key that was pushed past its
    limit, False for a key that stayed below it (any 429 is then a false rejection)."""
    verdict = KeyVerdict(label=label, expect_limited=expect_limited, rpm=model.rpm)
    observed = list(observations)
    verdict.total = len(observed)
    if not observed:
        verdict.problems.append("no requests were recorded for this key")
        return verdict

    bad_retry_after = bad_remaining = 0
    for obs in observed:
        if obs.status == 429:
            verdict.limited += 1
            if not _valid_retry_after(obs.retry_after):
                bad_retry_after += 1
            if obs.remaining is not None and obs.remaining.strip() != "0":
                bad_remaining += 1  # a rejected request must report 0 remaining
        elif 200 <= obs.status < 300:
            verdict.admitted += 1
        elif 500 <= obs.status < 600:
            verdict.admitted += 1
            verdict.provider_errors += 1
        else:
            verdict.unexpected[obs.status] = verdict.unexpected.get(obs.status, 0) + 1
        if (
            obs.status != 429
            and obs.remaining is not None
            and not _INTEGER.match(obs.remaining.strip())
        ):
            bad_remaining += 1

    verdict.window_seconds = max(o.finished for o in observed) - min(o.started for o in observed)
    verdict.max_allowed = model.max_admitted(verdict.window_seconds)

    for status, count in sorted(verdict.unexpected.items()):
        what = "connection errors or timeouts" if status == 0 else f"responses with status {status}"
        verdict.problems.append(
            f"{count} {what}: the test is misconfigured or the gateway failed"
        )
    if verdict.provider_errors:
        verdict.warnings.append(
            f"{verdict.provider_errors} responses were 5xx (admitted, but the gateway or the "
            "fake provider failed)"
        )

    if verdict.admitted > verdict.max_allowed:
        verdict.problems.append(
            f"over-admission: {verdict.admitted} requests were admitted, but a correct limiter "
            f"allows at most {verdict.max_allowed:.0f} in {verdict.window_seconds:.1f}s "
            f"(burst {model.burst:g} + {model.refill_per_minute:g}/min + slack {model.slack:g})"
        )

    if expect_limited:
        possible = min(verdict.total, model.burst)
        if verdict.admitted < possible - model.slack:
            verdict.problems.append(
                f"under-admission: only {verdict.admitted} requests were admitted, but a fresh "
                f"key should admit its first {possible:g}"
            )
        if verdict.total <= verdict.max_allowed:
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

    if bad_retry_after:
        verdict.problems.append(
            f"{bad_retry_after} responses with status 429 had a missing or invalid Retry-After "
            f"(a number from 0 to {MAX_RETRY_AFTER_SECONDS:g} is expected)"
        )
    if bad_remaining:
        verdict.problems.append(
            f"{bad_remaining} responses had an invalid rate limit remaining header "
            "(a non-negative integer, and 0 on a 429)"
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
