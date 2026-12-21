import asyncio
from dataclasses import replace

import pytest

from loadtests.limiter_oracle import (
    LimiterModel,
    Observation,
    evaluate_key,
    observation_from_headers,
    render_report,
)

MODEL = LimiterModel.token_bucket(60, burst=10)  # 10 at once, then 60 per minute


def ok(at=0.0, **kwargs):
    defaults = {"remaining": "0", "limit": "10", "reset": "10"}
    defaults.update(kwargs)
    if "reset" not in kwargs and str(defaults["remaining"]).isdigit():
        defaults["reset"] = str(max(1, 10 - int(defaults["remaining"])))
    return Observation(200, at, at, **defaults)


def limited(at=0.0, retry_after="1", remaining="0", reset="10", **kwargs):
    defaults = {"limit": "10", "error_code": "rate_limit_exceeded", "error_type": "rate_limit_error"}
    defaults.update(kwargs)
    return Observation(429, at, at, retry_after, remaining, reset=reset, **defaults)


# ---------- two simulated limiters: a correct one and a racy one ----------
class Clock:
    def __init__(self):
        self.now = 0.0


class AtomicBucket:
    """Reads and updates its tokens with no await in between, so it cannot race."""

    def __init__(self, burst, per_minute, clock):
        self.burst, self.rate, self.clock = burst, per_minute / 60.0, clock
        self.tokens, self.updated = float(burst), clock.now

    def _refill(self):
        self.tokens = min(self.burst, self.tokens + (self.clock.now - self.updated) * self.rate)
        self.updated = self.clock.now

    async def allow(self):
        self._refill()
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False


class RacyBucket(AtomicBucket):
    """Reads its tokens, yields (like a round trip to a shared store), then writes back."""

    async def allow(self):
        self._refill()
        seen = self.tokens
        await asyncio.sleep(0)  # other requests run here and see the same stale value
        if seen >= 1:
            self.tokens = seen - 1
            return True
        return False


async def hammer(bucket, clock, requests, at):
    clock.now = at
    results = await asyncio.gather(*(bucket.allow() for _ in range(requests)))
    return [ok(at) if allowed else limited(at) for allowed in results]


@pytest.mark.asyncio
async def test_a_correct_limiter_passes_under_a_concurrent_burst():
    clock = Clock()
    observed = await hammer(AtomicBucket(10, 60, clock), clock, 200, at=0.0)
    verdict = evaluate_key("heavy", MODEL, observed, expect_limited=True)
    assert verdict.admitted == 10
    assert verdict.ok, verdict.problems


@pytest.mark.asyncio
async def test_a_racy_limiter_is_caught_as_over_admission():
    clock = Clock()
    observed = await hammer(RacyBucket(10, 60, clock), clock, 200, at=0.0)
    verdict = evaluate_key("heavy", MODEL, observed, expect_limited=True)
    assert verdict.admitted == 200  # every request saw the same stale token count
    assert not verdict.ok
    assert any("over-admission" in problem for problem in verdict.problems)


@pytest.mark.asyncio
async def test_refill_over_time_is_allowed_for_a_correct_limiter():
    clock = Clock()
    bucket = AtomicBucket(10, 60, clock)  # refills 1 token per second
    observed = []
    for second in range(20):
        observed += await hammer(bucket, clock, 50, at=float(second))
    verdict = evaluate_key("heavy", MODEL, observed, expect_limited=True)
    assert verdict.admitted == 10 + 19  # the full burst, then one token per second
    assert verdict.ok, verdict.problems


@pytest.mark.asyncio
async def test_a_racy_limiter_is_caught_across_many_seconds_too():
    clock = Clock()
    bucket = RacyBucket(10, 60, clock)
    observed = []
    for second in range(20):
        observed += await hammer(bucket, clock, 50, at=float(second))
    verdict = evaluate_key("heavy", MODEL, observed, expect_limited=True)
    assert not verdict.ok
    assert any("over-admission" in problem for problem in verdict.problems)


# ---------- the bound ----------
def test_max_admitted_is_burst_plus_refill_plus_slack():
    model = LimiterModel.token_bucket(60, burst=10, slack=2)
    assert model.max_admitted(0) == 12
    assert model.max_admitted(10) == 10 + 10 + 2
    assert LimiterModel.token_bucket(60).max_admitted(0) == 62  # capacity defaults to the rpm


def test_a_sliding_window_model_has_no_refill_inside_a_minute():
    assert LimiterModel(rpm=60, burst=60, refill_per_minute=0, slack=2).max_admitted(30) == 62


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(rpm=0, burst=1, refill_per_minute=1),
        dict(rpm=1, burst=0, refill_per_minute=1),
        dict(rpm=1, burst=1, refill_per_minute=-1),
        dict(rpm=1, burst=1, refill_per_minute=1, slack=-1),
    ],
)
def test_an_invalid_model_is_rejected(kwargs):
    with pytest.raises(ValueError):
        LimiterModel(**kwargs)


def test_the_window_comes_from_the_observations():
    observed = [Observation(200, 0.0, 0.5)] * 10 + [limited(19.5)] * 100
    verdict = evaluate_key("heavy", MODEL, observed, expect_limited=True)
    assert verdict.window_seconds == pytest.approx(19.5)
    assert verdict.max_allowed == pytest.approx(10 + 19.5 + 2)


# ---------- other ways to fail ----------
def test_under_admission_is_caught():
    observed = [ok()] * 3 + [limited()] * 100  # a fresh key should admit its first 10
    verdict = evaluate_key("heavy", MODEL, observed, expect_limited=True)
    assert any("under-admission" in problem for problem in verdict.problems)


def test_a_run_that_does_not_push_hard_enough_is_inconclusive():
    verdict = evaluate_key("heavy", MODEL, [ok()] * 5, expect_limited=True)
    assert any("inconclusive" in problem for problem in verdict.problems)


def test_a_key_below_its_limit_must_not_be_limited():
    assert evaluate_key("light-0", MODEL, [ok(float(t)) for t in range(10)], expect_limited=False).ok
    verdict = evaluate_key(
        "light-0", MODEL, [ok(1.0)] * 9 + [limited(2.0)], expect_limited=False
    )
    assert any("false rejections" in problem for problem in verdict.problems)


def test_unexpected_statuses_mean_a_broken_setup():
    observed = [ok()] * 10 + [Observation(401, 0, 0)] * 3 + [Observation(0, 0, 0)] * 2
    verdict = evaluate_key("heavy", MODEL, observed + [limited()] * 100, expect_limited=True)
    text = " ".join(verdict.problems)
    assert "3 responses with status 401" in text
    assert "2 connection errors or timeouts" in text


def test_server_errors_fail_even_when_admitted():
    observed = [ok()] * 8 + [replace(ok(), status=502)] * 2 + [limited()] * 100
    verdict = evaluate_key("heavy", MODEL, observed, expect_limited=True)
    assert verdict.admitted == 10 and verdict.provider_errors == 2
    assert not verdict.ok and any("5xx" in problem for problem in verdict.problems)


def test_no_observations_is_a_problem():
    assert not evaluate_key("heavy", MODEL, [], expect_limited=True).ok


# ---------- the 429 contract ----------
@pytest.mark.parametrize(
    "retry_after,reset,valid",
    [("1", "10", True), ("0", "10", False), ("2.5", "10", False),
     ("6", "15", True), ("6", "10", False), (None, "10", False),
     ("abc", "10", False), ("120", "10", False), ("-1", "10", False)],
)
def test_retry_after_must_be_positive_integer_consistent_with_reset(retry_after, reset, valid):
    observed = [ok()] * 10 + [limited(retry_after=retry_after, reset=reset)] * 50
    verdict = evaluate_key("heavy", MODEL, observed, expect_limited=True)
    assert verdict.ok is valid, verdict.problems


@pytest.mark.parametrize(
    "remaining, valid",
    [(None, False), ("0", True), ("3", False), ("-1", False), ("abc", False)],
)
def test_remaining_must_be_zero_on_a_429(remaining, valid):
    observed = [ok()] * 10 + [limited(remaining=remaining)] * 50
    assert evaluate_key("heavy", MODEL, observed, expect_limited=True).ok is valid


def test_remaining_must_be_a_non_negative_integer_on_a_200():
    good = [ok(remaining="7")] * 10 + [limited()] * 50
    bad = [ok(remaining="-3")] * 10 + [limited()] * 50
    assert evaluate_key("heavy", MODEL, good, expect_limited=True).ok
    assert not evaluate_key("heavy", MODEL, bad, expect_limited=True).ok


def test_headers_are_found_whatever_their_case():
    headers = {"Retry-After": "4", "X-RateLimit-Remaining": "0", "Content-Type": "application/json"}
    obs = observation_from_headers(429, 1.0, 2.0, headers)
    assert (obs.retry_after, obs.remaining) == ("4", "0")
    assert observation_from_headers(200, 1.0, 2.0, {"Content-Type": "x"}).remaining is None


# ---------- the report ----------
def test_the_report_names_each_key_and_the_overall_result():
    passing = evaluate_key("heavy", MODEL, [ok()] * 10 + [limited()] * 50, expect_limited=True)
    failing = evaluate_key("light-0", MODEL, [limited()], expect_limited=False)
    report = render_report([passing, failing], {"heavy": 10, "light-0": None})
    assert "heavy" in report and "light-0" in report
    assert "PASS" in report and "FAIL" in report
    assert "false rejections" in report
    assert "usage_logs has 10 rows" in report and "matches the requests admitted" in report
    assert "no server-side count" in report
    assert report.strip().endswith("RESULT: FAIL")
    assert render_report([passing]).strip().endswith("RESULT: PASS")

@pytest.mark.parametrize("changes", [
    {"limit": None}, {"limit": "9"}, {"limit": "10.0"},
    {"remaining": None}, {"remaining": "10"}, {"remaining": "-1"},
    {"reset": None}, {"reset": "0"}, {"reset": "2"}, {"reset": "16"},
])
def test_admitted_quota_requires_consistent_complete_headers(changes):
    verdict = evaluate_key("light", MODEL, [replace(ok(), **changes)], expect_limited=False)
    assert not verdict.ok
    assert any("quota headers" in p for p in verdict.problems)


def test_unrelated_provider_429_is_not_a_limiter_rejection():
    verdict = evaluate_key("heavy", MODEL, [ok()] * 10 + [
        limited(error_code="provider_rate_limited")
    ] * 50, expect_limited=True)
    assert not verdict.ok and verdict.limited == 0


def test_late_rejection_cannot_hide_early_over_admission():
    observed = [ok()] * 15 + [limited(60)] * 100
    verdict = evaluate_key("heavy", MODEL, observed, expect_limited=True)
    assert verdict.admitted <= verdict.max_allowed
    assert any("completion prefix" in p for p in verdict.problems)


def test_short_late_burst_detected_despite_valid_whole_and_prefix_bounds():
    observed = [ok()] * 10 + [ok(40)] * 15 + [limited(60)] * 100
    verdict = evaluate_key("heavy", MODEL, observed, expect_limited=True)
    assert verdict.admitted <= verdict.max_allowed
    assert any("contained-request window" in p for p in verdict.problems)


def test_delayed_and_out_of_order_replies_do_not_imply_a_burst():
    observed = [
        replace(ok(float(at)), finished=20.0)
        for at in range(20)
    ] + [limited(20)] * 100
    # Replies are bunched and input order may differ from admission order.
    verdict = evaluate_key("heavy", MODEL, list(reversed(observed)), expect_limited=True)
    assert verdict.ok, verdict.problems


def test_nan_or_reversed_observation_is_rejected():
    for observation in (replace(ok(), started=float("nan")), replace(ok(), started=1.0)):
        verdict = evaluate_key("light", MODEL, [observation], expect_limited=False)
        assert not verdict.ok


def test_headers_extract_limit_and_reset_case_insensitively():
    obs = observation_from_headers(200, 0, 1, {
        "X-rATeLiMiT-LiMit": "10", "X-RateLimit-Remaining": "9", "X-RATELIMIT-RESET": "1",
    })
    assert obs.limit == "10" and obs.reset == "1"
    assert evaluate_key("light", MODEL, [obs], expect_limited=False).ok
