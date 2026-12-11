"""Acceptance tests for the gateway's retry behavior, using the fake provider.

Each test sets up a failure pattern on the fake provider, sends one request through the
gateway, and checks both the response AND how many times the provider was actually called.
"""
import time

import pytest

from tests.helpers.gateway_factory import make_gateway

REQ = {"model": "fake-model", "messages": [{"role": "user", "content": "hello"}]}
URL = "/v1/chat/completions"


@pytest.fixture
def gateway(fake_provider):
    def build(**cfg):
        return make_gateway(fake_provider.base_url, **cfg)
    return build


def test_success_makes_exactly_one_call(gateway, fake_provider):
    r = gateway().post(URL, json=REQ)
    assert r.status_code == 200
    assert fake_provider.calls == 1


@pytest.mark.parametrize("status", [500, 502, 503])
def test_transient_5xx_is_retried_until_success(gateway, fake_provider, status):
    fake_provider.set(fail_next=2, error_status=status)
    r = gateway(max_attempts=3).post(URL, json=REQ)
    assert r.status_code == 200
    assert fake_provider.calls == 3


def test_429_is_retried(gateway, fake_provider):
    fake_provider.set(script=["429", "ok"])
    r = gateway().post(URL, json=REQ)
    assert r.status_code == 200
    assert fake_provider.calls == 2


def test_gives_up_after_max_attempts(gateway, fake_provider):
    fake_provider.set(error_rate=1.0, error_status=500)
    r = gateway(max_attempts=3).post(URL, json=REQ)
    assert r.status_code == 502
    assert "error" in r.json()
    assert fake_provider.calls == 3          # exactly max_attempts, no more


def test_max_attempts_is_configurable(gateway, fake_provider):
    fake_provider.set(error_rate=1.0, error_status=500)
    gateway(max_attempts=5).post(URL, json=REQ)
    assert fake_provider.calls == 5


@pytest.mark.parametrize("status", [400, 401, 404, 422])
def test_client_errors_are_not_retried(gateway, fake_provider, status):
    fake_provider.set(script=[str(status)])
    r = gateway().post(URL, json=REQ)
    assert r.status_code == status
    assert fake_provider.calls == 1          # retrying a bad request can never help


def test_retry_after_header_is_respected(gateway, fake_provider):
    fake_provider.set(script=["429", "ok"], retry_after=1)
    start = time.perf_counter()
    r = gateway(max_delay=0.2).post(URL, json=REQ)
    elapsed = time.perf_counter() - start
    assert r.status_code == 200
    assert elapsed >= 0.9                    # waited for Retry-After, not just the short backoff


def test_backoff_has_jitter_and_is_capped(gateway, fake_provider):
    """Collect the gaps between retry attempts over several requests."""
    gaps = []
    gw = gateway(max_attempts=3, base_delay=0.05, max_delay=0.1)
    for _ in range(8):
        fake_provider.reset()
        fake_provider.set(fail_next=2)
        gw.post(URL, json=REQ)
        times = [e["at"] for e in fake_provider.stats()["recent"]]
        gaps += [b - a for a, b in zip(times, times[1:])]
    assert len(gaps) == 16
    assert len({round(g, 3) for g in gaps}) > 1      # not all identical -> jitter is applied
    assert max(gaps) < 0.1 + 0.25                     # capped at max_delay (plus scheduling slack)


def test_slow_provider_times_out_then_retry_succeeds(gateway, fake_provider):
    fake_provider.set(script=["hang", "ok"], hang_seconds=1.5)
    start = time.perf_counter()
    r = gateway(timeout=0.2).post(URL, json=REQ)
    elapsed = time.perf_counter() - start
    assert r.status_code == 200
    assert fake_provider.calls == 2
    assert elapsed < 1.0                      # did not wait out the full hang


def test_all_attempts_timing_out_returns_504_quickly(gateway, fake_provider):
    fake_provider.set(script=["hang", "hang", "hang"], hang_seconds=1.5)
    start = time.perf_counter()
    r = gateway(max_attempts=3, timeout=0.2).post(URL, json=REQ)
    elapsed = time.perf_counter() - start
    assert r.status_code == 504
    assert elapsed < 1.5


def test_stream_failure_before_first_chunk_is_retried(gateway, fake_provider):
    fake_provider.set(fail_next=1)
    r = gateway().post(URL, json={**REQ, "stream": True})
    assert r.status_code == 200
    assert r.text.strip().endswith("data: [DONE]")
    assert fake_provider.calls == 2
