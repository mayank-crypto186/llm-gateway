
"""Acceptance tests and unit tests for gateway retry behavior."""
import logging
import time

import httpx
import pytest
import respx

from tests.helpers.gateway_factory import make_gateway
from app import resilience as resilience_module
from app.config import settings
from app.providers.base import (
    ProviderError,
    error_from_status,
    parse_retry_after,
)
from app.providers.groq import GroqProvider
from app.resilience import call_with_retries, compute_delay
from app.schemas import ChatCompletionRequest, ChatMessage


REQ = {
    "model": "fake-model",
    "messages": [{"role": "user", "content": "hello"}],
}

URL = "/v1/chat/completions"

@pytest.fixture(autouse=True)
def disable_circuit_breaker(monkeypatch):
    monkeypatch.setattr(settings, "breaker_enabled", False)
# ============================================================
# ACCEPTANCE TESTS - REAL GATEWAY + FAKE PROVIDER
# ============================================================

@pytest.fixture
def gateway(fake_provider, monkeypatch):
    def build(**cfg):
        return make_gateway(
            fake_provider.base_url,
            monkeypatch=monkeypatch,
            **cfg,
        )

    return build


@pytest.mark.asyncio
async def test_success_makes_exactly_one_call(gateway, fake_provider):
    async with gateway() as client:
        r = await client.post(URL, json=REQ)

    assert r.status_code == 200
    assert fake_provider.calls == 1


@pytest.mark.parametrize("status", [500, 502, 503, 504])
@pytest.mark.asyncio
async def test_transient_5xx_is_retried_until_success(
    gateway, fake_provider, status
):
    fake_provider.set(fail_next=2, error_status=status)

    async with gateway(max_attempts=3) as client:
        r = await client.post(URL, json=REQ)

    assert r.status_code == 200
    assert fake_provider.calls == 3


@pytest.mark.asyncio
async def test_429_is_retried(gateway, fake_provider):
    fake_provider.set(script=["429", "ok"])

    async with gateway() as client:
        r = await client.post(URL, json=REQ)

    assert r.status_code == 200
    assert fake_provider.calls == 2


@pytest.mark.asyncio
async def test_gives_up_after_max_attempts(gateway, fake_provider):
    fake_provider.set(error_rate=1.0, error_status=500)

    async with gateway(max_attempts=3) as client:
        r = await client.post(URL, json=REQ)

    assert r.status_code == 502
    assert "error" in r.json()
    assert fake_provider.calls == 3


@pytest.mark.asyncio
async def test_max_attempts_is_configurable(gateway, fake_provider):
    fake_provider.set(error_rate=1.0, error_status=500)

    async with gateway(max_attempts=5) as client:
        await client.post(URL, json=REQ)

    assert fake_provider.calls == 5


@pytest.mark.parametrize(
    "status, expected_status",
    [
        (400, 400),
        (401, 502),
        (404, 404),
        (422, 422),
    ],
)
@pytest.mark.asyncio
async def test_client_errors_are_not_retried(
    gateway, fake_provider, status, expected_status
):
    fake_provider.set(script=[str(status)])

    async with gateway() as client:
        r = await client.post(URL, json=REQ)

    assert r.status_code == expected_status
    assert fake_provider.calls == 1


@pytest.mark.asyncio
async def test_retry_after_header_is_respected(gateway, fake_provider):
    fake_provider.set(script=["429", "ok"], retry_after=1)

    start = time.perf_counter()

    async with gateway(max_delay=2.0) as client:
        r = await client.post(URL, json=REQ)

    elapsed = time.perf_counter() - start

    assert r.status_code == 200
    assert fake_provider.calls == 2
    assert elapsed >= 0.9



@pytest.mark.asyncio
async def test_backoff_has_jitter_and_is_capped(
    gateway, fake_provider, monkeypatch
):
    """Verify jitter and delay cap using mocked randomness and sleep."""

    delays = []
    random_values = iter([0.5, 0.75])

    async def fake_sleep(delay):
        delays.append(delay)

    async def controlled_retries(fn, provider, **kwargs):
        return await call_with_retries(
            fn,
            provider=provider,
            sleep=fake_sleep,
            rng=lambda: next(random_values),
            **kwargs,
        )

    monkeypatch.setattr(
        resilience_module,
        "call_with_retries",
        controlled_retries,
    )

    fake_provider.set(fail_next=2)

    async with gateway(
        max_attempts=3,
        base_delay=0.05,
        max_delay=0.1,
    ) as client:
        response = await client.post(URL, json=REQ)

    assert response.status_code == 200
    assert fake_provider.calls == 3

    assert delays == pytest.approx([0.025, 0.075])
    assert all(delay <= 0.1 for delay in delays)



@pytest.mark.asyncio
async def test_slow_provider_times_out_then_retry_succeeds(
    gateway, fake_provider
):
    fake_provider.set(
        script=["hang", "ok"],
        hang_seconds=1.5,
    )

    # Measure the request including all retries, excluding client construction.
    async with gateway(timeout=0.2) as client:
        start = time.perf_counter()
        r = await client.post(URL, json=REQ)
        elapsed = time.perf_counter() - start

    assert r.status_code == 200
    assert fake_provider.calls == 2
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_all_attempts_timing_out_returns_504_quickly(
    gateway, fake_provider
):
    fake_provider.set(
        script=["hang", "hang", "hang"],
        hang_seconds=1.5,
    )

    async with gateway(max_attempts=3, timeout=0.2) as client:
        start = time.perf_counter()
        r = await client.post(URL, json=REQ)
        elapsed = time.perf_counter() - start

    assert r.status_code == 504
    assert fake_provider.calls == 3
    assert elapsed < 1.5


@pytest.mark.asyncio
async def test_stream_failure_before_first_chunk_is_retried(
    gateway, fake_provider
):
    fake_provider.set(fail_next=1)

    async with gateway() as client:
        r = await client.post(
            URL,
            json={**REQ, "stream": True},
        )

    assert r.status_code == 200
    assert r.text.strip().endswith("data: [DONE]")
    assert fake_provider.calls == 2


# ============================================================
# UNIT TESTS - PERSON A'S RETRY IMPLEMENTATION
# ============================================================


class Sleeper:
    """Records waits instead of sleeping."""

    def __init__(self):
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


def flaky(*outcomes):
    """An async function whose nth call returns or raises the nth outcome."""

    state = {"calls": 0}

    async def fn():
        outcome = outcomes[min(state["calls"], len(outcomes) - 1)]
        state["calls"] += 1

        if isinstance(outcome, BaseException):
            raise outcome

        return outcome

    fn.state = state
    return fn


def retryable(code="provider_error", status=502, **kwargs):
    return ProviderError(
        status,
        code,
        "boom",
        True,
        "groq",
        503,
        **kwargs,
    )


def not_retryable():
    return ProviderError(
        400,
        "provider_bad_request",
        "bad input",
        False,
        "groq",
        400,
    )


async def run(fn, sleeper=None, **kwargs):
    sleeper = sleeper or Sleeper()

    kwargs.setdefault("max_retries", 2)
    kwargs.setdefault("base_delay", 1.0)
    kwargs.setdefault("max_delay", 8.0)
    kwargs.setdefault("rng", lambda: 1.0)

    result = await call_with_retries(
        fn,
        provider="groq",
        sleep=sleeper,
        **kwargs,
    )

    return result, sleeper


# ------------------------------------------------------------
# CORE RETRY BEHAVIOR
# ------------------------------------------------------------

@pytest.mark.asyncio
async def test_success_on_first_try_does_not_retry_or_wait():
    fn = flaky("ok")

    result, sleeper = await run(fn)

    assert result == "ok"
    assert fn.state["calls"] == 1
    assert sleeper.delays == []


@pytest.mark.asyncio
async def test_retries_a_retryable_error_until_it_succeeds():
    fn = flaky(retryable(), retryable(), "ok")

    result, sleeper = await run(fn)

    assert result == "ok"
    assert fn.state["calls"] == 3
    assert len(sleeper.delays) == 2


@pytest.mark.asyncio
async def test_non_retryable_error_is_raised_immediately():
    fn = flaky(not_retryable(), "ok")
    sleeper = Sleeper()

    with pytest.raises(ProviderError) as exc:
        await run(fn, sleeper)

    assert exc.value.code == "provider_bad_request"
    assert fn.state["calls"] == 1
    assert sleeper.delays == []


@pytest.mark.asyncio
async def test_gives_up_after_max_retries_and_raises_the_last_error():
    fn = flaky(retryable())
    sleeper = Sleeper()

    with pytest.raises(ProviderError) as exc:
        await run(fn, sleeper, max_retries=2)

    assert fn.state["calls"] == 3
    assert len(sleeper.delays) == 2
    assert exc.value.attempts == 3


@pytest.mark.asyncio
async def test_zero_retries_means_a_single_attempt():
    fn = flaky(retryable())

    with pytest.raises(ProviderError):
        await run(fn, max_retries=0)

    assert fn.state["calls"] == 1


@pytest.mark.asyncio
async def test_other_exceptions_are_not_retried():
    fn = flaky(ValueError("bug"))

    with pytest.raises(ValueError):
        await run(fn)

    assert fn.state["calls"] == 1


# ------------------------------------------------------------
# BACKOFF AND JITTER
# ------------------------------------------------------------

def test_compute_delay_is_exponential_capped_and_jittered():
    top = lambda: 1.0

    assert [
        compute_delay(i, 1.0, 100.0, top)
        for i in range(4)
    ] == [1.0, 2.0, 4.0, 8.0]

    assert compute_delay(10, 1.0, 5.0, top) == 5.0
    assert compute_delay(2, 1.0, 100.0, lambda: 0.0) == 0.0
    assert compute_delay(2, 1.0, 100.0, lambda: 0.5) == 2.0
    assert compute_delay(3, 0.0, 100.0, top) == 0.0


@pytest.mark.asyncio
async def test_waits_grow_exponentially_between_retries():
    fn = flaky(retryable())
    sleeper = Sleeper()

    with pytest.raises(ProviderError):
        await run(
            fn,
            sleeper,
            max_retries=3,
            base_delay=1.0,
            max_delay=100.0,
        )

    assert sleeper.delays == [1.0, 2.0, 4.0]


@pytest.mark.asyncio
async def test_waits_are_capped():
    fn = flaky(retryable())
    sleeper = Sleeper()

    with pytest.raises(ProviderError):
        await run(
            fn,
            sleeper,
            max_retries=4,
            base_delay=1.0,
            max_delay=3.0,
        )

    assert sleeper.delays == [1.0, 2.0, 3.0, 3.0]


# ------------------------------------------------------------
# RETRY-AFTER
# ------------------------------------------------------------

@pytest.mark.asyncio
async def test_retry_after_raises_the_wait():
    fn = flaky(retryable(retry_after=2.0), "ok")

    _, sleeper = await run(fn, rng=lambda: 0.0)

    assert sleeper.delays == [2.0]


@pytest.mark.asyncio
async def test_retry_after_longer_than_the_cap_stops_retrying():
    fn = flaky(retryable(retry_after=30.0), "ok")
    sleeper = Sleeper()

    with pytest.raises(ProviderError):
        await run(fn, sleeper, max_delay=8.0)

    assert fn.state["calls"] == 1
    assert sleeper.delays == []


def test_parse_retry_after_header():
    def resp(value):
        headers = {} if value is None else {"retry-after": value}
        return httpx.Response(429, headers=headers)

    assert parse_retry_after(resp("3")) == 3.0
    assert parse_retry_after(resp("1.5")) == 1.5
    assert parse_retry_after(resp(None)) is None
    assert parse_retry_after(
        resp("Wed, 21 Oct 2026 07:28:00 GMT")
    ) is None
    assert parse_retry_after(resp("-5")) is None


def test_error_from_status_carries_retry_after():
    assert (
        error_from_status(
            "groq", 429, "slow", retry_after=3.0
        ).retry_after
        == 3.0
    )

    assert (
        error_from_status("groq", 429, "slow").retry_after
        is None
    )


def test_other_4xx_statuses_are_never_retryable():
    for status in (400, 404, 409, 422):
        assert error_from_status(
            "groq", status, "x"
        ).retryable is False


@pytest.mark.asyncio
@respx.mock
async def test_adapter_passes_retry_after_header_through():
    base = "https://api.groq.com/openai/v1"

    respx.post(f"{base}/chat/completions").mock(
        return_value=httpx.Response(
            429,
            json={"error": {"message": "slow down"}},
            headers={"retry-after": "2"},
        )
    )

    provider = GroqProvider(api_key="k", base_url=base)

    req = ChatCompletionRequest(
        model="llama-test",
        messages=[
            ChatMessage(role="user", content="hi")
        ],
    )

    try:
        with pytest.raises(ProviderError) as exc:
            await provider.chat(req)

        assert exc.value.retry_after == 2.0

    finally:
        await provider.aclose()


# ------------------------------------------------------------
# LOGGING
# ------------------------------------------------------------

@pytest.mark.asyncio
async def test_each_retry_is_logged(caplog):
    caplog.set_level(
        logging.WARNING,
        logger="gateway.resilience",
    )

    fn = flaky(retryable(), retryable(), "ok")

    await run(fn)

    retry_lines = [
        r
        for r in caplog.records
        if "provider_retry" in r.getMessage()
    ]

    assert len(retry_lines) == 2
    assert retry_lines[0].provider == "groq"
    assert retry_lines[0].attempts == 1
    assert retry_lines[0].failed_attempt == 1
    assert retry_lines[0].max_attempts == 3
    assert retry_lines[0].upstream_status == 503
    assert retry_lines[0].retry_after is None
    assert retry_lines[0].retry_delay == 0.0
    assert retry_lines[0].wait == 1.0
    assert retry_lines[0].code == "provider_error"
    assert retry_lines[1].attempts == 2
    assert retry_lines[1].retry_delay == 1.0
    assert retry_lines[1].wait == 2.0


@pytest.mark.asyncio
async def test_giving_up_is_logged(caplog):
    caplog.set_level(
        logging.WARNING,
        logger="gateway.resilience",
    )

    fn = flaky(retryable())

    with pytest.raises(ProviderError):
        await run(fn, max_retries=1)

    record = next(
        r for r in caplog.records
        if "provider_giving_up" in r.getMessage()
    )
    assert record.reason == "retries_exhausted"
    assert record.attempts == 2
    assert record.upstream_status == 503
    assert record.retry_after is None
    assert record.retry_delay == 1.0
    assert record.wait is None


# ------------------------------------------------------------
# NETWORK FAILURE RETRIES
# ------------------------------------------------------------

@pytest.mark.parametrize(
    "network_error",
    [
        httpx.ConnectTimeout("connection timed out"),
        httpx.ReadTimeout("response timed out"),
        httpx.ConnectError("connection refused"),
    ],
)
@pytest.mark.asyncio
@respx.mock
async def test_adapter_retries_network_failure_then_succeeds(
    network_error,
):
    base = "https://api.groq.com/openai/v1"

    route = respx.post(
        f"{base}/chat/completions"
    ).mock(
        side_effect=[
            network_error,
            httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "llama-test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Success",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 2,
                        "total_tokens": 7,
                    },
                },
            ),
        ]
    )

    provider = GroqProvider(
        api_key="k",
        base_url=base,
    )

    req = ChatCompletionRequest(
        model="llama-test",
        messages=[
            ChatMessage(role="user", content="hi")
        ],
    )

    try:
        result, sleeper = await run(
            lambda: provider.chat(req),
            max_retries=1,
        )

        assert route.call_count == 2
        assert result.choices[0].message.content == "Success"
        assert sleeper.delays == [1.0]

    finally:
        await provider.aclose()
