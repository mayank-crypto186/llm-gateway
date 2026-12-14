import logging

import pytest

from app.providers.base import ProviderError
from app.resilience import call_with_fallback
from app.router import Target

A = Target("gemini", "a")
B = Target("gemini", "b")
C = Target("groq", "c")


async def no_sleep(seconds: float) -> None:
    return None


def err(
    code="provider_error",
    status=502,
    retryable=True,
    upstream=503,
    retry_after=None,
):
    return ProviderError(
        status,
        code,
        "boom",
        retryable,
        "p",
        upstream,
        retry_after,
    )


def make_attempt(outcomes: dict):
    calls = []

    async def attempt(target):
        calls.append(target)
        outcome = outcomes[target]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    attempt.calls = calls
    return attempt


async def run(targets, attempt, **kwargs):
    kwargs.setdefault("max_retries", 1)
    kwargs.setdefault("sleep", no_sleep)
    kwargs.setdefault("rng", lambda: 0.0)
    return await call_with_fallback(targets, attempt, **kwargs)


@pytest.mark.asyncio
async def test_first_target_succeeds_without_fallback():
    attempt = make_attempt({A: "ok"})
    result = await run([A, B], attempt)
    assert result == ("ok", A, 0)
    assert attempt.calls == [A]


@pytest.mark.asyncio
async def test_falls_back_after_retries_are_used_up():
    attempt = make_attempt({A: err(), B: "ok"})
    value, target, fallbacks = await run([A, B], attempt, max_retries=1)
    assert (value, target, fallbacks) == ("ok", B, 1)
    assert attempt.calls == [A, A, B]  # A retried once, then B


@pytest.mark.asyncio
async def test_client_error_does_not_fall_back():
    bad = ProviderError(400, "provider_bad_request", "bad", False, "p", 400)
    attempt = make_attempt({A: bad, B: "ok"})
    with pytest.raises(ProviderError) as exc:
        await run([A, B], attempt)
    assert exc.value.code == "provider_bad_request"
    assert attempt.calls == [A]


@pytest.mark.asyncio
async def test_blocked_prompt_does_not_fall_back():
    blocked = ProviderError(400, "content_blocked", "no", False, "p")
    attempt = make_attempt({A: blocked, B: "ok"})
    with pytest.raises(ProviderError):
        await run([A, B], attempt)
    assert attempt.calls == [A]


@pytest.mark.asyncio
async def test_bad_provider_key_falls_back_without_retrying():
    attempt = make_attempt({A: err("provider_auth_error", 502, False, 401), B: "ok"})
    value, target, fallbacks = await run([A, B], attempt)
    assert (value, target, fallbacks) == ("ok", B, 1)
    assert attempt.calls == [A, B]


@pytest.mark.asyncio
async def test_missing_provider_key_falls_back():
    missing = ProviderError(500, "missing_api_key", "not set", False, "groq")
    attempt = make_attempt({A: missing, B: "ok"})
    _, target, fallbacks = await run([A, B], attempt)
    assert (target, fallbacks) == (B, 1)


@pytest.mark.asyncio
async def test_retired_model_upstream_404_falls_back():
    gone = ProviderError(404, "provider_bad_request", "no longer available", False, "p", 404)
    attempt = make_attempt({A: gone, B: "ok"})
    _, target, fallbacks = await run([A, B], attempt)
    assert (target, fallbacks) == (B, 1)


@pytest.mark.asyncio
async def test_all_targets_fail_raises_the_last_error():
    attempt = make_attempt(
        {
            A: err(),
            B: err("provider_timeout", 504, True, None),
            C: err("provider_rate_limited", 429, True, 429),
        }
    )
    with pytest.raises(ProviderError) as exc:
        await run([A, B, C], attempt, max_retries=1)
    assert exc.value.code == "provider_rate_limited"
    assert attempt.calls == [A, A, B, B, C, C]


@pytest.mark.asyncio
async def test_empty_target_list_is_rejected():
    with pytest.raises(ValueError):
        await call_with_fallback([], make_attempt({}))


@pytest.mark.asyncio
async def test_fallback_is_logged(caplog):
    caplog.set_level(logging.WARNING, logger="gateway.resilience")
    attempt = make_attempt({A: err(retry_after=1.25), B: "ok"})
    await run([A, B], attempt, max_retries=1)
    record = next(
        r for r in caplog.records
        if "provider_fallback" in r.getMessage()
    )

    assert record.provider == "gemini"
    assert record.target_model == "a"
    assert record.fallback_provider == "gemini"
    assert record.fallback_model == "b"
    assert record.attempts == 2
    assert record.upstream_status == 503
    assert record.retry_after == 1.25
    assert record.retry_delay == 1.25
    assert record.wait is None


@pytest.mark.asyncio
async def test_fallback_exhausted_log_has_structured_retry_fields(caplog):
    caplog.set_level(logging.WARNING, logger="gateway.resilience")
    failure = err(retry_after=1.25)
    attempt = make_attempt({A: failure, B: failure})

    with pytest.raises(ProviderError):
        await run([A, B], attempt, max_retries=1)

    record = next(
        r for r in caplog.records
        if "fallback_exhausted" in r.getMessage()
    )
    assert record.provider == "gemini"
    assert record.targets == 2
    assert record.attempts == 2
    assert record.upstream_status == 503
    assert record.retry_after == 1.25
    assert record.retry_delay == 1.25
    assert record.wait is None


@pytest.mark.parametrize(
    "error, expected",
    [
        (err(), True),  # retryable
        (err("provider_auth_error", 502, False, 401), True),
        (ProviderError(500, "missing_api_key", "x", False), True),
        (ProviderError(503, "provider_circuit_open", "x", False), True),
        (ProviderError(404, "provider_bad_request", "x", False, "p", 404), True),
        (ProviderError(400, "provider_bad_request", "x", False, "p", 400), False),
        (ProviderError(400, "unsupported_content", "x", False), False),
        (ProviderError(502, "stream_truncated", "x", False), False),
    ],
)
def test_fallback_eligible(error, expected):
    assert error.fallback_eligible is expected
    
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code",
    ["stream_truncated", "empty_response"],
)
async def test_extra_fallback_codes_allow_fallback(code):
    failure = ProviderError(502, code, "boom", False, "gemini")
    attempt = make_attempt({A: failure, B: "ok"})

    result = await run(
        [A, B],
        attempt,
        extra_fallback_codes=frozenset({
            "stream_truncated",
            "empty_response",
        }),
    )

    assert result == ("ok", B, 1)
    assert attempt.calls == [A, B]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code",
    ["stream_truncated", "empty_response"],
)
async def test_extra_fallback_codes_are_disabled_by_default(code):
    failure = ProviderError(502, code, "boom", False, "gemini")
    attempt = make_attempt({A: failure, B: "ok"})

    with pytest.raises(ProviderError) as exc:
        await run([A, B], attempt)

    assert exc.value.code == code
    assert attempt.calls == [A]
