"""Exercise the verifier without opening sockets or using an API key."""
import asyncio
from types import SimpleNamespace

import httpx
import pytest

from loadtests import verify_limiter as verify
from loadtests.bounds import completion_bound, max_admitted


def test_resolution_and_refill_boundaries():
    assert max_admitted(60, 60, elapsed_ms=999) == 60
    assert completion_bound(60, 60, 999_000_000) == 60
    assert completion_bound(60, 60, 999_000_001) == 61
    assert completion_bound(60, 60, 1_000_000_000) == 61
    assert completion_bound(60, 600_000, 1) == 70
    assert completion_bound(60, 600_000, 1_000_000) == 70
    assert completion_bound(60, 600_000, 1_000_001) == 80


@pytest.mark.parametrize("args", [
    ["--limit", "0"], ["--burst", "-1"], ["--concurrency", "0"],
    ["--requests", "0"], ["--requests", "2", "--concurrency", "3"],
    ["--limit", "2147483648"], ["--burst", "2147483648"],
    ["--requests", "100001"], ["--requests", "501", "--concurrency", "501"],
    ["--url", "http://localhost"], ["--url", "http://127.0.0.1?x=1"],
    ["--url", "http://127.0.0.1#x"], ["--url", "http://127.0.0.1:0"],
    ["--url", "https://example.com"], ["--url", "http://user@127.0.0.1"],
    ["--url", "http://127.0.0.1:8000/other"], ["--url", "http://127.0.0.1:99999"],
])
def test_invalid_options(args):
    with pytest.raises(SystemExit) as exc:
        verify.parse_args(["--limit", "1", *args])
    assert exc.value.code == 2


MODELS = {"object": "list", "data": []}
ERROR = {"code": "rate_limit_exceeded", "type": "rate_limit_error",
         "message": "Rate limit exceeded. Retry after 60 seconds."}


def reply(code, **overrides):
    headers = {"x-ratelimit-limit": "2", "x-ratelimit-reset": "120",
               "x-ratelimit-remaining": "0"}
    if code == 429:
        headers["retry-after"] = "60"
    headers.update(overrides)
    return httpx.Response(code, headers=headers, json=MODELS if code == 200 else {"error": ERROR})


@pytest.mark.parametrize("results,expected", [
    ([200, 200, 429, 429], verify.PASS),
    ([200, 200, 200, 200], verify.FAIL),
    ([200, 429, 429, 429], verify.FAIL),
    ([200, 200, 429, 401], verify.FAIL),
    ([200, 200, 429, 503], verify.FAIL),
    ([200, 200, 429, "timeout"], verify.INCOMPLETE),
    ([200, 200, 429, "no quota"], verify.INCOMPLETE),
    ([200, 200], verify.INCOMPLETE),
])
async def test_verdict(results, expected, capsys):
    responses = iter(results)
    active = peak = 0
    first_admission = True

    async def handle(request):
        nonlocal active, peak, first_admission
        assert request.url.path == "/v1/models" and request.method == "GET"
        assert request.headers["authorization"] == "Bearer test-marker"
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0)
        active -= 1
        result = next(responses)
        if result == "timeout":
            raise httpx.ReadTimeout("test-marker")
        if result == "no quota":
            return httpx.Response(200, json=MODELS)
        if result == 200 and first_admission:
            first_admission = False
            return reply(200, **{"x-ratelimit-remaining": "1", "x-ratelimit-reset": "60"})
        return reply(result)

    args = verify.parse_args(["--limit", "1", "--burst", "2", "--concurrency", "2",
                              "--requests", str(len(results))])
    assert await verify.run(args, "test-marker", transport=httpx.MockTransport(handle), clock=lambda: 0) == expected
    assert peak == 2 and next(responses, None) is None
    output = capsys.readouterr().out
    assert ("PASS", "FAIL", "INCOMPLETE")[expected] in output
    assert "test-marker" not in output


@pytest.mark.parametrize("header,value", [
    ("retry-after", "0"), ("retry-after", "1.5"), ("x-ratelimit-limit", "3"),
    ("x-ratelimit-reset", "-1"), ("x-ratelimit-remaining", "bad"),
    ("x-ratelimit-remaining", "1"),
])
def test_reject_invalid_quota_contract(header, value):
    assert verify.check_response(reply(429, **{header: value}), 2, 1).startswith("invalid")


def test_reject_unrelated_429():
    response = reply(429)
    other = httpx.Response(429, headers=response.headers, json={"error": {"code": "provider_error"}})
    assert verify.check_response(other, 2, 1) == "invalid rejection"


@pytest.mark.parametrize("body", [
    [], None, {}, {"data": []}, {"object": "list"}, {"object": "list", "data": {}},
    {"object": "model", "data": []}, {**MODELS, "error": ERROR}, {"error": ERROR},
])
def test_bad_success_envelope(body):
    response = httpx.Response(200, headers=reply(200).headers, json=body)
    assert verify.check_response(response, 2, 1).startswith("invalid")


@pytest.mark.parametrize("error", [
    [], None, {}, {**ERROR, "type": "provider_error"}, {**ERROR, "code": "other"},
    {**ERROR, "message": 123}, {**ERROR, "message": "  "},
    *[{k: v for k, v in ERROR.items() if k != missing} for missing in ERROR],
])
def test_bad_rejection_envelope(error):
    response = httpx.Response(429, headers=reply(429).headers, json={"error": error})
    assert verify.check_response(response, 2, 1) == "invalid rejection"


@pytest.mark.parametrize("code", [200, 429])
def test_malformed_json(code):
    response = httpx.Response(code, headers=reply(code).headers, content=b'{')
    assert verify.check_response(response, 2, 1) == "invalid JSON"


@pytest.mark.parametrize("code", [200, 429])
@pytest.mark.parametrize("mask", range(8))
def test_quota_evidence(code, mask):
    response = reply(code)
    for index, name in enumerate(sorted(verify.QUOTA)):
        if not mask & (1 << index):
            del response.headers[name]
    result = verify.check_response(response, 2, 1)
    if mask == 7:
        assert result == ("admitted" if code == 200 else "rejected")
    elif mask == 0 and code == 200:
        assert result == "quota unavailable"
    else:
        assert result == "invalid quota"


@pytest.mark.parametrize("reset,retry,valid", [
    (120, 60, True), (61, 1, True), (125, 65, True), (126, 66, False),
    (1, 30, False), (120, 1, False), (60, 60, False), (120, 0, False),
])
def test_fractional_balance_and_shared_rollback(reset, retry, valid):
    response = reply(429, **{"x-ratelimit-reset": str(reset), "retry-after": str(retry)})
    assert (verify.check_response(response, 2, 1) == "rejected") is valid


def test_success_balance_constrains_reset():
    assert verify.plausible_quota(1, 60, None, 2, 1)
    assert verify.plausible_quota(1, 65, None, 2, 1)
    assert not verify.plausible_quota(1, 59, None, 2, 1)
    assert not verify.plausible_quota(1, 66, None, 2, 1)
    assert verify.plausible_quota(0, 128849018820, 60, 2**31 - 1, 1)


@pytest.mark.parametrize("rate", [1, 7, 60, 600, 60_001, 600_000, 2**31 - 1])
def test_accept_production_rounded_waits(rate):
    # Forward calculation from the Lua units, independent of the verifier's inverse.
    burst = 3
    for lag_ms in (0, 1, 4999, 5000):
        for units in (0, 1, 29_999, 59_999, 60_000, 119_999, 120_000):
            def wait(target):
                deficit = target * 60_000 - units + lag_ms * rate
                return (deficit + rate * 1000 - 1) // (rate * 1000)

            retries = [None, wait(1)] if units < 60_000 else [None]
            for retry in retries:
                assert verify.plausible_quota(units // 60_000, wait(burst), retry, burst, rate)


@pytest.mark.parametrize("status", [301, 302, 307, 308])
async def test_redirect_is_never_followed(status):
    calls = []

    async def handle(request):
        calls.append(request.url.host)
        return httpx.Response(status, headers={"location": "https://example.com/"})

    args = verify.parse_args(["--limit", "1", "--requests", "1", "--concurrency", "1"])
    assert await verify.run(args, "marker", transport=httpx.MockTransport(handle), clock=lambda: 0) == verify.FAIL
    assert calls == ["127.0.0.1"]


@pytest.mark.parametrize("third_ms,expected", [
    (100, verify.FAIL), (59_999, verify.FAIL), (60_000, verify.PASS),
])
async def test_completion_order_and_delayed_rejection(third_ms, expected, capsys):
    # Worker 0 starts first but finishes last. The final 120s bound permits
    # four admissions, so only a time-ordered prefix check can catch the burst.
    delayed = asyncio.Event()
    index = iter(range(4))
    now = 0

    async def handle(request):
        nonlocal now
        number = next(index)
        if number == 0:
            await delayed.wait()
            now = 120_000
            return reply(429)
        if number == 1:
            return reply(200, **{"x-ratelimit-remaining": "1", "x-ratelimit-reset": "60"})
        if number == 3:
            now = third_ms
            delayed.set()
        return reply(200)

    args = verify.parse_args(["--limit", "1", "--burst", "2", "--requests", "4",
                              "--concurrency", "2"])
    result = await verify.run(args, "marker", transport=httpx.MockTransport(handle),
                              clock=lambda: now * 1_000_000)
    assert result == expected
    assert ("completed admissions exceed" in capsys.readouterr().out) == (expected == verify.FAIL)


@pytest.mark.parametrize("key", [None, "", "not-a-key", "gw_short", "gw_" + " " * 43, "gw_é"])
def test_no_usable_credential(monkeypatch, capsys, key):
    monkeypatch.setattr(verify.sys, "argv", ["verify", "--limit", "1"])
    monkeypatch.setattr(verify.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.delenv("GATEWAY_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("GATEWAY_KEY", key)
    monkeypatch.setattr(verify, "run", lambda *args: pytest.fail("unexpected HTTP"))
    assert verify.main() == verify.INCOMPLETE
    if key:
        assert key not in capsys.readouterr().out


@pytest.mark.parametrize("failure", [EOFError, OSError, KeyboardInterrupt, verify.getpass.GetPassWarning])
def test_prompt_failure_is_safe(monkeypatch, capsys, failure):
    def unavailable(prompt):
        raise failure("private-marker")

    monkeypatch.setattr(verify.sys, "argv", ["verify", "--limit", "1"])
    monkeypatch.setattr(verify.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.delenv("GATEWAY_KEY", raising=False)
    monkeypatch.setattr(verify.getpass, "getpass", unavailable)
    assert verify.main() == verify.INCOMPLETE
    assert "private-marker" not in capsys.readouterr().out


@pytest.mark.parametrize("elapsed_ns", [-1, -999999, -1000000])
def test_negative_completion_time_is_invalid(elapsed_ns):
    with pytest.raises(ValueError, match=r"^Elapsed time cannot be negative$"):
        completion_bound(60, 60, elapsed_ns)
