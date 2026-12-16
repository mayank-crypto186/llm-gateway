# Week 2 Day 6 review: Person B reviewing Person A's gateway

- Reviewer: Person B
- Reviewed on: 2026-12-16
- Review snapshot: `c3cae9d`
- PR base: `3c45028`
- Scope: retries, fallback, circuit breakers, streaming and provider health.

## Summary

All three manual scenarios passed. Two health labels warrant discussion. Neither indicates a confirmed retry or breaker defect.

I checked the merged changes for [retries #18](https://github.com/mayank-crypto186/llm-gateway/pull/18), [routing #21](https://github.com/mayank-crypto186/llm-gateway/pull/21), [breaker coverage #23](https://github.com/mayank-crypto186/llm-gateway/pull/23) and [streaming #24](https://github.com/mayank-crypto186/llm-gateway/pull/24). The health thresholds came from #20. The observations below describe the combined checkout.

## Automated Regression Verification

The following automated tests passed on `person-b/week2-day6-review-swap`:

- Focused retry and circuit-breaker integration tests: **49 passed**.
- Full regression suite: **357 passed**.

No test failures were reported.

## Batch 1 setup and authentication

The real `app.main:app` ran on loopback port 8001 with PostgreSQL authentication and an in-memory breaker. Both adapters used dummy provider credentials and the same isolated `tools.fake_provider.main:app` on port 9001. Groq used `/v1` and Gemini used `/v1beta`. Process-local overrides left the existing services on 8000 and 9000 alone.

Both health checks returned `ok`. Gateway readiness reported `ready`, PostgreSQL `ok` and Redis `not_configured`. An authenticated GET to `/v1/models` returned HTTP 200 with `default`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash` and `llama-3.1-8b-instant`.

The gateway allowed two retries, with a 0.5 s base delay and an 8 s cap. The breaker threshold was five consecutive failures, with a 30 s cooldown and a 90 s probe lease.

## Batch 2 commands

These PowerShell commands reproduce the three requests with the isolated services running and a valid gateway key already in memory. Resetting the fake clears its counters and behavior. Gateway health history persists across scenarios.

```powershell
$f = 'http://127.0.0.1:9001'
$g = 'http://127.0.0.1:8001'
$auth = @{Authorization = "Bearer $ReviewKey"}
$body = '{"model":"llama-3.1-8b-instant","stream":false,"messages":[{"role":"user","content":"Scenario A retry test"}]}'
$stream = '{"model":"default","stream":true,"messages":[{"role":"user","content":"Scenario C streaming failure test"}]}'

function Invoke-ReviewScenario($Config, $Payload) {
    $ErrorActionPreference = 'Stop'
    Invoke-RestMethod "$f/_control/reset" -Method Post | Out-Null
    Invoke-RestMethod "$f/_control" -Method Post -ContentType application/json -Body $Config | Out-Null
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $response = Invoke-WebRequest -UseBasicParsing -MaximumRedirection 0 -Method Post -Headers $auth -Uri "$g/v1/chat/completions" -ContentType application/json -Body $Payload
    $timer.Stop()
    $stats = (Invoke-RestMethod "$f/_control").stats
    $response.StatusCode
    $response.Headers['X-Gateway-Provider']
    $response.Headers['X-Gateway-Fallbacks']
    if ($response.Content -is [byte[]]) {
        [Text.Encoding]::UTF8.GetString($response.Content)
    } else {
        $response.Content
    }
    $timer.Elapsed.TotalSeconds
    $stats | ConvertTo-Json -Depth 6
    if ($stats.total -eq 2) { $stats.recent[1].at - $stats.recent[0].at }
    Invoke-RestMethod "$g/v1/providers/status" -Headers $auth | ConvertTo-Json -Depth 6
}

Invoke-ReviewScenario '{"fail_next":2,"error_status":503}' $body
Invoke-ReviewScenario '{"script":["429","ok"],"retry_after":2}' $body
Invoke-ReviewScenario '{"stream_cut_after":2}' $stream
```

## Observed results

| Scenario | Expected | Fake-provider calls in order | Gateway result | Verdict |
|---|---|---|---|---|
| A | Recover on attempt three | 3 calls, 503 → 503 → 200 | Groq HTTP 200, 2 retries, 0 fallbacks, 0.9076 s | Pass |
| B | Wait at least 2 s | 2 calls, 429 → 200 | Groq HTTP 200, 1 retry, 0 fallbacks, 2.0389695 s | Pass |
| C | Surface the failure without restarting | 1 call, HTTP 200 then generator failure | Gemini HTTP 200, 2 content chunks, SSE error, 0 retries or fallbacks | Pass |

A and B returned “Hello from the fake provider” with finish reason `stop`. For B, subtracting the two recorded upstream timestamps gave **2.0099114 s**. The gateway scheduled 2.00 s.

For C, `default` selected `gemini-3.6-flash`. The fake logged `RuntimeError: simulated connection drop mid-stream` after sending HTTP 200. The gateway emitted the assistant role, then `"Hello "` and `"from "`, followed by the event below. There was no `[DONE]`. The role event explains why the gateway counted three chunks.

```text
data: {"error": {"message": "Could not reach gemini (RemoteProtocolError)", "type": "api_error", "code": "provider_unreachable", "provider": "gemini"}}
```

### Gateway log excerpts in scenario order

```text
provider_retry provider=groq failed_attempt=1/3 code=provider_error wait=0.19s
provider_retry provider=groq failed_attempt=2/3 code=provider_error wait=0.62s
provider_retry provider=groq failed_attempt=1/3 code=provider_rate_limited wait=2.00s
stream_failed provider=gemini code=provider_unreachable chunks=3
SSE stream closed (completed=False, outcome=error, chunks=3)
```

### Authenticated provider status

Initially the provider list was empty. The endpoint exposes the health tracker's consecutive failures and the breaker's state separately.

| Checkpoint | Provider | Total calls | Consecutive failures | Health | Breaker |
|---|---|---:|---:|---|---|
| After A | Groq | 3 | 0 | healthy | closed |
| After B | Groq | 5 | 0 | down | closed |
| After C | Groq | 5 | 0 | down | closed |
| After C | Gemini | 1 | 1 | healthy | closed |

## Findings and proposed review comments

Both comments are **B — non-blocking design questions**. No confirmed implementation defect (A) or test setup issue (C) surfaced in these runs.

1. **Groq, [health calculation](../../app/provider_health.py#L204).** Three of five attempts failed within the 60-second window. The 60% error rate exceeded the 50% threshold once the sample count reached five. Both client requests succeeded. Could we show attempt-level reliability alongside the final client outcome so operators can see retry recovery?
2. **Gemini, [small samples](../../app/provider_health.py#L225).** The only stream failed, yet the status was `healthy`. One sample provides little evidence of health. Could we expose `unknown` or an insufficient-sample flag until enough observations arrive, while preserving the consecutive-failure rule?

## Three technical learnings

1. [Retry scheduling](../../app/resilience.py#L98) uses full jitter under an exponential cap. A numeric Retry-After raises the wait to at least the requested duration. A value above the cap ends retries for that target.
2. [The chat handler](../../app/main.py#L130) tracks individual attempts. Each guarded attempt can affect the breaker. Success resets consecutive failures while rolling health retains earlier errors. Eligible failures can advance the route after retries.
3. [Streaming](../../app/streaming.py#L179) keeps the breaker guard through iteration. After the first chunk, the gateway reports a failure in SSE. HTTP 200 alone cannot establish completion.

## Three questions for Person A

1. Where should the gateway record the final logical outcome alongside upstream attempt metrics?
2. What minimum evidence should justify a healthy label for a new provider?
3. When Retry-After exceeds the delay cap, should fallback skip other models sharing the same provider quota?

## Coverage limitations

The [contract](../contracts.md#retry-policy) and [error mapping](../../app/providers/base.py#L254) distinguish retryable HTTPX timeouts (504) from transport failures (502). The Groq and Gemini adapters use that mapping. Scenario C exercised a protocol failure. No manual timeout, retry exhaustion, successful fallback, client disconnect, breaker opening, cooldown, concurrent probe, recovery, live Redis or external provider test ran in this batch. The buffered SSE capture verifies event order and termination, without measuring arrival latency.

Related automated coverage includes [retry timing](../../tests/test_retries.py#L127), [timeouts](../../tests/test_error_timeouts.py#L138), [open-circuit routing](../../tests/test_e2e.py#L657) and [Gemini stream failure](../../tests/test_breaker_integration.py#L262). These tests were inspected during documentation and were last run in Step 1.

## Post-Review Cleanup

- Revoked the temporary API key and verified that using it on `GET /v1/models` returned HTTP 401.
- Stopped the isolated gateway and fake provider and verified that ports 8001 and 9001 were released.
- Preserved the existing Docker infrastructure and database data.

## Review Recommendation

I found no merge-blocking defect in the tested retry, fallback and streaming paths.
The two provider-health classification observations remain non-blocking discussion points.

This review did not independently verify live Redis behavior, breaker recovery or external provider behavior.
Broader release readiness remains subject to the remaining Week 2 checks and joint review.
