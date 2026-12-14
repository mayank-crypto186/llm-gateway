
# Contracts (agreed Day 1)

## Provider interface

See `app/providers/base.py`. Owner: Person A.

- `chat(req) -> ChatCompletionResponse`
- `stream(req) -> async iterator of ChatCompletionChunk`
- `health() -> bool`
- Errors raised as `ProviderError(status_code, code, message, retryable)`

## Redis key names

- `rl:{api_key_id}` — rate limit bucket (Person B)
- `budget:{api_key_id}:{yyyymmdd}` — daily spend (Person B)
- `cb:{provider}` — circuit breaker state (Person A)
- `cache:exact:{hash}` — exact-match cache (Person A)
- `cache:sem:{id}` — semantic cache entries (Person A)

## Postgres schema

`api_keys`: id, key_hash, name, created_at, revoked, rpm_limit, daily_budget, monthly_budget

`usage_logs`: id, key_id, request_id, model, provider, prompt_tokens, completion_tokens, cost, latency_ms, cache_hit, status, created_at

## Provider error normalization

Adapters raise:

`ProviderError(status_code, code, message, retryable, provider, upstream_status)`.

| Situation | Status | Code | Type | Retryable |
|---|---|---|---|---|
| Provider 401/403 (our key is bad) | 502 | provider_auth_error | api_error | no |
| Provider 429 | 429 | provider_rate_limited | rate_limit_error | yes |
| Provider 5xx | 502 | provider_error | api_error | yes |
| Provider 408/504 or network timeout | 504 | provider_timeout | timeout_error | yes |
| Connection failure | 502 | provider_unreachable | api_error | yes |
| Provider 4xx (other) | same | provider_bad_request | invalid_request_error | no (409 yes) |
| Stream ended early | 502 | stream_truncated | api_error | no |
| Unsupported input (image, tool role, n>1) | 400 | unsupported_* | invalid_request_error | no |

Client body:

`{"error": {"message", "type", "code", "provider"}}`

Provider is omitted when unknown.

Timeouts (environment variables, seconds):

- `PROVIDER_CONNECT_TIMEOUT=5`
- `PROVIDER_READ_TIMEOUT=60`
- `PROVIDER_STREAM_READ_TIMEOUT=60` (maximum gap between chunks)
- `PROVIDER_WRITE_TIMEOUT=10`
- `PROVIDER_POOL_TIMEOUT=5`

## Streaming errors (`stream: true`)

- Errors that happen **before the first chunk** (bad provider key, 503, timeout, unsupported input, blocked prompt) are returned as a normal JSON response with the matching HTTP status and standard error body.
- Errors that happen **after streaming has started** cannot change the HTTP status (headers are already sent, status 200). The gateway sends one SSE event using the same standard error body, then closes the stream:

  `data: {"error": {"message": "...", "type": "api_error", "code": "stream_truncated", "provider": "gemini"}}`

- `data: [DONE]` is sent only after a stream that completed normally.
- A stream that ends without `[DONE]` (error event or dropped connection) did not finish. Clients must not treat partial text as a complete answer.
- A stream that ends early without a finish reason is reported as `stream_truncated`.
- A client disconnect stops the upstream provider stream and closes the connection.
- Mid-stream failure handling is a first version; Week 2 Day 5 finalizes it.

## Retry policy

- Applies to provider calls made by `/v1/chat/completions`, wrapped by `call_with_retries` in `app/resilience.py`.
- Retried: errors with `retryable=true` (429, 5xx, timeouts, connection failures).
- Never retried: 4xx client errors, auth errors, unsupported input, stream_truncated.
- Backoff: exponential with full jitter. Wait before retry n is a random value between 0 and `min(RETRY_MAX_DELAY, RETRY_BASE_DELAY * 2^n)`.
- `Retry-After` (numeric seconds) raises the wait. If it exceeds `RETRY_MAX_DELAY`, the gateway stops retrying and returns the error.
- Streaming: retried only before the first chunk is sent. Failures after that are never retried.
- Settings: `RETRY_MAX_RETRIES=2`, `RETRY_BASE_DELAY=0.5`, `RETRY_MAX_DELAY=8`.
- Logs: a WARNING per retry (`provider_retry provider=... failed_attempt=1/3 code=... wait=...s`) and one when giving up (`provider_giving_up`).
- Worst-case latency is about (retries + 1) × read timeout plus waits.

## Provider health tracking (Week 2 Day 3)

### HealthTracker

Implementation: `app/provider_health.py`.

Each provider has an independent rolling health record.

Provider calls are tracked using:

`async with tracker.track(provider_name):`

The context manager:

- Records successful calls and their latency.
- Records provider failures and their latency.
- Re-raises the original exception after recording it.
- Uses the `ProviderError.code` as the recorded error when available.
- Maps generic timeouts to `provider_timeout`.
- Maps other unexpected exceptions to `provider_error`.
- Does not count locally generated client-side 4xx validation errors as provider failures.
- Counts upstream errors, including upstream 4xx responses, as provider failures.
- Excludes `asyncio.CancelledError` and `GeneratorExit` from provider failure statistics.

For streaming calls, tracking covers the provider stream lifecycle. A client disconnect or cancellation must close the upstream stream without recording a provider failure.

### Rolling window and metrics

Default rolling window: **60 seconds**.

The tracker records:

- `total_calls`: total recorded calls.
- `consecutive_failures`: failures since the last successful call.
- `error_rate`: failed calls divided by calls in the rolling window.
- `p50_latency_ms`: median successful-call latency.
- `p95_latency_ms`: 95th percentile successful-call latency.
- `last_success_at`: timestamp of the latest successful call.
- `last_failure_at`: timestamp of the latest failed call.
- `last_error`: latest recorded provider error code.

The rolling window stores up to 500 entries per provider. Expired entries are excluded from window metrics.

### Health classification

Default thresholds:

| Condition | Status |
|---|---|
| No calls in the rolling window | unknown |
| Fewer than 3 consecutive failures, insufficient error-rate sample, and normal latency | healthy |
| At least 3 consecutive failures | down |
| At least 5 calls and error rate >= 50% | down |
| At least 5 calls and error rate >= 20% | degraded |
| p95 successful-call latency >= 5000 ms | degraded |

The `down` conditions take precedence over `degraded`.

The error-rate thresholds require at least 5 calls to avoid classifying a provider based on a very small sample. The consecutive-failure rule can classify a provider as down before that minimum sample is reached.

A successful call resets the consecutive-failure counter.

The overall status is:

- `unknown`: no provider has recent data.
- `healthy`: all providers with known status are healthy.
- `down`: all providers with known status are down.
- `degraded`: mixed statuses or at least one degraded provider.

### Provider status endpoint

`GET /v1/providers/status`

- Requires API-key authentication.
- Returns the overall status and per-provider statistics.
- Provider statistics are maintained in memory by each application instance.
- `breaker_state` remains `null` until circuit-breaker integration is implemented.

## Health and readiness endpoints (Week 2 Day 3)

### Liveness

`GET /health`

- Indicates whether the application process is alive.
- Does not verify that external dependencies are ready.
- Used as a liveness check.

### Readiness

`GET /ready`

- Checks PostgreSQL using a simple query.
- Checks Redis with `PING` when Redis is configured.
- Returns HTTP 200 when all configured dependencies are reachable.
- Returns HTTP 503 when a configured dependency is unavailable or times out.
- Returns `redis: not_configured` only when `REDIS_URL` is empty.
- Does not require API-key authentication.
- Uses a one-second timeout for each dependency check.

The Redis client is initialized during application startup when `REDIS_URL` is configured and closed during application shutdown.

A dependency failure should make the instance unready; it should not be treated as an application liveness failure.


## Circuit Breaker

- One circuit breaker per provider, shared across all its models.
- Supports three states: closed, open and half-open.
- Opens after `BREAKER_FAILURE_THRESHOLD` consecutive provider failures (default: 5).
- Remains open for `BREAKER_COOLDOWN_SECONDS` (default: 30 seconds).
- Allows one half-open probe after the cooldown. Success closes the circuit; failure reopens it.
- Abandoned probes are replaced after `BREAKER_PROBE_LEASE_SECONDS` (default: 90 seconds).
- Counts retryable provider errors, authentication failures, truncated streams, empty responses and invalid stream data.
- Excludes client errors, upstream 404 errors, missing API keys, cancellations and circuit-open rejections.
- Open circuits return HTTP 503 with `provider_circuit_open` and a `Retry-After` header when the circuit-open error reaches the client.
- Circuit-open errors are non-retryable but fallback-eligible.
- The breaker wraps individual provider attempts, inside the retry loop and outside the health tracker.
- Streaming protection covers stream opening and the first chunk.
- Store failures follow a fail-open policy.
- State transitions are logged as `breaker_opened`, `breaker_half_open` and `breaker_closed`.

### BreakerStore Contract

The store implements five methods:

- `acquire`
- `record_success`
- `record_failure`
- `release`
- `snapshot`

Operations must be atomic per provider and use the caller-provided clock value.

The planned Redis implementation will use:

- Key: `cb:{provider}`
- Fields: `state`, `consecutive_failures`, `opened_at`, `probe_started_at`

All store implementations must pass the shared contract tests in `tests/test_breaker.py`.

### Provider Health Integration

The provider status endpoint can retrieve circuit state using `await app.state.breakers.state_name(provider)`.

Supported states: closed, open, half_open, disabled and unknown.

Redis-backed storage and provider status integration are pending coordination with Person B.

### Probe Ownership and Fencing

- Each half-open probe receives a unique `probe_id` from `acquire()`.
- Normal requests and rejected permits receive `probe_id=None`.
- `record_success()`, `record_failure()` and `release()` accept `probe_id: str | None` instead of `probe: bool`.
- Half-open mutations must atomically validate probe ownership.
- Stale probe operations must not modify the current breaker state.
- Lease expiry permits replacement with a new unique probe ID.
- Probe ownership is cleared on valid success, failure or release.
- Both in-memory and Redis stores must satisfy the shared contract tests.