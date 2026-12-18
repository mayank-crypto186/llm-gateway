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

## Per-key request rate limiter

The standalone limiter exposes `await check(api_key_id, limit_per_min, burst=None, cost=1)`.
Pass the authenticated database UUID as a
`UUID` object or a hyphenated UUID string. Both map to `rl:{api_key_id}` with
the canonical lowercase UUID. Raw credentials and authorization headers must
never appear in Redis keys or logs because diagnostics can expose them.

- The bucket starts full. Capacity defaults to `limit_per_min`, or `burst`
  when supplied. It refills at `limit_per_min / 60` tokens per second up to
  capacity. A successful request consumes `cost` tokens. Rejection consumes none.
- Rate, capacity and cost must be integers from 1 through 2,147,483,647.
  Cost cannot exceed capacity. This matches the PostgreSQL integer range
  and keeps scaled balances exact in Lua. Invalid inputs raise `ValueError`.
- One atomic Lua script uses Redis `TIME` in milliseconds and stores `units`
  (60,000 per token) and `ts`. Each decision refreshes the idle TTL to
  `ceil(60 * capacity / limit_per_min) + 60` seconds.
- `RateLimitDecision` reports admission, capacity as `limit`, and whole tokens
  remaining. `retry_after_s` is zero on admission or the wait to afford the
  rejected cost. `reset_after_s` is the wait until full. Both waits round up
  to seconds and assume no further consumption or clock changes.
- If Redis time trails the stored timestamp by at most five seconds, existing
  tokens remain spendable. Refill freezes until catch-up. The outstanding lag
  is included before rounding each refill wait. Larger offsets cannot be
  distinguished from corrupt future timestamps. The script raises a Redis
  error without writing the bucket or refreshing its TTL. Checks can resume
  when the offset returns within tolerance.
- `FailOpenRateLimiter` logs the exception class on connection failures and
  timeouts and allows the request with unknown remaining tokens (`None`)
  and zero waits. Authentication, authorization, script, malformed state
  and invalid response errors propagate.

## HTTP rate limiting

`GET /v1/models` authenticates the API key before checking quota. Missing,
invalid and revoked keys consume no tokens. Each authenticated key has an
independent bucket keyed by its database UUID. `POST /v1/chat/completions`
is not covered by this HTTP integration.

The bucket starts full. Capacity defaults to the key's `rate_limit_per_min`
unless a burst capacity is configured. Tokens refill continuously at
`rate_limit_per_min / 60` per second, up to capacity. Admission costs one
token. Rejected requests consume none.

When the balance is known, both admitted and rejected requests receive:

| Header | Meaning |
| --- | --- |
| `X-RateLimit-Limit` | Configured bucket capacity in tokens |
| `X-RateLimit-Remaining` | Whole tokens remaining after the decision |
| `X-RateLimit-Reset` | Approximate seconds until full, rounded up, assuming no further consumption |

When fewer than one token remains, the gateway returns HTTP 429.
`Retry-After` gives the seconds until one token is available, rounded up.
For example, an empty bucket at three requests per minute can return
`Retry-After: 20` with this response:

```json
{
  "error": {
    "type": "rate_limit_error",
    "code": "rate_limit_exceeded",
    "message": "Rate limit exceeded. Retry after 20 seconds."
  }
}
```

Redis connection failures and timeouts fail open. Authenticated requests
proceed without the three quota headers while the balance is unknown.
Normal enforcement resumes when Redis recovers. If Redis is disabled or
the client lacks script registration support, no limiter is installed.

## Circuit breaker store

`app/breaker.py` defines the shared `BreakerStore` protocol. All methods are
asynchronous, and state changes must be atomic per provider:

```text
class BreakerStore(Protocol):
    async def acquire(
        self, provider: str, cfg: BreakerConfig, now: float
    ) -> Permit: ...
    async def record_success(
        self, provider: str, cfg: BreakerConfig, now: float,
        probe_id: str | None,
    ) -> Change: ...
    async def record_failure(
        self, provider: str, cfg: BreakerConfig, now: float,
        probe_id: str | None,
    ) -> Change: ...
    async def release(
        self, provider: str, probe_id: str | None
    ) -> None: ...
    async def snapshot(
        self, provider: str, cfg: BreakerConfig, now: float
    ) -> BreakerSnapshot: ...
```

The in-memory store is process-local. `RedisBreakerStore` stores shared state
at `cb:{provider}`, so gateway instances using the same Redis database observe
the same provider breaker state. Redis acquire, success, failure, and release
transitions run as atomic Lua scripts. Snapshot reads are also performed by a
Lua script.

The caller supplies `now` to acquire, success, failure, and snapshot. Redis
does not substitute its server clock: cooldowns, probe leases, and `retry_in`
are calculated from those supplied timestamps. Python generates a UUID probe
candidate for each acquire. The acquire Lua script atomically grants the
half-open permit and stores its candidate as the active `probe_id`. Success,
failure, and release operations validate that ID against the active lease. Once
a replacement ID is stored, operations carrying the old ID cannot alter the
replacement probe's state or lease.

Redis breaker keys have a one-hour TTL. Acquire refreshes the TTL, including
denied acquires. Accepted closed-state success/failure operations, probe
success/failure operations, and owner releases also refresh it. Snapshot reads
and stale operations that make no change do not refresh it.

The request path is fail-open: if Redis operations fail, the breaker allows
provider requests and logs the store error. A failed status snapshot is
reported as `unknown`; readiness independently reports configured Redis as
unavailable and returns not-ready.

### Breaker states

- `closed`: requests are allowed and provider failures are counted toward the
  configured threshold.
- `open`: requests are rejected until the cooldown elapses.
- `half_open`: after cooldown, one leased probe is allowed at a time. If its
  lease expires, another probe can acquire a new ID. Lease expiry does not
  cancel or renew the original in-flight attempt. The replacement probe may
  start while that attempt continues; the original attempt's later result and
  release are ignored because its `probe_id` no longer owns the lease.
- `unknown`: breaker state could not be obtained, or no breaker store is
  configured for the status endpoint.
- `disabled`: breaker configuration is disabled and a store is configured.

`unknown` and `disabled` are status/reporting values; they are not values in
the breaker state enum.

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
| Provider 4xx (other than 401/403, 408, or 429) | same | provider_bad_request | invalid_request_error | no |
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

- Applies to provider calls made by `/v1/chat/completions`. `call_with_fallback()` owns provider selection and fallback; for each target it delegates retry attempts to `call_with_retries()` in `app/resilience.py`.
- Retried: errors with `retryable=true` (429, 5xx, timeouts, connection failures).
- Never retried: other 4xx client errors (including upstream 409), auth errors, unsupported input, stream_truncated.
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
- Does not count locally generated client-side errors, missing API keys, or circuit-open rejections as provider calls or provider failures.
- Counts retryable provider errors and the configured non-retryable provider failure codes as provider failures.
- Records any non-failure `ProviderError` with an `upstream_status` as a neutral provider call. This includes upstream 400 and 404 responses: they increment `total_calls` and rolling-window `calls`, but not errors or consecutive failures, and they do not contribute successful latency samples.
- Excludes locally generated errors without an `upstream_status` from provider-call metrics.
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
- Preserves the existing health snapshot response structure and adds
  `breaker_state` for each provider already present in the health snapshot.
- Reports `closed`, `open`, or `half_open` from the configured store. Reports
  `unknown` if no breaker store is configured or snapshotting fails. Reports
  `disabled` when a store is configured but breaker configuration is disabled.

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

Readiness checks PostgreSQL and Redis independently of circuit-breaker status.
When Redis is configured but unavailable, `/ready` returns not-ready even
though provider requests use the breaker fail-open behavior. If Redis is not
configured, its check is `not_configured` and does not by itself make the
instance unready.

The Redis client is initialized during application startup when `REDIS_URL` is configured and closed during application shutdown.

A dependency failure should make the instance unready; it should not be treated as an application liveness failure.



## Circuit Breaker

- One circuit breaker per provider, shared across all its models.
- Supports three states: closed, open and half-open.
- Opens after `BREAKER_FAILURE_THRESHOLD` consecutive provider failures (default: 5).
- Remains open for `BREAKER_COOLDOWN_SECONDS` (default: 30 seconds).
- Allows one half-open probe after cooldown. Success closes the circuit; failure reopens it.
- Expired probes can be replaced after `BREAKER_PROBE_LEASE_SECONDS` (default: 90 seconds).
- Unique probe IDs prevent stale operations from modifying the active probe.
- Counts retryable provider errors, provider authentication failures, truncated streams, empty responses and invalid stream data.
- Excludes client errors, upstream 404 errors, missing API keys, cancellations and circuit-open rejections.
- Open circuits return HTTP 503 with `provider_circuit_open` and a `Retry-After` header when the error reaches the client.
- Circuit-open errors are non-retryable but fallback-eligible.
- The breaker wraps individual provider attempts, inside the retry loop and outside the health tracker.
- Streaming protection covers the complete upstream stream lifecycle.
- Retry and fallback are allowed only before the first streamed chunk is sent, subject to error eligibility.
- Client cancellation releases an owned half-open probe without recording a provider failure.
- State transitions are logged as `breaker_opened`, `breaker_half_open` and `breaker_closed`.

### Storage Integration

- `InMemoryBreakerStore` supports local development and testing.
- `RedisBreakerStore` provides distributed state using `cb:{provider}`.
- Redis transitions use atomic Lua scripts.
- Both stores implement the shared BreakerStore protocol.
- The application initializes the selected store as `app.state.breaker_store`.
- Store failures follow a fail-open policy.
- Both implementations are verified by shared contract tests in `tests/test_breaker_store.py`.

### Provider Health Integration

- `GET /v1/providers/status` includes `breaker_state` for providers present in the health snapshot.
- Supported reporting values are closed, open, half_open, disabled and unknown.
- Circuit-open rejections are excluded from provider-call metrics.
- Redis readiness is checked independently through `/ready`.

Accounting: the health tracker and the circuit breaker both cover the whole stream,
not only opening it. The breaker permit is acquired before the first chunk and held
until the stream ends. When it ends, the outcome is recorded using the shared failure
policy (`ProviderError.counts_against_provider`): provider-side failures count
against the provider, client or neutral errors do not. A client disconnect releases a
half-open probe without a verdict. Retries and fallback still apply only before the
first chunk.

## Token usage (Week 3 Day 1)

- Provider-reported usage is the source of truth. Groq usage passes through;
  Gemini usage comes from `usageMetadata`, with completion tokens calculated
  as total minus prompt tokens, including reported thinking tokens.
- When provider usage is missing (all zeros), the gateway estimates usage
  using `TOKEN_ENCODING` (default: `cl100k_base`) and chat-format overhead
  (3 per message, 1 per name, and 3 for reply priming). Estimates are approximate
  for other tokenizers. Non-text content is not counted.
- The encoder loads in a background thread at startup. If it is disabled,
  unavailable, or still loading, estimation uses UTF-8 bytes divided by 4,
  rounded up.
- Successful non-streaming responses include
  `X-Gateway-Usage-Source: provider|estimated`.
- Usage is logged at INFO through `gateway.usage` with the message `usage`.
  Structured fields are supplied through Python logging's `extra` parameter:

  | Field | Type | Description |
  |---|---|---|
  | `provider` | string | Selected provider |
  | `model` | string | Selected upstream model |
  | `prompt_tokens` | integer | Input token count |
  | `completion_tokens` | integer | Output token count |
  | `total_tokens` | integer | Total token count |
  | `source` | string | `provider` or `estimated` |

  Example JSON log (standard logging metadata omitted):

  ```json
  {
    "logger": "gateway.usage",
    "msg": "usage",
    "provider": "gemini",
    "model": "gemini-3.6-flash",
    "prompt_tokens": 14,
    "completion_tokens": 322,
    "total_tokens": 336,
    "source": "provider"
  }
  ```

  Token counts match the settled response usage. Logs never contain prompt
  or completion content.
- Streaming usage counting is deferred to Week 3 Day 3.

### Measured Token Estimation Comparison

Model: `gemini-3.6-flash`

Tokenizer: `cl100k_base`

| Prompt type      | Provider tokens | Estimated tokens |    Error |
| ---------------- | --------------: | ---------------: | -------: |
| Short English    |              14 |               24 |  +71.43% |
| Long English     |              40 |               54 |  +35.00% |
| Programming code |              17 |               26 |  +52.94% |
| Hindi            |              21 |               62 | +195.24% |
| Paragraph        |              32 |               42 |  +31.25% |

- Mean absolute error: 16.8 tokens.
- Mean absolute percentage error: 77.17%.
- All five measured prompts were overestimated.
- Hindi demonstrated the largest estimation difference.
