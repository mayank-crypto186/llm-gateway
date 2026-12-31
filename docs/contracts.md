# Contracts (agreed Day 1)

## Provider interface

See `app/providers/base.py`. Owner: Person A.

- `chat(req) -> ChatCompletionResponse`
- `stream(req) -> async iterator of ChatCompletionChunk`
- `health() -> bool`
- Errors raised as `ProviderError(status_code, code, message, retryable)`

## Redis key names

- `rl:{api_key_id}` — rate limit bucket (Person B)
- `gw:spend:{api_key_id}:d:{YYYYMMDD}` — daily spend in UTC (Person B)
- `gw:spend:{api_key_id}:m:{YYYYMM}` — monthly spend in UTC (Person B)
- `cb:{provider}` — circuit breaker state (Person A)
- `cache:exact:{sha256}` — exact-match cache (Person A)
- `cache:sem:{id}` — semantic cache entries (Person A)

## Chat budgets (Week 3 Day 4)

Streaming and non-streaming chat requests share the same daily and monthly
budget check after authentication and rate limiting. A budget rejection
consumes a rate-limit token when the limiter is active. Both paths reject
a zero daily or monthly limit without reading spend counters, even during outages.
If both are zero, the daily reset applies. NULL disables that limit.
With Redis configured, positive limits are checked before the first provider
attempt. Daily takes precedence when both positive limits are reached.
HTTP 402 `budget_exceeded` returns an error of type `budget_error` with
`budget` (daily or monthly), `reset_at` (ISO 8601 UTC) and `retry_after_s`.
`X-Budget-Reset` and `Retry-After` mirror the reset time and delay.
`X-Budget-Daily-Remaining` and `X-Budget-Monthly-Remaining` show known
balances at request start in USD rounded down to six decimal places.
Checks do not reserve funds. A request
or concurrent requests can overshoot a soft limit. Multiple requests can
all pass against the same balance. An estimate only checks projected spend.
There are no reservations or refunds.

For non-streaming responses, make one settlement attempt for the final serving
model's known cost after retries and fallback, including costs based on
estimated usage. Settlement is independent of asynchronous PostgreSQL usage
logging and uses the same calculated Decimal cost as the response header and
usage record when those are available. This does not guarantee durable
exactly-once accounting. Unknown prices retain the pricing warning and
successful response without a spend write. The recording time determines the
UTC period. Counters expire after 2 and 40 days respectively.

For a stream, the usage hook calculates the serving model's cost once from
reported usage or an estimate of the observed text. It queues the PostgreSQL
record when logging is enabled. After closing the upstream stream, the
gateway attempts one Redis settlement for the same known cost, even if the
writer is disabled. Failed or disconnected streams include partial usage,
including prefetched output. Estimates may differ from actual provider charges.

Redis connectivity failures allow requests by default. With
`BUDGET_FAIL_OPEN=false`, startup requires a nonempty `REDIS_URL`. Connectivity
failure during a required check returns HTTP 503 `budget_unavailable` with
`Retry-After: 5`. With both limits NULL, skip the check even in strict mode
and still attempt to record known costs. With Redis disabled in default mode
there is no tracker.

If a required check finds an invalid Redis counter, both modes reject the
request with HTTP 503 `budget_unavailable` and `Retry-After: 5`. The gateway
leaves the counters intact.

An expected storage failure after provider success is logged at ERROR and
the completed response is preserved. A lost reply may mean the write already
succeeded. Settlement sends EVAL once through the shared pool, bypassing
client command retries even when enabled by URL. There is no durable reconciliation or
deduplication here. Missed writes or Redis data loss can undercount spending.
Stream cleanup shields settlement from client disconnects and gives the
Redis attempt a two-second deadline after upstream cleanup. A timeout leaves
the write unconfirmed and does not undo the queued PostgreSQL record.
Unexpected tracker defects are logged separately at the HTTP boundary
without exception contents or replaying the write.

### Precision coordination decision

Use the ten decimal places of PR #33's final USD total for spend counters.
One integer unit equals USD 0.0000000001. The nine-place reference scale
would discard part of some charges. Pass the calculated Decimal directly,
without converting through a float or summing rounded price components.
The Redis script validates both counters and both sums before writing either
key or changing expiry. Missing keys start at zero. Existing values must be
canonical nonnegative decimal integers no larger than 9223372036854775807.
The configured daily and monthly limits retain four decimal places.

Existing PostgreSQL volumes require `db/migrations/002_monthly_budget.sql`
before deploying the updated authentication and key-management queries.
Updating `db/init.sql` alone only affects newly initialized databases.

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

`GET /v1/models` and `POST /v1/chat/completions` authenticate before checking quota. Missing,
invalid and revoked keys consume no tokens. Each authenticated key has an
independent bucket keyed by its database UUID, shared by both routes.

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

`api_keys`: `id` (UUID primary key), `name`, `key_prefix`, `key_hash` (unique),
`rate_limit_per_min`, `daily_budget_usd` (NUMERIC(10,4)), `monthly_budget_usd`
(NUMERIC(12,4)), `created_at`, `revoked_at` (NULL while active).
The CLI rejects negative, non-finite or out-of-range limits and amounts
that would require rounding to fit the column.

`usage_logs`: the usage-logging implementation persists settled chat usage in
PostgreSQL. The complete column list and delivery guarantees are documented in
[Week 3 Day 3 — Asynchronous Usage Logging](#week-3-day-3--asynchronous-usage-logging).

## Provider error normalization

Adapters raise:

`ProviderError(status_code, code, message, retryable, provider, upstream_status)`.

| Situation | Status | Code | Type | Retryable |
|---|---|---|---|---|
| Provider 401/403 (our key is bad) | 502 | provider_auth_error | api_error | no |
| Provider 429 | 429 | provider_rate_limited | rate_limit_error | yes |
| Provider 5xx | 502 | provider_error | api_error | yes |
| Invalid non-streaming completion response (including invalid cached-token metadata) | 502 | provider_error | api_error | no |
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
- Mid-stream error handling and explicit ASGI response-level cleanup were completed in Week 2 Day 5. No retry or fallback occurs after the first chunk; a disconnect releases upstream resources and any owned half-open probe without recording a provider failure.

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
The application lifespan uses `AsyncExitStack`: the database lifespan is entered first, and Redis and provider clients are registered for cleanup as soon as they are created. If routing or pricing initialization fails, already-initialized resources are closed. A missing or invalid pricing file raises `PriceConfigError` and prevents successful startup.

A dependency failure should make the instance unready; it should not be treated as an application liveness failure.



## Circuit Breaker

- One circuit breaker per provider, shared across all its models.
- Supports three states: closed, open and half-open.
- Opens after `BREAKER_FAILURE_THRESHOLD` consecutive provider failures (default: 5).
- Remains open for `BREAKER_COOLDOWN_SECONDS` (default: 30 seconds).
- Allows one half-open probe after cooldown. Success closes the circuit; failure reopens it.
- Expired probes can be replaced after `BREAKER_PROBE_LEASE_SECONDS` (default: 90 seconds).
- Unique probe IDs prevent stale operations from modifying the active probe.
- `ProviderError.counts_against_provider` counts provider-wide retryable errors,
  provider-wide authentication failures, truncated streams, empty responses and
  invalid stream data. Credential-local authentication failures, resource-specific
  permission denials and unconfirmed 429s are neutral. See
  [Provider credential admission and failures](#provider-credential-admission-and-failures).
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
  Gemini input combines `promptTokenCount` and any `toolUsePromptTokenCount`.
  Completion tokens equal the reported total minus this combined input.
  If the total is missing, the gateway requires prompt and candidate counts
  and uses candidates plus any reported thinking tokens for completion.
  An explicit zero candidate count is valid. Missing prompt data or a missing
  total and candidate count leaves usage unavailable for that event. Without
  usable metadata, the gateway estimates usage from text. A total must cover
  the reported components and match their sum when all four are present.
  See [Gemini UsageMetadata](https://aistudio.google.com/api-reference/generate-content#UsageMetadata).
- Provider-reported cached tokens are a subset of prompt tokens, not additional
  tokens. Day 2 preserves Groq's `usage.prompt_tokens_details.cached_tokens`
  and normalizes Gemini's `usageMetadata.cachedContentTokenCount` into the
  same field. Cached tokens do not change the provider's total token count.
  Absent cache metadata is not fabricated, and an explicitly reported zero
  remains zero. Estimated usage never assumes cache hits.
- A reported cached-token count must be a non-negative integer and cannot
  exceed prompt tokens. Invalid metadata is rejected with a normalized
  HTTP 502 `provider_error` response for non-streaming requests.
  When cache metadata is absent, the original three-count response shape
  is preserved.
- Day 4 shared usage contract for both chat paths: provider usage must
  explicitly supply prompt and completion counts. Either may be zero.
  An omitted total is their sum. An inconsistent total, a missing component
  or all-zero counts trigger estimation of both components. Never infer the
  billable split from a total alone. Streams retain the latest complete
  breakdown across empty or incomplete events, including after finish.
- When no usable breakdown is available, the gateway estimates usage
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
  | `cached_tokens` | integer or null | Provider-reported cached prompt tokens; null if unknown |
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
    "cached_tokens": null,
    "source": "provider"
  }
  ```

  Token counts match the settled response usage. Logs never contain prompt
  or completion content.
- Streaming usage and cost accounting is implemented for the asynchronous
  PostgreSQL usage records described in Week 3 Day 3. Redis budget pre-checks
  also apply to streaming requests, with known spend settled during cleanup.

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

## Model routing and fallback

- Model routes are configured in `app/model_routes.yaml` (override with
  `MODEL_ROUTES_PATH`). Direct model names map to a provider; model groups
  contain an ordered list of provider/model targets. Names must be unique.
- The routing rules layer resolves a configured routed model before calling
  `Router.resolve`. Unknown names still return HTTP 404 `model_not_found`
  before making a provider request.
- Authenticated `GET /v1/models` advertises the configured model names and
  groups (including `cheap-first`). Routed aliases such as `auto` are not
  advertised by this endpoint yet.
- Each target gets its own retry attempts. Fallback can occur for eligible
  provider failures, including circuit-open rejections, missing or invalid
  provider credentials and upstream 404 responses. Unsupported client input
  does not trigger fallback.
- Eligible pre-first-chunk stream failures can fall back; no retry or
  fallback occurs once streaming has started.
- If all targets fail, the final target's error is returned.
- Successful responses identify the serving provider and model through
  `X-Gateway-Provider`, `X-Gateway-Model` and `X-Gateway-Fallbacks`.
- Retry/fallback logs include `provider_fallback` and `fallback_exhausted`.

### Provider credential admission and failures

For Gemini, a confirmed invalid credential (including HTTP 401) is quarantined
for one hour. A 403 with structured IAM permission denial is resource-scoped.
Other inconclusive or unreadable 403s are unconfirmed. Neither denial quarantines
a key or increments the provider breaker. All three return sanitized
`provider_auth_error` and allow the next eligible target without retrying the
same target. Genuine 503s and provider timeouts still count against the breaker.

| Throttle evidence | Cooldown and retry on this target | Breaker and health |
|---|---|---|
| Confirmed credential limit | Cool that key. An existing retry may use another eligible key. | Neutral |
| Confirmed provider/project limit | No individual penalty. Respect Retry-After within the existing retry budget, without a special key rotation attempt. | Provider failure |
| Unconfirmed 429 | Rest the responding key as a precaution. An existing retry may try another eligible key. | Neutral, scope unknown |
| Pool exhausted by cooldowns or predictive quota | No upstream request or same-target retry. Return the earliest known retry guidance. | Neutral, temporarily degraded |

Neither Groq nor Gemini currently has a verified scope signal here. Both ignore
`X-RateLimit-Scope` and treat 429s as unconfirmed, even with a single key.
Confirmed scopes are adapter extension points only. Exhaustion cannot prove
shared quota. After observing throttling or pool exhaustion, health reads
the pool's current monotonic deadlines. A credential must clear both its
cooldown and any observed predictive RPM denial. The earliest eligible key
ends pool degradation. Persistent quarantine has no known expiry, and its
retry hint is only a recheck interval. A fresh positive RPM decision can
clear the estimate early. HTTP cleanup and late successes never reset timers.
This local estimate neither authorizes dispatch nor shortens upstream backoff.
Per-key throttle counts track cooldowns.
Upstream throttles use `provider_rate_limited`, exhausted admissions use
`provider_keys_unavailable`. Both allow fallback before streaming begins.
No retry or fallback occurs after output starts.

Configured provider RPM requires Redis. Startup runs a Lua probe under each
configured provider's `gw:provider_rl:<provider>:probe:<uuid>` namespace.
It checks absence, TIME, HMGET, HSET, EXPIRE and PTTL, requires DEL for atomic
cleanup and sets a ten-second backup expiry. It checks direct PTTL on a fresh
`gw:keycool:<provider>:probe:<uuid>` name. Probe access cannot guarantee
per-fingerprint ACLs or future availability. Runtime admission still fails
closed with sanitized 503 `provider_rpm_unavailable` if enforcement fails.
It neither dispatches upstream nor counts a provider failure.

### Active models and migration (Week 3 Day 2)

| Model | Provider |
|---|---|
| `gemini-3.6-flash` | Gemini |
| `gemini-3.8-flash` | Gemini |
| `openai/gpt-oss-20b` | Groq |

The `default` group routes in this order:

1. Gemini 3.6 Flash.
2. Gemini 3.8 Flash.
3. Groq GPT-OSS 20B.

The two previous model IDs are unavailable through the project's current
provider setup and have intentionally been removed from the shipped routes.

| Removed model ID | Recommended replacement |
|---|---|
| `gemini-3.7-flash` | `gemini-3.8-flash` |
| `llama-3.1-8b-instant` | `openai/gpt-oss-20b` |

This is a breaking change for clients explicitly requesting removed model
IDs. Requests for these IDs return HTTP 404 `model_not_found`, without a
provider call, and the removed names are no longer advertised in
`GET /v1/models`. Clients can use the replacement IDs or the `default`
group. No silent aliases are created because model capabilities, behavior
and pricing may differ. Live compatibility of the replacement models is
not established by mocked integration tests.

## Cost calculation (Week 3 Day 2)

- Model prices are maintained in `app/model_prices.yaml`.
  `PRICES_PATH` can override the configured file.
- Prices are expressed in USD per 1,000,000 tokens and represent standard
  paid-tier list prices, irrespective of the API account's free-tier usage.
- Cost is calculated from settled prompt and completion token counts using
  the actual serving provider and model.
- Provider-reported usage takes priority over estimated usage.
- Input, cached input and output rates are tracked separately. Gemini output
  usage includes reported thinking tokens.
- Every shipped routed model must have a complete standard input/output
  pricing entry, as verified by the pricing contract tests.

### Pricing configuration and effective dates

Prices checked on 2026-12-18 (USD per million tokens):

| Model | Input | Cached input | Output |
|---|---:|---:|---:|
| `gemini-3.6-flash` | 0.75 | 0.075 | 3.75 |
| `gemini-3.8-flash` | 0.75 | 0.075 | 3.75 |
| `openai/gpt-oss-20b` | 0.17 | 0.09 | 0.36 |

Both Gemini models have scheduled replacement rates effective 2027-01-01:

| Input | Cached input | Output |
|---:|---:|---:|
| 1.50 | 0.15 | 7.50 |

Pricing references:

- https://aistudio.google.com/docs/pricing
- https://console.groq.com/docs/model/openai/gpt-oss-20b
- https://console.groq.com/docs/prompt-caching

The Groq cached-input rate is the published model-specific list rate,
rather than a rate derived from the general percentage discount.

The YAML file has a `currency: USD` field and a `models` mapping. Model
entries include `provider`, `input`, `output`, optional `cached_input`,
and pricing provenance (`as_of` and `source`). A price of `null` means
unknown, not free.

An optional `scheduled` list contains dated replacement rates. Each entry
requires `effective_from` (an ISO date), `input`, `cached_input` and
`output`. Scheduled entries inherit the base model's source and lookup
date unless overridden. The most recent effective entry at or before the
current UTC date is used. Before the earliest scheduled date, the base
rates apply. A scheduled price change does not require an application
restart. Future changes not present in the file still require maintenance.

Invalid prices, unknown providers, malformed configuration, invalid dates,
duplicate effective dates and cached rates above the standard input rate
are rejected. A missing or unreadable file fails startup; an explicitly
unknown or incomplete model price produces an unknown cost.

### Cost formula

Using settled usage:

```text
uncached_tokens = prompt_tokens - cached_tokens

raw_input_cost =
    (uncached_tokens * input_price
     + cached_tokens * cached_input_price) / 1,000,000

raw_output_cost = completion_tokens * output_price / 1,000,000

total_cost_usd = round_half_up(raw_input_cost + raw_output_cost, 10)
```

Calculations use `Decimal`. The total is rounded after adding the
unrounded input and output costs, to ten decimal places using
`ROUND_HALF_UP`. Individually rounded input and output amounts are for
reporting only; their sum may differ from the rounded total by one unit
of precision.

### Missing pricing and cache metadata

- Missing cached-token metadata and estimated usage use the standard
  input rate for every prompt token.
- Invalid cached-token counts are rejected by the usage schema; direct
  cost calculation with invalid token counts returns an unknown cost.
- A positive provider-reported cache hit with no configured cached-input
  price produces an unknown cost rather than inventing a discount.
- Missing or incomplete standard pricing also produces an unknown cost.
  Unknown costs are never reported as zero. A genuinely configured free
  price or zero-token usage may produce a known zero cost.

### Response header

Successful non-streaming responses include `X-Gateway-Cost-USD` when
the cost is known. The value is a fixed-point USD decimal string with
ten decimal places.

Example: `X-Gateway-Cost-USD: 0.0000026500` for five prompt and five
completion tokens on the listed Groq model without reported cache hits.

If cost is unknown, the cost header is omitted. The response body retains
the OpenAI-compatible usage schema and `X-Gateway-Usage-Source` identifies
the source of the token counts.

### Fallback behaviour

Cost is calculated using the actual serving provider and model, not the
originally requested model or group name. This also applies to cache
discounts and effective-date pricing. The current per-response estimate
does not account for unreported costs from failed upstream attempts.

### Cost logging

The `gateway.usage` logger retains a formatted cost message and supplies
structured fields for querying and aggregation.

| Field | Type | Description |
|---|---|---|
| `provider` | string | Actual serving provider |
| `model` | string | Actual serving model |
| `prompt_tokens` | integer | Settled prompt token count |
| `completion_tokens` | integer | Settled completion token count |
| `total_tokens` | integer | Settled total token count |
| `cached_tokens` | integer | Cached tokens used in cost calculation; zero if no discount is assumed |
| `uncached_tokens` | integer | Prompt tokens charged at the standard rate |
| `cost_usd` | decimal string | Total cost, ten decimal places |
| `input_usd` | decimal string | Input cost, ten decimal places |
| `output_usd` | decimal string | Output cost, ten decimal places |
| `usage_source` | string | `provider` or `estimated` |
| `request_id` | string | Request correlation supplied by logging context |

For example, 1,000 prompt tokens (400 cached) and 500 completion tokens
on Groq GPT-OSS 20B yield:

```text
uncached input: 600 * 0.17 / 1,000,000 = 0.0001020000
cached input:   400 * 0.09 / 1,000,000 = 0.0000360000
input cost:                            0.0001380000
output cost:    500 * 0.36 / 1,000,000 = 0.0001800000
total cost:                            0.0003180000
```

Cost, usage and access logs can be correlated via the request ID.
Prompt and completion content is excluded from usage and cost logs.

### Limitations

- Calculated costs are configured token-based estimates, not verified
  provider invoices.
- Estimates without cache metadata assume the standard input rate.
- Cache storage fees, grounding, tooling, alternate service tiers and
  other additional charges are outside the current calculation.
- The gateway selects scheduled rates by UTC date at cost calculation time.
- Streaming usage and cost are calculated for asynchronous PostgreSQL usage
  records. The normal non-streaming cost header is not available for the final
  stream cost because HTTP headers have already been sent.


## Week 3 Day 3 — Asynchronous Usage Logging

### PostgreSQL usage records

The gateway persists settled chat usage in the `usage_logs`
PostgreSQL table.

| Column | Description |
|---|---|
| `id` | Unique usage record UUID |
| `created_at` | UTC record creation timestamp |
| `key_id` | Authenticated API-key UUID stored as text |
| `request_id` | Request correlation identifier |
| `requested_model` | Original client model, group or routed alias (e.g. `auto`) |
| `provider` | Serving provider, when known |
| `model` | Actual serving model, when known |
| `status` | `ok`, `error` or `disconnected` |
| `error_code` | Normalized error code, when applicable |
| `streamed` | Whether the request uses streaming |
| `fallbacks` | Number of fallback targets skipped |
| `prompt_tokens` | Input token count |
| `completion_tokens` | Output token count |
| `total_tokens` | Total token count |
| `usage_source` | `provider`, `estimated` or NULL |
| `cost_usd` | Calculated Decimal cost, or NULL when unknown |
| `latency_ms` | Request processing duration in milliseconds |
| `cache_hit` | True for responses served from the response cache; false otherwise. |
| `route_tier` | Selected tier, or NULL when not routed. |
| `route_rule` | Matching rule name, `default`, `override`, `disabled`, or NULL when not routed. |

Usage records do not contain raw API keys, prompts or
completion content.

API-key attribution uses `api_keys.id::text`.

### Asynchronous persistence

- Records are queued using a bounded in-memory asyncio queue.
- A background worker writes records to PostgreSQL in batches.
- Database writes are not awaited by the chat request handler.
- Unique record UUIDs and `ON CONFLICT DO NOTHING` prevent
  duplicate inserts when a write is retried.
- Database failures are logged without changing the chat
  response.
- Invalid records can be isolated from other batch records.
- Graceful application shutdown attempts to flush pending
  records before closing the database pool.
- Usage logging is configurable through `USAGE_LOG_*` settings.

### Request accounting

- Successful authenticated chat requests record settled usage.
- Normalized provider and model-routing errors are recorded
  through the existing ProviderError handler.
- Authentication and request-validation failures occurring
  before the chat handler are outside usage logging scope.
- Budget pre-check rejections (`budget_exceeded` and
  `budget_unavailable`) are returned before any provider call.
  These GatewayError responses are outside the current usage-record path.
- Successful fallback requests are attributed to the actual
  serving provider and model.
- Unknown costs remain NULL rather than zero.
- Request IDs support correlation between HTTP responses,
  application logs and database records.

### Streaming usage

- Provider-reported streaming usage takes priority when
  available.
- Gemini usage metadata can be received with the finish
  event or in a separate metadata-only event.
- Missing provider usage is estimated from streamed text.
- Cached-token usage is preserved for cost calculation when
  reported by the provider.
- Internal usage metadata is excluded from client-facing
  SSE chunks.
- Completed, failed and disconnected streams are classified
  separately.
- Partial-stream usage and calculated costs are estimates
  rather than authoritative provider charges.
- Final streaming costs are queued for best-effort PostgreSQL
  persistence because response headers have already been
  transmitted. Unknown costs remain NULL.
- Streaming budget checks occur before the upstream stream is opened.
  The gateway attempts to settle known completed or partial costs in Redis.

### Delivery guarantees and limitations

Usage logging provides best-effort delivery.

Records may be lost during process crashes, queue saturation,
prolonged database failures or shutdown timeouts.

Asynchronous usage records must not be treated as the sole
source of truth for strict real-time budget enforcement.

Redis settlement and asynchronous usage persistence are
independent, best-effort accounting paths. There is no durable cross-store
reconciliation. Soft-limit overshoot, ambiguous or missed settlements and upstream
charges not reflected in settled usage remain possible.

Streaming estimates may exclude unreported thinking tokens
and cache discounts.

The current table does not persist cached-token counts as
a separate column.

Upstream charges incurred during unsuccessful retry or
fallback attempts may not be recoverable from settled usage.

No retention policy or table partitioning is implemented yet.

## Admin API — Week 3 Day 4

The admin API supports creating, listing, inspecting and
revoking gateway API keys.

Authentication uses a separate ADMIN_TOKEN supplied through
the Authorization: Bearer header.

Ordinary gateway API keys cannot authorize administrative
operations.

When ADMIN_TOKEN is unset or shorter than 32 characters,
the admin API is disabled and returns HTTP 404 admin_disabled.

### Endpoints

| Method | Endpoint | Success status |
|---|---|---|
| POST | /admin/keys | 201 |
| GET | /admin/keys | 200 |
| GET | /admin/keys/{id} | 200 |
| POST | /admin/keys/{id}/revoke | 200 |
| POST | /admin/cache/purge

### Key management

- Raw gateway keys are returned only during creation.
- Key hashes are never included in API responses.
- Creation responses use Cache-Control: no-store.
- Key revocation is idempotent.
- Revocation preserves historical usage records.
- Daily and monthly budgets are validated against the
  existing PostgreSQL numeric column definitions.
- Budget values support up to four decimal places.
- Monetary values are returned as decimal strings.

### Listing and inspection

Key listing supports include_revoked, limit and offset.
The default limit is 50 and the maximum is 200.

Inspection returns key metadata and PostgreSQL usage
aggregates for the UTC day, UTC month and all time.

Usage includes request counts, token counts, known cost,
unpriced request counts and last-used timestamps.

Usage analytics are eventually consistent because the
usage logger writes asynchronously.

PostgreSQL usage summaries are analytics, not the
authoritative Redis budget-enforcement counters.

### Error responses

- 401 invalid_admin_token
- 404 admin_disabled
- 404 key_not_found
- 400/422 invalid input
- 503 admin_unavailable

### Database compatibility

The admin API uses the existing api_keys table:

- rate_limit_per_min
- daily_budget_usd
- monthly_budget_usd
- revoked_at

No new database migration is required.

## Response cache (exact match)

Eligible non-streaming requests may reuse previously stored
responses from Redis.

Eligibility requires an explicit temperature at or below
CACHE_MAX_TEMPERATURE, or an allowed per-request opt-in.

Streaming requests, requests with n > 1, incomplete responses,
errors, oversized entries and fallback-provider responses
are not stored.

### Cache identity and isolation

- Cache keys use SHA-256 over canonical request parameters,
  cache key version and configured scope.
- Matching is exact, without whitespace or case normalization.
- CACHE_SCOPE=key isolates entries by API key.
- CACHE_SCOPE=global explicitly permits cross-key sharing.
- Entries contain the response, serving provider, model,
  usage source and storage metadata.
- The original request prompt is not stored as a separate field.
  Generated responses may themselves contain prompt content.

### Per-request cache controls

Requests may include the X-Gateway-Cache-Control header.

| Directive | Behaviour |
|---|---|
| `no-store` | Bypass cache lookup and storage |
| `no-cache` | Skip lookup and attempt to store a fresh eligible response |
| `max-age=N` | Accept an entry only when its age is strictly less than N |
| `ttl=N` | Override the storage lifetime of a new response |
| `opt-in` | Permit temperature-ineligible requests when opt-in is enabled |

Directive names are case-insensitive and comma-separated.

Precedence is no-store, then no-cache, then max-age.

TTL must be a positive integer and is capped by
CACHE_MAX_TTL_SECONDS. max-age=0 never accepts a cached entry.

Unknown directives are ignored. Repeated numeric directives
use the last valid value.

Malformed known directives and headers longer than 256
characters return HTTP 400 with invalid_cache_control.

If CACHE_ALLOW_OPT_IN=false, opt-in cannot override the
normal temperature eligibility rules.

Cache directives are ignored when the response cache is disabled.

### Response headers

- X-Gateway-Cache: HIT, MISS, REFRESH or BYPASS.
- X-Gateway-Cache-Reason: no_temperature, temperature, n,
  no_store, unhashable, unavailable or opt_in_disabled.
- X-Gateway-Cache-TTL: remaining lifetime on a hit, or the
  selected TTL following successful storage.
- Age: elapsed seconds since the cached response was stored.

REFRESH indicates that lookup was deliberately skipped.
It does not guarantee that the resulting answer was stored.

Streaming requests do not receive cache headers.

### Accounting and request ordering

Authentication, rate limiting and budget enforcement execute
before cache lookup.

A cache hit:

- Makes no upstream provider call.
- Incurs zero new calculated provider cost.
- Consumes request quota.
- Preserves the original token counts and provider attribution.
- Writes a usage record with cache_hit=true and zero cost.

MISS and REFRESH requests follow the normal provider and
accounting path.

Successful fallback-provider responses are not cached, allowing
later identical requests to retry the primary provider.

### Administration and failure handling

POST /admin/cache/purge requires valid admin authentication.

The endpoint removes only cache:exact:* entries using SCAN
and batched UNLINK.

Responses:

- HTTP 200: {"deleted": N}
- HTTP 401: invalid_admin_token
- HTTP 409: cache_disabled
- HTTP 503: cache_unavailable

Rate-limiter and circuit-breaker state must remain unaffected.

Cache operations use CACHE_TIMEOUT_SECONDS and a 10-second
cooldown after Redis failures.

Cache failures bypass the response cache but do not guarantee
that independently dependent gateway components remain available.

Unreadable cache entries are treated as misses.

Cache purge is a best-effort operation when concurrent cache
writes occur. Redis SCAN does not provide a consistent snapshot
of the keyspace. Entries created or recreated during the purge
may remain after it completes.

The returned deleted count represents entries successfully
removed, not a guarantee that the cache is empty. Quiesce
cache writes before purging when complete invalidation is required.
### Limitations

- No single-flight protection for concurrent identical misses.
- No per-key purge endpoint.
- Cached responses may remain stale until their TTL expires.
- Streaming responses are not cached.
- These rules apply only to exact-match caching.

### Redis outage limitation

Live isolated testing confirmed that a failed cache lookup
returned BYPASS in 0.2527 seconds and the following lookup
returned BYPASS in 0.0002 seconds, recording only one Redis error.

During a complete Redis service outage, gateway chat requests
returned HTTP 504 (provider_timeout) for both cache-eligible
and cache-ineligible requests. Cache lookup itself failed open
as designed. The broader provider connectivity and retry
behavior remains a follow-up.

Cache operation recovered after Redis restarted.

## Experimental semantic cache hook (Week 4 Day 3)

Exact matching remains first. Only an eligible exact MISS may search the semantic
backend; REFRESH may index a fresh answer without searching. no-store, no-semantic,
streaming, global scope and ineligible requests cannot use semantic matching.
Only a plain string final user message (nonblank, at most 2000 characters by default)
may vary. Earlier messages, final role/name, API-key UUID, model, and normalized
sampling settings are part of the context. Original UTF-8 text is passed to the
Day 2 storage layer; its embedding revision, dimension checks, exact identity,
threshold and ambiguity rejection remain in force.

The index holds a versioned pointer to a Redis exact entry, not the answer or
prompt text. Its namespace and context must agree with the request, and the Redis
entry must contain the same context marker. Missing, stale, malformed or unbound
pointers are misses, never alternate-context responses. max-age and Redis TTL
still apply. Only successfully stored, complete, zero-fallback responses are
indexed, with the same requested (capped) TTL.

A semantic hit sets X-Gateway-Cache: HIT, X-Gateway-Cache-Match: semantic and
X-Gateway-Cache-Similarity; exact hits identify themselves as exact. If the
experimental hook is present, X-Gateway-Cache-Semantic reports HIT, MISS or SKIP
and an optional reason; a miss can report a valid best score. Usage accounting
uses the existing hit path: original token counts, zero new cost, cache_hit=true.
Rate limit and budget checks stay ahead of both caches.

Lookup and writes have cooperative timeouts with a ten-second cooldown after
failure; cancellation propagates. The default runtime has no semantic backend;
even SEMANTIC_CACHE_ENABLED=true does not select an unapproved model. The explicit
test factory borrows a dedicated migrated pgvector pool supplied by the tests.
No production migration, model download or vector dependency is performed at
startup.

If the hook is active, authenticated purge first removes exact Redis entries,
then deletes gateway pointer records identified by their versioned type (not
unrelated offline rows). The optional semantic_deleted count is returned; a
second-stage failure returns 503 after exact deletion. Neither stage provides
atomic invalidation during concurrent writes. Old pointers cannot serve a
missing or unbound exact answer. The prototype has no background pointer cleanup
scheduler; storage expiry and per-namespace capacity still apply.

## Routing rules (Week 4 Day 5)

Send `"model": "auto"` to choose a tier using deterministic request heuristics.
`app/routing_rules.yaml` (override with `ROUTING_RULES_PATH`) defines
named routes, their tiers, ordered rules, and their default tier. Tier targets
are existing models or groups in `app/model_routes.yaml`. The shipped
`auto` route defaults to `strong` (the existing `default` group).
`cheap` uses `cheap-first`: Groq `openai/gpt-oss-20b`, then Gemini
`gemini-3.6-flash`. A tier preserves its group's retry/fallback chain.
Tier names describe the policy decision, not a guarantee of the actual
serving provider, price, or answer quality.

The first rule whose conditions all hold wins. Conditions are inclusive
`min_chars`/`max_chars` (all message text),
`min_messages`/`max_messages`, `contains_any`/`contains_none`
(lowercase substring matching on only the last user message), `code_block`
(triple-backtick fence anywhere), `non_text` (non-text content parts),
and `has_system`. Every rule requires at least one condition. Keyword
lists are English only. Unknown conditions, invalid bounds or targets,
duplicate YAML keys, reserved rule names and cache identity collisions
are configuration errors at startup. To use custom model routes, supply
compatible routing rules (an empty `routes: {}` is allowed).

### Request header and settings

- `X-Gateway-Route: cheap|strong` overrides a routed alias's decision;
  surrounding whitespace and case are normalized, and a blank value is ignored.
  An unknown tier returns HTTP 400 `invalid_route_override` listing valid tiers.
- `ROUTING_ALLOW_OVERRIDE=false` ignores the header; it is not validated.
- `ROUTING_ENABLED=false` uses the route's default tier and ignores overrides.
- A direct model or model group is never routed; the header is ignored.

### Response headers and usage

Successful routed replies include `X-Gateway-Route-Tier` and
`X-Gateway-Route-Rule` (rule name, `default`, `override`, or `disabled`),
including streaming and cache hits. The actual serving provider and model
continue to appear in `X-Gateway-Provider` and `X-Gateway-Model`.
The usage writer adds nullable `route_tier` and `route_rule` columns at startup
under the existing schema advisory lock. `requested_model` stays `auto`;
direct requests leave the new fields NULL. Errors after a decision can record
that decision in usage, but do not carry route response headers. Routing logs
include the route name, tier, rule and counts, never prompt text.

### Cache isolation and offline check

Both exact and experimental semantic cache identity use `auto#cheap` or
`auto#strong`, not bare `auto`; the provider request and original usage
identity are unchanged. Same-tier hits reuse entries even if an override
selected the tier; the headers/log always describe the current decision.
Authentication, rate limits, budgets, fallback-only cache exclusion and
zero-cost hit accounting remain unchanged. Production semantic reuse
remains disabled. Purge existing response cache entries before changing a
tier's target mapping if old answers would be incompatible.

Run from the repository root:
`python -m scripts.route_check --explain "Write a function that parses CSV"`
or `python -m scripts.route_check --file data/routing_examples.txt`.
No provider calls are made. Use only non-private prompts in committed examples.
The fake-only admin preflight still accepts direct model/group names; verify
both `cheap-first` and `default` before marked fake-only `auto` calls.
