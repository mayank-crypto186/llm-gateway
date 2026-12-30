## Model routing and fallback
- Config: `app/model_routes.yaml` (override the path with MODEL_ROUTES_PATH).
  `models` maps a model name to its provider; `groups` maps a group name to an
  ordered list of {provider, model} targets. Names must be unique.
- The requested `model` is resolved by `Router.resolve`. Unknown names return
  404 `model_not_found` before any provider is called.
- Each target gets its own retries (see "Retry policy"). When a target fails with a
  fallback-eligible error, the next target is tried:
  - eligible: retryable errors after retries, bad or missing provider key
    (`provider_auth_error`, `missing_api_key`), and an upstream 404 (model gone)
  - not eligible: client errors (unsupported input, blocked prompts, other 4xx)
- If every target fails, the last target's error is returned.
- Streaming: fallback happens only before the first chunk is sent.
- Response headers on success: `X-Gateway-Provider`, `X-Gateway-Model` (the model
  that answered) and `X-Gateway-Fallbacks` (targets skipped).
- Logs: `provider_fallback from=... to=... code=...` and `fallback_exhausted`.
- Worst-case latency is about targets x (retries + 1) x read timeout, plus waits.


## Week 2 Day 4 — Per-Provider Circuit Breaker

### Design Decisions

| Decision | Rationale |
|---|---|
| Per-provider circuit breaker | Protects all models belonging to an unavailable provider. |
| Consecutive failure threshold | Simple, predictable and easy to test. |
| Breaker inside retry loop | Prevents additional provider calls once the circuit opens. |
| Breaker outside health tracker | Prevents rejected requests from affecting provider-call metrics. |
| Single half-open probe | Limits requests to a recovering provider. |
| Probe lease and unique probe ID | Allows abandoned probes to be replaced and prevents stale mutations. |
| Fail-open policy | Prevents breaker storage failures from causing a gateway outage. |
| In-memory store | Supports local development and isolated testing. |
| Redis-backed store | Shares circuit breaker state across gateway instances. |
| Atomic Lua scripts | Prevent race conditions during distributed state transitions. |
| BreakerStore protocol | Supports interchangeable storage implementations. |
| Full-stream lifecycle tracking | Records failures occurring after streaming begins. |
| Provider status integration | Exposes breaker state alongside provider health metrics. |
| Isolated test fixtures | Prevents breaker state from leaking between tests. |

### Known Limitations

- In-memory breaker state remains process-local when Redis is not configured.
- Redis-backed transitions depend on caller-provided timestamps.
- Redis outages temporarily bypass circuit breaker protection under the fail-open policy.
- An expired probe lease does not cancel the original upstream request.
- Retry and fallback cannot occur after the first streamed chunk is sent.
- Successful live provider recovery and live Groq fallback remain to be demonstrated.

### Validation Results

- Full regression suite: 327 passed, 0 failed, 3 dependency deprecation warnings.
- Retry and end-to-end suite: 64 passed.
- Shared contract tests cover in-memory and Redis breaker stores.
- Automated tests verify probe concurrency, lease expiry, stale probe fencing and provider isolation.
- Automated tests verify circuit opening, fail-fast rejection, fallback and successful recovery.
- Streaming tests verify full-stream lifecycle handling and cancellation.
- Circuit opening, fail-fast rejection, provider-level blocking, half-open probing and reopening were verified manually.
- Cross-provider fallback routing was verified manually.
- Server-side request latency decreased from 1473.49 ms to 9.06 ms during the original forced-timeout experiment, approximately 99.39%.
- Successful live Groq fallback was blocked by a missing API key.
- Production code matches the fetched main branch.
- Git diff checks passed.

## Week 2 — Day 5: Mid-stream Failure Handling

### Architecture Decisions

| Decision | Rationale |
|---|---|
| Structured SSE errors | Report provider failures after streaming has started. |
| No retry or fallback after first chunk | Prevent duplicate or inconsistent responses. |
| Generic internal error event | Avoid exposing unexpected internal exception details. |
| Explicit stream outcomes | Distinguish completed, failed and disconnected streams. |
| Full-stream accounting | Preserve provider health and circuit-breaker tracking throughout streaming. |
| Neutral client disconnections | Release upstream resources without penalizing provider health. |

### Validation Results

- 38 streaming-specific tests passed.
- Full regression suite: 344 passed, 3 dependency deprecation warnings.
- Healthy streaming verified with 7 chunks and `[DONE]`.
- Mid-stream connection failure verified with a structured `provider_unreachable` error and no `[DONE]`.
- Client disconnections verified after 1 and 5 chunks.

### Known Limitations

- Retry and fallback are unavailable after the first streamed chunk.
- Manual failure injection was performed using the fake provider rather than live providers.

- Verified repeated mid-stream provider failures increment the
  circuit-breaker failure count and open the circuit.
- Verified client disconnection preserves the failure count,
  releases the half-open probe and permits a replacement probe.

  - Added explicit ASGI response-level streaming cleanup.
- Verified header and mid-stream OSError disconnects.
- Verified cancellation-safe cleanup and repeated closure.
- Confirmed unchanged breaker failure counts.
- Verified half-open probe release and replacement probe acquisition.
- Full regression suite: 344 tests passed.

## Week 3 Day 1 — Token Counting Decisions

### Design Decisions

| Decision | Rationale |
|---|---|
| Provider-reported usage priority | Reflects the provider's native token accounting. |
| tiktoken estimation fallback | Provides approximate token counts when provider usage is missing. |
| UTF-8 byte-based heuristic | Ensures estimation remains available when tiktoken is unavailable or still loading. |
| Background encoder initialization | Prevents tokenizer initialization from blocking requests. |
| Usage source response header | Preserves OpenAI response compatibility while distinguishing provider-reported and estimated usage. |
| Structured usage logging through `extra` | Enables easier querying, filtering, aggregation and observability. |
| Numerical token-count fields | Supports direct aggregation without parsing formatted log messages. |
| Logging privacy | Prevents prompt and completion content from appearing in usage logs. |
| Gemini thinking token inclusion | Preserves provider-reported output token accounting. |
| Deferred streaming usage | Streaming token accounting is scheduled for Week 3 Day 3. |

### Structured Usage Logging

Following peer review, usage logging was changed from formatted strings to structured fields using Python logging's `extra` parameter.

The `gateway.usage` logger emits an event with the message `usage` and the following fields:

| Field | Type | Description |
|---|---|---|
| `provider` | String | Provider that served the request. |
| `model` | String | Model that generated the response. |
| `prompt_tokens` | Integer | Input token count. |
| `completion_tokens` | Integer | Output token count. |
| `total_tokens` | Integer | Total token usage. |
| `source` | String | Either `provider` or `estimated`. |

Expected structured JSON output:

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

This improvement supports future usage analytics, cost monitoring and observability without changing token-counting logic or API response compatibility.

Prompt and completion content must never appear in usage logs.

### Measured Token Estimation Comparison

Model: `gemini-3.6-flash`

Tokenizer: `cl100k_base`

| Prompt type | Provider tokens | Estimated tokens | Error |
|---|---:|---:|---:|
| Short English | 14 | 24 | +71.43% |
| Long English | 40 | 54 | +35.00% |
| Programming code | 17 | 26 | +52.94% |
| Hindi | 21 | 62 | +195.24% |
| Paragraph | 32 | 42 | +31.25% |
| **Total** | **124** | **208** | **+67.74%** |

- Mean absolute error: 16.8 tokens.
- Mean absolute percentage error: 77.17%.
- All five measured prompts were overestimated.
- Hindi demonstrated the largest estimation difference.

### Post-Review Validation

- Full regression suite: 384 passed, 0 failed.
- Execution time: 179.58 seconds.
- 3 existing dependency deprecation warnings.
- Docker build and application startup verified.
- Structured JSON usage logging verified using the fake Groq provider.
- All six structured usage fields were present.
- API response and logged token counts matched exactly:
  prompt=5, completion=5, total=10.
- Request ID correlation verified.
- Existing JSON formatter required no modifications.
- Live Gemini verification was blocked by upstream timeouts,
  HTTP 503 and HTTP 429 responses.
- Circuit breaker opening, half-open probing and reopening
  behaved as expected.

Post-review regression testing and Docker JSON log verification were completed successfully.

### Peer Review Improvements

- Replaced formatted usage log messages with structured logging fields.
- Preserved numerical token counts for direct querying and aggregation.
- Updated the logging contract to document the structured fields.
- Updated logging assertions and privacy tests to validate structured log attributes.
- No changes to token estimation, provider usage priority or API response schemas.

### Observations and Limitations

The results demonstrate that OpenAI's tokenizer and chat-format overhead are not reliable substitutes for Gemini's native token accounting. Estimates must remain explicitly labelled and must not override provider-reported usage.

The sample size is limited to five prompts and does not establish general tokenizer accuracy.

Temporary Gemini high-demand errors (502), circuit-open responses (503) and provider timeouts (504) were encountered during manual testing. All five comparisons were subsequently completed successfully.

An initial Hindi request experienced character-encoding corruption in the terminal. Retesting with Python Unicode escapes and HTTPX produced a valid Hindi response.

Non-text content is not included in estimates. Streaming usage is outside the current implementation scope.

Structured JSON output depends on the logging formatter correctly serializing the extra fields.

### Next Steps

- Week 3 Day 2: Model pricing table and per-request cost calculation.
- Week 3 Day 3: Streaming token accounting and usage logging integration.

## Week 3 Day 2 — Model Pricing and Cost Calculation

### Implementation decisions

- Maintain model prices in a separate YAML configuration.
- Use settled token usage for cost calculation.
- Calculate cost using the actual serving model after fallback.
- Return calculated cost through the X-Gateway-Cost-USD header.
- Log input, output and total costs with request ID correlation.
- Validate pricing configuration during application startup.

### Pricing configuration

Prices configured as of 2026-12-17, in USD per million tokens:

| Model | Provider | Input | Output |
|---|---|---:|---:|
| gemini-3.6-flash | Gemini | 0.75 | 3.75 |
| gemini-3.8-flash | Gemini | 0.75 | 3.75 |
| openai/gpt-oss-20b | Groq | 0.17 | 0.36 |

Pricing references:

- https://aistudio.google.com/docs/pricing
- https://console.groq.com/docs/model/openai/gpt-oss-20b

### Pricing assumptions

- Standard paid-tier text pricing is used.
- Gemini output pricing includes thinking tokens.
- Free-tier, batch, flex, priority, caching, storage and grounding
  charges are excluded.
- Gemini prices are scheduled to increase on 2027-01-01
  to $1.50 input and $7.50 output per million tokens.
- Update the pricing configuration when the new rates take effect.

### Model routing changes

- Replaced gemini-3.7-flash with gemini-3.8-flash.
- Replaced llama-3.1-8b-instant with openai/gpt-oss-20b.
- Updated README model examples.
- Ensured every routed model has a complete pricing entry.

Updated default routing chain:

gemini-3.6-flash -> gemini-3.8-flash -> openai/gpt-oss-20b

These changes affect the publicly exposed model IDs.

### Validation results

- Full regression suite: 513 passed, 0 failures,
  3 existing deprecation warnings in 98.83 seconds.
- Python compilation and Pyflakes checks passed.
- Git whitespace validation passed.
- Docker build, startup, health and readiness checks passed.
- Model listing verified.
- Updated Redis lifespan test mocks for pricing integration.

### Manual cost verification

Docker fake-provider testing used 5 prompt tokens and
5 completion tokens for each successful response.

| Scenario | Expected cost | Reported cost |
|---|---:|---:|
| Direct Gemini | 0.0000225000 | 0.0000225000 |
| Direct Groq | 0.0000026500 | 0.0000026500 |
| Healthy default route | 0.0000225000 | 0.0000225000 |
| Default fallback to Groq | 0.0000026500 | 0.0000026500 |

All four scenarios matched the expected cost exactly.

### Fallback verification

- Simulated five consecutive upstream HTTP 500 failures.
- Gemini 3.6 Flash failed three attempts.
- Gemini 3.8 Flash failed two attempts.
- Gemini circuit breaker opened at the configured threshold.
- Further Gemini attempts were rejected by the breaker.
- Groq returned HTTP 200 with two recorded fallbacks.
- Six actual upstream calls were recorded:
  five failures and one success.
- Cost was calculated using the successful Groq model.
- Response headers, usage logs and cost logs shared
  the same request ID.

### Limitations

- Live Gemini verification was blocked by provider timeouts.
- Live Groq verification was blocked by a missing API key.
- Manual cost verification was completed using fake providers.
- Live compatibility of the updated model IDs remains unverified.
- Calculated costs represent configured token-based estimates,
  not independently verified provider invoices.
- Streaming cost accounting is deferred to Day 3.

### Environment restoration

- Fake-provider controls were reset.
- Fake-provider container was stopped.
- Normal gateway configuration was restored.
- Health and readiness checks passed after restoration.

### Peer Review Improvements

| Decision | Rationale |
|---|---|
| Preserve cached-token metadata | Prevent loss of provider-reported cache usage. |
| Separate cached and uncached input pricing | Apply the appropriate input rate to each token category. |
| Round total cost after addition | Avoid intermediate rounding errors. |
| AsyncExitStack startup cleanup | Close initialized resources when startup fails. |
| Effective-date pricing | Apply scheduled price changes without restarting the gateway. |
| Explicit model migration | Avoid silently redirecting unavailable model IDs. |

### Updated Pricing Configuration

Verified as of 2026-12-18.

All prices are in USD per million tokens.

| Model | Input | Cached input | Output |
|---|---:|---:|---:|
| gemini-3.6-flash | 0.75 | 0.075 | 3.75 |
| gemini-3.8-flash | 0.75 | 0.075 | 3.75 |
| openai/gpt-oss-20b | 0.17 | 0.09 | 0.36 |

Both Gemini models are scheduled to change on 2027-01-01:

- Input: 1.50 USD per million tokens.
- Cached input: 0.15 USD per million tokens.
- Output: 7.50 USD per million tokens.

The Groq cached-input rate uses the published model-specific
list price, rather than deriving a rate from a general
percentage discount.

Pricing references:

- https://aistudio.google.com/docs/pricing
- https://console.groq.com/docs/model/openai/gpt-oss-20b
- https://console.groq.com/docs/prompt-caching

### Model Availability and Backward Compatibility

Gemini 3.7 Flash and Llama 3.1 8B Instant are unavailable
through our current provider setup.

Their removal is intentional rather than an accidental
routing regression.

| Previous model | Replacement |
|---|---|
| gemini-3.7-flash | gemini-3.8-flash |
| llama-3.1-8b-instant | openai/gpt-oss-20b |

This introduces a breaking change for clients requesting
the removed model IDs.

Silent aliases were deliberately avoided because replacement
models may have different capabilities and costs.

Migration guidance is documented in the README and API
contract.

### Startup Resource Management

Redis and provider clients are registered with AsyncExitStack
immediately after initialization.

If routing or pricing configuration loading fails, previously
initialized resources and the database lifespan are cleaned up.

### Cost Accounting Limitations

- Cache discounts require provider-reported cached-token counts.
- Estimated usage cannot reliably identify cache hits.
- Scheduled prices use UTC date boundaries.
- Provider invoices may include additional charges.
- Cache storage and other non-token charges are excluded.
- Future provider pricing changes still require configuration
  maintenance.
- Streaming cost accounting remains scheduled for Day 3.

### Post-Review Verification

- Previous regression baseline: 513 passed.
- Additional regression cases: 46 passed.
- Focused regression coverage: 149 passed.
- Full regression suite: 559 passed, 0 failures.
- Execution time: 148.02 seconds.
- Three existing dependency deprecation warnings.
- Python compilation, Pyflakes and Git whitespace checks passed.
- Pyflakes reported zero findings.
- Cached-token preservation and discounted pricing verified.
- Correct Decimal rounding verified.
- Scheduled Gemini pricing verified across the effective date.
- Startup resource cleanup verified for missing and malformed pricing files.
- Removed model rejection and model listing verified.
- Cost calculation following provider fallback verified.
- Existing retry, circuit-breaker and streaming tests passed.

### Post-Merge Integration Verification

- Integrated PR #32 (HTTP rate limiting) into the pricing branch.
- Synchronized with main commit `1912484`.
- Resolved the application lifecycle conflict in `app/main.py`.
- Preserved a shared AsyncExitStack for exception-safe resource cleanup.
- Preserved Redis-backed rate limiting and circuit-breaker integration.
- Preserved pricing initialization, cached-token accounting,
  scheduled pricing and cost response headers.
- HTTP rate-limiting and pricing contracts were merged successfully.

#### Combined Regression Results

| Test group | Result |
|---|---:|
| Health integration and HTTP rate limiting | 35 passed |
| Token counting and pricing | 84 passed |
| Provider adapters and end-to-end tests | 74 passed |
| Streaming and mid-stream failures | 38 passed |
| Full regression suite | 585 passed |

- Zero test failures.
- Three existing dependency deprecation warnings.
- Full regression execution time: 204.73 seconds.
- Git staged whitespace checks passed.
- No unresolved merge conflicts.

HTTP rate limiting for chat completions remains outside
the scope of this integration.

### Additional Peer Review Correction — Gemini Response Validation

- Added explicit structural validation for Gemini completion responses.
- Validated candidates, content, parts, finish reasons, prompt feedback
  and token usage metadata.
- Malformed completion responses are normalized into HTTP 502
  with the `provider_error` code.
- Preserved blocked-prompt and empty-response error handling.
- Preserved cached-token metadata and thinking-token accounting.
- Added 28 regression cases without removing existing tests.
- Existing streaming implementation remains unchanged.

#### Validation Results

- Gemini adapter tests: 40 passed.
- Malformed response regression cases: 24 passed.
- Response compatibility regression cases: 4 passed.
- Full regression suite: 613 passed, 0 failures.
- Execution time: 179.12 seconds.
- Three existing dependency deprecation warnings.
- Python compilation, Pyflakes and Git whitespace checks passed.

### Token Usage Consistency Validation

- Reject inconsistent Gemini usage where totalTokenCount
  is less than promptTokenCount.
- Normalize invalid token counts into HTTP 502 provider_error.
- Preserve valid zero-completion-token responses.
- Added two regression tests.
- Gemini adapter suite: 42 passed, 0 failures.


## Week 3 Day 3 — Asynchronous Usage Logging

### Design Decisions

| Decision | Rationale |
|---|---|
| PostgreSQL usage records | Persistent per-key accounting and historical cost analysis. |
| Bounded asynchronous queue | Decouples database writes from the HTTP response path. |
| Batched background writes | Reduces database round trips. |
| Configurable queue and batch sizes | Supports future performance tuning. |
| UUID-based idempotent insertion | Prevents duplicate records during write retries. |
| Best-effort persistence | Prevents accounting failures from breaking gateway requests. |
| Nullable costs | Prevents unknown spend from being represented as zero. |
| Actual serving provider and model | Preserves correct fallback cost attribution. |
| Request ID correlation | Connects HTTP responses, logs and database records. |
| Streaming usage settlement | Records usage and stream outcomes after termination. |
| Provider-reported streaming metadata | Preserves authoritative token counts when available. |
| Estimated usage fallback | Supports providers that omit streaming usage metadata. |
| AsyncExitStack lifecycle integration | Flushes pending usage records before database shutdown. |
| Explicit limitations | Prevents asynchronous logging from being mistaken for strict budget enforcement. |

### Regression Verification

- Full regression suite: 664 passed, 0 failed.
- Execution time: 187.26 seconds.
- Three existing dependency deprecation warnings.
- Day 3 focused suites: 105 tests collected.
- Python compilation passed.
- Pyflakes checks passed.
- No nested test definitions detected.

### Real PostgreSQL Verification

Docker-based verification was completed on 2026-12-19.

| Scenario | Result |
|---|---|
| PostgreSQL usage table initialization | Passed |
| Per-key usage attribution | Passed |
| Request ID correlation | Passed |
| Successful non-streaming usage | Passed |
| Successful streaming usage | Passed |
| Unknown model error persistence | Passed |
| Provider timeout error persistence | Passed |
| Unknown cost stored as NULL | Passed |
| Concurrent request persistence | Passed |
| Graceful shutdown | Passed |
| Controlled database write failure | Passed |
| Writer recovery after database failure | Passed |

### Manual Usage and Cost Measurements

Successful requests were exercised through the Docker-based
fake Gemini provider.

Model: `gemini-3.6-flash`

Configured input price: 0.75 USD per million tokens.

Configured output price: 3.75 USD per million tokens.

| Metric | Non-streaming | Streaming |
|---|---:|---:|
| Prompt tokens | 4 | 12 |
| Completion tokens | 5 | 6 |
| Total tokens | 9 | 18 |
| Usage source | provider | estimated |
| Cost USD | 0.0000217500 | 0.0000315000 |
| Latency ms | 34 | 44 |

Both calculated costs matched the configured pricing formula.

The streaming response completed with [DONE], without
exposing internal usage metadata in SSE chunks.

The estimated streaming usage was expected because the fake
provider did not supply authoritative streaming usage counts.

### Concurrent Batch-Write Verification

- Total requests: 100.
- Parallel clients: 10.
- Expected HTTP 404 responses: 100.
- PostgreSQL usage records: 100.
- Unique usage record IDs: 100.
- Unique request IDs: 100.
- Expected model_not_found errors: 100.
- Records with NULL cost: 100.
- Duplicate records observed: 0.
- Persistence rate in this experiment: 100%.

Unknown-model requests were used to isolate usage logging
from external provider latency and charges.

### Graceful Shutdown Verification

A request was submitted immediately before stopping the
application container.

The request's usage record remained available after
application shutdown.

Worker shutdown statistics:

- Written records: 103.
- Dropped records: 0.
- Lost records: 0.

The application subsequently restarted successfully,
and PostgreSQL and Redis readiness checks passed.

### Controlled Database Write Failure

A temporary PostgreSQL check constraint was introduced
to reject one uniquely identified test usage record.

- The HTTP response remained 404 model_not_found.
- The background writer logged a CheckViolationError.
- The rejected record was not persisted.
- The temporary test constraint was removed.
- A subsequent recovery record was persisted successfully.

This verifies real PostgreSQL record-write failure handling
and recovery without renaming or deleting the usage table.

Database connectivity failure handling is covered by
automated tests; the manual experiment specifically tested
record rejection.

### Known Limitations

- Usage persistence is asynchronous and best-effort.
- Process crashes and queue saturation may lose records.
- The observed 100% persistence rate applies only to the
  controlled concurrency experiment.
- Live Gemini requests encountered provider timeouts.
- Successful manual accounting tests used the fake provider.
- Authoritative live streaming usage remains unverified.
- Historical usage records alone cannot guarantee strict
  real-time budget enforcement.
- Cached-token counts are not separately persisted.
- Retention and partitioning remain future improvements.
### Post-Review Improvements

| Decision | Rationale |
|---|---|
| Bounded streaming text buffer | Prevent unbounded accounting memory growth. |
| Full-stream byte-count fallback | Continue estimating the entire response after buffer overflow. |
| Positive configuration validation | Prevent unbounded queues and invalid batch settings. |
| Strict token data validation | Reject invalid token counts before persistence. |
| Additive PostgreSQL constraint | Protect new records without rewriting historical data. |
| Combined accounting regression tests | Preserve independent Redis settlement and PostgreSQL usage logging. |
| Gemini stream validation | Normalize malformed events and preserve internal usage metadata. |

### Post-Review Verification

- New regression tests: 74 passed.
- Existing focused regression tests: 156 passed.
- Day 3 regression suites: 871 passed on the usage branch and 891 passed
  in later branch verification. Both runs reported 0 failures.
  Three existing dependency deprecation warnings were recorded.
- Docker startup and readiness verified.
- PostgreSQL token constraint installed successfully.
- Negative token insertion rejected.
- Zero invalid historical usage records.
- Successful streaming and non-streaming requests recorded in PostgreSQL.
- Non-streaming Redis spend settlement verified.
- Streaming Redis settlement was deferred in Day 3 verification. The
  integrated behavior is documented in the chat budget contract.

## Week 3 Day 4 — Admin API

### Architectural decisions

| Decision | Rationale |
|---|---|
| Separate admin credential | Prevent normal gateway keys from performing administrative operations. |
| Disabled by default | Administrative access must be explicitly configured. |
| Constant-time comparison | Avoid straightforward timing leakage during token comparison. |
| One-time key disclosure | The raw gateway key is returned only during creation. |
| Timestamp-based revocation | Preserve key metadata and historical usage records. |
| Parameterized queries | Keep request data separate from SQL statements. |
| Existing schema reuse | Avoid duplicate columns and unnecessary migrations. |
| Decimal budget validation | Prevent silent rounding and database overflow. |
| PostgreSQL usage aggregation | Provide historical analytics independently of Redis enforcement. |

### Limitations

- The admin API uses a shared administrative credential.
- There is no per-administrator role or permission system.
- Dedicated admin login rate limiting is not implemented.
- Production deployments should restrict admin endpoint
  access at the network or reverse-proxy layer.
- Admin token rotation requires configuration reload
  or application restart.
- Existing key limits cannot be edited through the admin API.
- Offset pagination may shift during concurrent key creation.
- Usage analytics may lag behind live request processing.
- Redis budget enforcement and PostgreSQL usage analytics
  remain separate systems.
- Admin usage analytics can lag live Redis spend because PostgreSQL usage
  persistence is asynchronous.

### Verification

- Full regression suite: record final verified result.
- Real PostgreSQL key lifecycle integration: passed.
- Docker application and database readiness: passed.
- Admin privilege separation: passed.
- Creation, listing, inspection and revocation: passed.
- Disabled-by-default behavior: passed.
- Raw key leakage check: zero matches.
- Usage inspection verified with a logged failed request.

### Week 3 Day 5 — Initial Live Concurrency Verification (Before Review Fixes)

Test environment: Locust 2.48.0, Python 3.12.5, fake-provider
stack, real Redis and PostgreSQL.

All five live concurrency scenarios passed.

| Scenario | Sent | Admitted | Rate-limited | Result |
|---|---:|---:|---:|---|
| Burst | 14,014 | 78 | 13,936 | PASS |
| Steady | 150 | 150 | 0 | PASS |
| Isolation | 22,666 | 269 | 22,397 | PASS |
| Two instances | 13,978 | 79 | 13,899 | PASS |
| Small rate limit | 13,850 | 13 | 13,837 | PASS |
| Total | 64,658 | 589 | 64,069 | PASS |

### Correctness findings

- No over-admission observed in the tested scenarios.
- No false rate-limit rejections observed for paced keys.
- Per-key isolation verified.
- Shared Redis enforcement verified across two gateway instances.
- PostgreSQL usage counts matched admitted requests.
- All 30 temporary test keys were revoked.
- No active load-test keys remained.
- Automated scenario runner exited with code 0.

### Limitations

Locust reported CPU utilization above 90% during two-instance
testing. These results establish observed correctness under the
tested workloads, rather than production performance benchmarks.

The tests do not prove the absence of every possible concurrency
race. Concurrent monetary budget enforcement remains outside
the current test scope.

### Week 3 Day 5 — Final Integration and Review Verification

#### Final integration and review verification

Integrated the Locust load-testing implementation with the
deterministic rate-limiter concurrency tests.

Review fixes include Docker test-stage integration, unified
load-test documentation, verified API-key revocation,
fake-provider preflight and fail-closed request guards,
quota-header validation, and completion-prefix and
short-window admission checks.

Validation:
- Full local regression: 1,210 passed, 0 failed, 0 skipped.
- Focused Day 5 tests: 202 passed locally and inside Docker.
- Real PostgreSQL integration passed.
- Docker test-stage build and test collection passed.
- No unwanted Python bytecode caches in /srv.
- Positive and negative fake-provider preflight tests passed.
- Single-instance load tests: 26,677 requests, 496 admitted,
  26,181 rate-limited.
- Multi-instance load tests: 32,940 requests, 497 admitted,
  32,443 rate-limited.
- All six Locust scenarios passed with exit code 0.
- All 36 temporary keys created during final integration
  testing were successfully revoked.
- All 66 cumulative load-test keys were revoked;
  zero remained active.

| Environment | Sent | Admitted | Rate-limited | Result |
|---|---:|---:|---:|---|
| Single-instance | 26,677 | 496 | 26,181 | PASS |
| Multi-instance | 32,940 | 497 | 32,443 | PASS |
| Total | 59,617 | 993 | 58,624 | PASS |

Limitations:
- One multi-instance scenario recorded 89 PostgreSQL usage
  rows against 88 client-observed admissions, within the
  diagnostic tolerance.
- Client-observed timings cannot establish exact server-side
  admission timestamps.
- Results demonstrate observed correctness rather than
  proof of race freedom or production performance.
- Concurrent budget accounting is covered by deterministic
  tests, but monetary budget enforcement remains soft under
  concurrency and does not guarantee a strict spending cap.
- Three existing dependency deprecation warnings remain.

## Week 4 Day 1 — Exact-match response cache

- **Low-temperature eligibility:** Require an explicitly supplied
  low temperature to avoid replacing intentionally random
  generation with a previously stored response.
- **Per-key scope by default:** Prevent one client's cache
  activity from revealing another client's matching requests.
- **Canonical request hashing:** Use SHA-256 so Redis keys do
  not contain raw prompts or API credentials.
- **Complete responses only:** Do not cache failed, truncated,
  filtered or empty completions.
- **Original usage, zero cost:** Preserve the token counts
  represented by the answer while recording zero new spend
  for cache hits.
- **Rate-limit integration:** Cached responses still consume
  request quota. Existing budget checks also remain active.
- **Redis failure handling:** Bound cache lookup and storage
  delays with a timeout and cooldown, rather than allowing
  the cache to block every request during an outage.
- **No single-flight:** Concurrent first requests can all miss.
  Distributed request coalescing is deferred.
- **Known outage limitation:** Cache-specific fail-open behavior
  passed. The full gateway nevertheless returned provider_timeout
  (HTTP 504) with Redis stopped for both eligible and ineligible
  requests. The precise underlying network/retry cause remains
  to be investigated.

  ### Fallback response caching

Decision: Do not cache successful fallback-provider responses.

Reason: Caching a fallback response under the originally requested
model could continue serving that response after the primary provider
recovers. Restricting storage to responses with zero fallbacks avoids
prolonging fallback routing through cached responses.

## Week 4 Day 2 — Per-request exact-cache rules

### Decisions

| Decision | Rationale |
|---|---|
| Custom X-Gateway-Cache-Control header | Avoid unintended directives introduced by HTTP clients and proxies |
| Strict validation of known directives | Prevent malformed freshness requirements from silently serving stale responses |
| Ignore unknown directives | Maintain forward compatibility |
| Strict max-age comparison | Ensure max-age=0 always rejects cached entries |
| Refresh through no-cache | Allow eligible fresh answers to replace stale entries |
| no-store precedence | Prevent both lookup and persistent storage |
| Configurable explicit opt-in | Support clients that cannot specify low temperatures |
| Maximum TTL cap | Prevent clients from retaining entries indefinitely |
| Store TTL metadata | Report remaining lifetime without an additional Redis lookup |
| Admin-only SCAN and UNLINK purge | Remove exact-cache entries without blocking Redis with KEYS or affecting other namespaces |
| Preserve fallback storage restriction | Allow the primary provider to recover without serving cached fallback responses |

### Verification

- All nine live cache-rule scenarios passed.
- Cache purge removed two exact-match entries while preserving
  the other 87 Redis entries.
- Two post-purge requests produced MISS and HIT with only one
  additional fake-provider call.
- Unauthorized purge returned HTTP 401.
- Disabled-cache purge returned HTTP 409 cache_disabled.
- Normal requests continued to work with caching disabled.
- Default cache configuration was restored successfully.

### Limitations

- No per-key purge.
- No single-flight protection.
- Streaming responses remain uncacheable.
- Explicit opt-in can reuse an answer from a non-deterministic
  request; identical parameters do not guarantee identical generation.
- Cache-specific failure handling does not guarantee full
  gateway availability during Redis outages.
- Semantic cache integration is outside this task.
- SCAN-based purge is not an atomic invalidation operation.
  Concurrent writes may create or recreate cache entries during
  the purge.


## Week 4 Day 3 — Experimental semantic cache integration

- Reuse the reviewed pgvector lookup, including ambiguity detection and numerical
  validation, rather than introducing a different nearest-neighbour policy.
- Keep only versioned pointers in pgvector, bind the referenced Redis entries
  to the same context, and restrict matching to per-key UUIDs and a plain-text
  final user message.
- Preserve exact cache precedence, freshness rules, usage accounting and the
  no-fallback storage restriction.
- Keep normal startup disabled until a model passes evaluation. Test adapters
  use explicit controlled embeddings and a disposable database. Model selection,
  production lifecycle, cleanup scheduling and operational validation remain
  follow-up work.

## Week 4 Day 5 — Deterministic tier routing

- Default-strong and explicit cheap eligibility favor answer quality when
  a heuristic is uncertain. Ordered rules provide a deterministic explanation
  without a learned classifier or extra model call.
- Count characters and messages across all context (not a warm-up-dependent
  token estimator). Match lowercase keywords only in the last user message.
  A false keyword match deliberately errs toward strong.
- The cheap tier uses the existing priced Groq `openai/gpt-oss-20b` model
  with a Gemini fallback, not the retired Llama model. Actual settled cost
  always depends on the provider/model that answered.
- Keep tier policy separate from the existing router and from provider-key
  balancing. The original requested alias remains available to usage logging.
- Include the tier in both exact and semantic cache identities, and reject
  names that collide with an internal cache alias. Different target
  mappings may require a cache purge.
- Only offline tuning and controlled test paths have semantic evaluation
  support; the gateway does not activate production semantic reuse.

### Offline rule tuning

The bundled `data/routing_examples.txt` contains 40 synthetic, non-private
prompts. Original short-and-simple policy: 28 cheap (70%), 12 strong (30%).
Manual heuristic inspection identified nine complex cheap assignments
covering distributed-cache design, integral evaluation, proof, schema migration,
troubleshooting, SQL optimization, contract review, security, and
fault-tolerant architecture.

Added conservative substring markers `design`, `integral`, `proof`,
`migration`, `troubleshoot`, `optimiz`, `optimis`, `contract`,
`security`, and `architecture`. Replaying the same examples yielded
19 cheap (47.5%) and 21 strong (52.5%). The CLI rounds the displayed
percentages. The benign "plural of analysis" remains strong by design.
This is a tuning sample, not independent evidence of routing accuracy.
Fake-provider cost-per-tier verification passed, demonstrating
an 87.54% simulated reduction for comparable cheap and strong
requests. Real provider charges and independent answer-quality
comparisons remain unverified.

### Limitations

English substring heuristics miss some complex requests and may over-route
benign ones. No per-key or budget-aware tier choice. Routed aliases are not
in `/v1/models` yet. Actual savings require uncached, comparable requests
and accounting for fallback; fake-provider responses alone cannot establish
quality or real billed savings.
