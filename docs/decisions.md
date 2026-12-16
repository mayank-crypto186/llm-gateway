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

- Provider-reported usage is the source of truth because it reflects the provider's accounting.
- Estimates are used only when provider usage is missing.
- Usage source is exposed through the `X-Gateway-Usage-Source` header and structured logs to preserve OpenAI response compatibility.
- The tiktoken encoder loads in a background thread to avoid blocking requests.
- A UTF-8 character heuristic is used when the encoder is unavailable or still loading.
- Gemini completion usage includes reported thinking tokens.
- Streaming usage counting is deferred to Week 3 Day 3.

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

- Mean absolute error: 16.8 tokens.
- Mean absolute percentage error: 77.17%.
- All five measured prompts were overestimated.
- Hindi demonstrated the largest estimation difference.

### Observations and Limitations

The results demonstrate that OpenAI's tokenizer and chat-format overhead are not reliable substitutes for Gemini's native token accounting. Estimates must remain explicitly labelled and must not override provider-reported usage.

The sample size is limited to five prompts and does not establish general tokenizer accuracy.

Temporary Gemini high-demand errors, circuit-open responses and timeouts were encountered during manual testing. All five comparisons were subsequently completed successfully.

An initial Hindi request experienced character-encoding corruption in the terminal. Retesting with Python Unicode escapes and HTTPX produced a valid Hindi response.

Non-text content is not included in estimates. Streaming usage is outside the current implementation scope.