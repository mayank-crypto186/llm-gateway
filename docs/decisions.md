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
| Breaker outside health tracker | Prevents rejected requests from being counted as actual provider calls. |
| Single half-open probe | Prevents excessive requests to a recovering provider. |
| Probe lease | Allows recovery when a probe is abandoned. |
| Fail-open policy | Prevents breaker storage failures from causing a gateway outage. |
| In-memory store | Enables local development and testing before Redis integration. |
| BreakerStore protocol | Supports replacing the in-memory store with Redis without changing routing logic. |

### Known Limitations

- Circuit breaker state is currently process-local.
- Failures after the first streamed chunk are not counted.
- Redis-backed distributed circuit breaker storage is pending.
- Provider status integration requires coordination with Person B.

### Validation Results

- All 265 automated tests passed.
- Circuit opening, fail-fast rejection, provider-level blocking, half-open probing and reopening verified manually.
- Cross-provider fallback routing verified manually.
- Server-side request latency reduced from 1473.49 ms to 9.06 ms during the forced-timeout experiment, approximately 99.39%.
- Successful live Groq fallback was blocked by a missing API key.
- Successful recovery is covered by automated tests; live recovery has not yet been demonstrated.