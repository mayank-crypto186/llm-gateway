# LLM Gateway — Remaining Tasks

## Week 1
- [ ] Day 3 — Manual API testing
- [ ] Verify other pending Week 1 tasks against the project plan
-[ ] Day-5(Developer A)
    *End-to-end tests run the real app in-process with mocked upstream providers, and bypass key validation except in the missing-key test.
    *Error behaviour is verified end to end: errors before streaming return JSON with the right status, errors after it return an SSE error event with no [DONE].
    *Any live checks that were blocked by Google's capacity or by Groq being unreachable.

## Week 2
- [ ] To be updated at the end of the week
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