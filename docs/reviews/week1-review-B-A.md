# Week 1 review: Person B reviewing Person A's modules

- Reviewer: Person B
- Reviewed on: 2026-12-07
- Review snapshot: `838a491`
- Scope: provider abstraction and adapters, model routing, streaming, request/response schemas, and the existing automated test suite.
- Attribution note: this review snapshot is the current checkout. The Docker files in this branch were contributed by Person B in the earlier Docker work and are not assessed as Person A's implementation here.

## Summary

The implemented provider and streaming code is structured clearly, and the existing test suite passes: **66/66 tests passed** on this checkout. The main issue observed is that model routing sends every model whose name does not start with `gemini` to Groq, so an unsupported or misspelled model name is not rejected at the gateway. Several supporting modules (`cache.py`, `resilience.py`, `metrics.py`, and `usage.py`) are empty in this checkout; confirm whether these are intentionally deferred beyond Week 1 before treating them as incomplete deliverables.

## What I inspected and ran

| Check | Result |
|---|---|
| Inspected `app/providers/base.py` | Reviewed |
| Inspected `app/providers/groq.py` and `app/providers/gemini.py` | Reviewed |
| Inspected `app/main.py` and `app/routes_models.py` | Reviewed |
| Inspected `app/streaming.py` and `app/schemas.py` | Reviewed |
| `pytest -v` | **66 passed** |
| `app/cache.py` | Empty (0 bytes) |
| `app/resilience.py` | Empty (0 bytes) |
| `app/metrics.py` | Empty (0 bytes) |
| `app/usage.py` | Empty (0 bytes) |
| `app/router.py` | Empty (0 bytes); provider selection currently lives in `app/main.py` |

The test result applies to the current checkout (`838a491`). It does not by itself prove that every unimplemented or untested feature works.

## Findings

Severities are suggested.

| # | Severity | Where | Issue | Suggested fix |
|---|---|---|---|---|
| 1 | Medium | `app/main.py`, `pick_provider()` | Any model name not starting with `gemini` is routed to Groq. Unsupported or misspelled model names therefore reach the Groq adapter instead of receiving a clear model-not-found response. | Validate the requested model against the supported model registry and return a consistent `model_not_found` error for unknown models. Keep the model list and routing source of truth aligned. |
| 2 | To confirm against scope | `app/cache.py`, `app/resilience.py`, `app/metrics.py`, `app/usage.py` | These modules are empty in the reviewed checkout. This means caching, resilience/retry orchestration, metrics, and usage/cost tracking are not implemented in these files. | Confirm whether these are explicitly planned for a later week. If any are Week 1 acceptance criteria, implement them or document the deferral and update the scope. |

No further confirmed functional defect was established from the files inspected. In particular, the E2E tests verify rejection of unsupported `tool` message roles and handling of a truncated Gemini stream.

## Module review checklist

| Area | Status | Notes |
|---|---|---|
| Provider interface (`app/providers/base.py`) | Reviewed | Defines a common provider abstraction and normalized `ProviderError`. |
| Groq adapter (`app/providers/groq.py`) | Reviewed | Uses an async HTTP client, request timeouts, normalized provider errors, SSE parsing, and client cleanup. |
| Gemini adapter (`app/providers/gemini.py`) | Reviewed | Translates requests/responses, handles streaming, maps provider errors, and closes its HTTP client. |
| Provider selection (`app/main.py`) | Issue noted | Gemini is selected by the `gemini` prefix; all other model names fall through to Groq. |
| Model list (`app/routes_models.py`) | Reviewed | Static model list; it should remain consistent with routing and actual provider-supported models. |
| Streaming (`app/streaming.py`) | Reviewed | Reads the first chunk before returning the response, emits SSE events, reports mid-stream provider errors, and closes the upstream generator in `finally`. |
| Schemas (`app/schemas.py`) | Reviewed | Defines common request, response, chunk, and error models. `n` and message content validation could be made stricter if required by the API contract. |
| Cache/resilience/metrics/usage | Not implemented in these files | Empty modules in the reviewed checkout; scope and delivery timing need confirmation. |

## Things done well

- The provider interface gives Groq and Gemini a shared contract.
- Provider adapters use asynchronous HTTP clients with explicit timeouts.
- Provider errors are normalized into a common exception type.
- Streaming handles early errors before response headers are sent and reports errors that occur after streaming begins.
- The streaming generator closes the upstream iterator in a `finally` block.
- E2E tests cover both providers, normal and streaming responses, authentication gating, unsupported message roles, and truncated-stream behavior.
- The complete existing test suite passed on this checkout (66/66).

## Explaining Person A's modules back (my own words)

- Provider abstraction: `Provider` defines the operations each provider adapter must implement. `ProviderError` carries a normalized status, code, message, and retryability flag.
- Provider adapters: Groq and Gemini translate gateway requests into provider-specific HTTP requests, parse provider responses, handle streaming, and convert upstream failures into `ProviderError`.
- Routing: `pick_provider()` in `main.py` chooses Gemini for model names beginning with `gemini`; otherwise it chooses Groq. This fallback behavior is the main finding in this review.
- Streaming: `stream_response()` reads the first provider chunk before returning a `StreamingResponse`. `sse_stream()` emits later chunks, sends `[DONE]` only after normal completion, and closes the provider iterator.
- Model listing: `/v1/models` currently returns a static list. The code comments indicate that a later model-group/fallback configuration is intended to become the source of truth.

## Open questions for Person A

- Should an unknown model return a gateway `model_not_found` error instead of being sent to Groq?
- Are caching, retry/fallback orchestration, metrics, and usage/cost tracking intentionally deferred to a later milestone?
- When the model-group/fallback configuration is added, will `/v1/models` and provider routing both read from that same source of truth?
- Is the non-retryable `stream_truncated` behavior intentional because retrying after partial output could duplicate generated text?

## Follow-ups

- [ ] Validate model names against the supported model registry and add an E2E test for an unknown model.
- [ ] Confirm and document the milestone/scope for the empty cache, resilience, metrics, and usage modules.
- [ ] Add a test that confirms the model list and routing configuration cannot drift apart.
- [ ] Clarify the intended behavior for retry/fallback after a stream has already emitted partial output.
