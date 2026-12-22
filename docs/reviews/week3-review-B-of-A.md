# Week 3 review: Person B reviewing Person A's modules

- Reviewer: Person B
- Reviewed on: 2026-12-21
- Review snapshot: PR #42 at `b1ce5e8`, with `origin/main` at `819ecb1` merged into the working tree.
- Scope: provider usage normalization, token estimation, pricing, asynchronous usage logging, and streaming lifecycle. Person B's budget integration is included where it consumes the same usage and cost.

## Summary

The gateway uses coherent provider counts when available and estimates usage from request and completion text otherwise. The serving provider and model determine cost, including after fallback. The streaming path keeps upstream usage internal and uses the same calculated cost for usage logging and budget settlement. The remaining concerns are the accuracy of partial-stream estimates and the best-effort delivery of usage records.

## What I inspected and ran

| Check | Result |
|---|---|
| Provider adapters, schemas, and token resolution | Reviewed `app/providers/gemini.py`, `app/providers/groq.py`, `app/schemas.py`, and `app/tokens.py`. |
| Pricing, request lifecycle, and usage persistence | Reviewed `app/pricing.py`, `app/main.py`, `app/streaming.py`, and `app/usage_log.py`. |
| `python -m pytest -q` | 1,242 passed, 1 skipped, 3 warnings in 213.46 seconds. |
| `python -m pyflakes app tests` | Passed. |
| `python -m compileall -q app tests` | Passed. |
| `git diff --check` | Passed. |

The gateway tests exercise the real adapters against mocked HTTP responses and use in-process ASGI requests, fakeredis, and a recording database pool or other test doubles. Combined regressions cover Gemini cumulative snapshots and disconnects, Groq nested usage after fallback, usage-only streams, incomplete usage, and independent failure of logging or budget settlement. The optional PostgreSQL test requires `TEST_DATABASE_URL`. This review ran without it and made no live PostgreSQL, Redis, Gemini, or Groq integration calls.

## Findings

| # | Severity | Where | Observation | Suggested follow-up |
|---|---|---|---|---|
| 1 | Non-blocking | `app/providers/groq.py`, `app/streaming.py` | The Groq request omits an explicit option to include usage. The adapter consumes usable usage when supplied. Otherwise accounting relies on estimates, including when a disconnect prevents the final metadata from arriving. | Confirm usage delivery across supported Groq models and whether explicit opt-in is appropriate. |
| 2 | Non-blocking | `app/usage_log.py`, `app/streaming.py` | A full queue, exhausted write attempts, or process exit can lose rows. The database write and Redis settlement can succeed independently. | Define how operators should detect and reconcile discrepancies if these records are used for billing. |
| 3 | Non-blocking | `app/tokens.py`, `app/streaming.py` | Text-based estimates can miss hidden or non-text tokens. Large streamed completions switch to a byte-based estimate over the full observed output. | Track the proportion of estimated usage by provider and model so changes in metadata delivery are visible. |

## Module review checklist

| Area | Status | Notes |
|---|---|---|
| Normalized usage | Reviewed | Explicit prompt and completion counts must sum to a positive value. An explicit total must match their sum. Either component can be zero. Missing or incomplete usable counts fall back to estimation. An invalid provider payload can surface as a provider error. Non-streaming responses expose the usage source in `X-Gateway-Usage-Source`. Usage rows store the source as well. |
| Gemini streaming | Reviewed | Tool-use prompt tokens are added to input, cached tokens remain a subset of prompt tokens, and the output count includes thinking tokens reflected in the total. The adapter retains the latest usable snapshot and attaches it to relevant chunks, including final output. Snapshots replace prior counts. |
| Groq streaming | Reviewed | The adapter accepts usage at the top level or under `x_groq.usage`. Coherent top-level counts take precedence when the counts disagree. Usage-only frames remain internal, and the latest usable snapshot can be carried forward to the first choice-bearing chunk. |
| Pricing | Reviewed | USD rates use `Decimal` and can change on effective UTC dates. Only reported cache hits qualify for cached-input pricing. Estimated input uses the ordinary rate. Missing applicable pricing leaves the cost unknown and skips Redis spend. The serving model's rate applies after fallback. |
| PostgreSQL writer | Reviewed | The bounded queue batches rows in the background. Transient failures are retried within limits, bad records can be isolated, and insertion by record UUID deduplicates writer retries. Shutdown attempts a bounded flush before pool closure. Rows contain IDs, counts, cost, outcome, and timing. Prompt and response bodies are excluded. Requests rejected before the instrumented handler can be outside this logging path. |
| Stream lifecycle and settlement | Reviewed | Prefetch waits for choices before committing the SSE response. A metadata-only attempt can fall back or fail as HTTP JSON. After commitment, a provider error produces an SSE error without `[DONE]`. Disconnect cleanup closes upstream and settles observed usage once for the serving attempt, using the latest usable counts or a partial estimate. Redis settlement has a separate two-second deadline after upstream closure. |

## Things done well

- The same cost feeds usage logging and budget settlement, which makes agreement easy to assert even after fallback.
- The stream stores usage before yielding the associated client frame, so a disconnect during that send can still account for the snapshot.
- The combined tests exercise the adapter, gateway, writer, and budget tracker together with controlled dependencies.

## Three learnings

1. Checking whether token fields were explicitly supplied prevents schema defaults from making incomplete metadata look authoritative.
2. Cumulative provider snapshots need replacement semantics. Adding snapshots would double-count the same tokens.
3. Pricing cached tokens as a subset of input preserves the provider's total and applies the discount only where supported by the usage breakdown.

## Three questions for Person A

1. Which supported Groq models or endpoints need an explicit usage option, and can it be enabled uniformly?
2. When a stream ends early, should usage rows mark a provider snapshot as partial so readers can distinguish it from final provider totals?
3. What durability and reconciliation guarantees should PostgreSQL usage records and Redis spend provide if they become billing inputs?

## Follow-ups

- [ ] Verify real upstream usage delivery for Groq and Gemini with authorized test credentials.
- [ ] Run the PostgreSQL integration test against an isolated database and verify stream settlement against an isolated Redis instance.
