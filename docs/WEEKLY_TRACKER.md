# LLM Gateway — Remaining Tasks

## Week 1
- [ ] Day 3 — Manual API testing
- [ ] Verify other pending Week 1 tasks against the project plan
-[ ] Day-5(Developer A)
    *End-to-end tests run the real app in-process with mocked upstream providers, and bypass key validation except in the missing-key test.
    *Error behaviour is verified end to end: errors before streaming return JSON with the right status, errors after it return an SSE error event with no [DONE].
    *Any live checks that were blocked by Google's capacity or by Groq being unreachable.

### Week 2 — Day 4 (Person A)

- [x] Per-provider circuit breaker
- [x] In-memory BreakerStore
- [x] Closed, open and half-open states
- [x] Retry and fallback integration
- [x] Streaming integration
- [x] Unit and end-to-end tests — 265 passed
- [x] Manual failure-handling verification
- [x] Manual fallback routing verification
- [ ] Successful live recovery demonstration
- [ ] Redis-backed BreakerStore — Person B
- [ ] Provider status integration — coordination with Person B