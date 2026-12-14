# LLM Gateway — Remaining Tasks

## Week 1
- [ ] Day 3 — Manual API testing
- [ ] Verify other pending Week 1 tasks against the project plan
-[ ] Day-5(Developer A)
    *End-to-end tests run the real app in-process with mocked upstream providers, and bypass key validation except in the missing-key test.
    *Error behaviour is verified end to end: errors before streaming return JSON with the right status, errors after it return an SSE error event with no [DONE].
    *Any live checks that were blocked by Google's capacity or by Groq being unreachable.

#
## Week 2 — Day 4 (Person A and Person B)

- [x] Per-provider circuit breaker
- [x] In-memory BreakerStore
- [x] Redis-backed BreakerStore
- [x] Closed, open and half-open states
- [x] Atomic Redis state transitions
- [x] Probe lease management
- [x] Unique probe ownership and stale probe fencing
- [x] Retry and fallback integration
- [x] Full-stream lifecycle integration
- [x] Provider failure classification
- [x] Provider health and status integration
- [x] Redis fail-open handling
- [x] Shared in-memory and Redis contract tests
- [x] Circuit breaker end-to-end tests
- [x] Retry test isolation
- [x] Breaker store fixture isolation
- [x] Manual failure-handling verification
- [x] Manual fallback routing verification
- [x] Merge conflicts resolved
- [x] Production code verified against main
- [x] Full regression suite — 318 passed, 0 failed
- [x] Documentation updated
- [ ] Successful live provider recovery demonstration
- [ ] Successful live Groq fallback demonstration
- [ ] Final PR review and merge
