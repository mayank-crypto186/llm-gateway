# Week 2 review: Person A reviewing Person B's modules

- Reviewer: Person A
- Reviewed on: 2026-12-16
- Commit: TODO (git rev-parse --short HEAD)
- Scope: fake provider, retry tests, health tracker and status/readiness, Redis breaker store and its tests, docs.

## Summary

The reliability modules passed independent functional validation, with 138 focused tests and 357 full-suite tests passing on the Day 6 review branch. The most important result was confirmation that two independent gateway processes observe the same open circuit through real Redis, with successful fail-open and recovery checks. No merge-blocking issue was identified in the tested paths; v0.2 readiness remains subject to the pending checks and joint Day 7 review.

## What I ran

| Check | Result |
|---|---|
| pytest -q on main | 357 passed, 3 dependency deprecation warnings in 99.31s on the Day 6 review branch; main itself not separately verified |
| Focused reliability tests | 138 passed in 141.96s |
| Smoke tests | 5 passed |
| Clean clone following the README | Not checked |
| Redis keys after tripping a circuit (cb:*, hgetall, ttl) | cb:groq existed; state=open; consecutive_failures=3; TTL=3580s |
| State shared between two instances | Yes. Docker gateway on 8000 opened the circuit; local gateway on 8001 returned 503 provider_circuit_open with Retry-After: 11 and server-side duration 10.58ms |
| Redis stopped: chat request still works, /ready is 503 | Passed; Gemini request succeeded and breaker store logged fail-open. After Redis restart, PING returned PONG and /ready returned 200 |
| Client error not counted by tracker; status after repeated failures | Automated client-error exclusion and failure-status tests passed. Manual recovery status showed healthy, total_calls=5, consecutive_failures=0, breaker_state=closed. Manual client-error accounting and status during the failure streak were not separately captured |
| Recovery after cooldown | Passed; HTTP 200 after cooldown, Redis state=closed and consecutive_failures=0 |
| python -m pyflakes app tests | Pending |

### Manual latency observations

- Failing request with retries: 515ms client elapsed time.
- Initial three open-circuit requests: 98ms, 87ms and 92ms (mean 92.3ms, approximately 82.1% lower than the failing request).
- Later open-circuit requests: 222ms and 226ms.
- Fake-provider statistics after initial rejections: four calls (one HTTP 200 and three HTTP 500), confirming no extra upstream calls for those rejections.
- These are local observations, not a formal performance benchmark.

## Findings

| # | Severity | Where | Issue | Suggested fix |
|---|---|---|---|---|
| 1 | Low (verify) | docker-compose.yml / docker-compose.fake.yml | Review template flags development ports published on all interfaces, unauthenticated Redis and fake-provider controls; bindings and authentication not independently inspected in this run | Confirm configuration and bind development ports to 127.0.0.1 where appropriate |
| 2 | Low (verify) | Dockerfile | Review template flags COPY tests ./tests; current Dockerfile not independently inspected | Confirm and exclude tests from production image in Week 5 |
| 3 | Low | tests/test_breaker_integration.py | Shared Redis integration uses fakeredis; real Redis sharing was manually verified, but real Redis concurrent probe acquisition was not separately exercised | Consider optional real-Redis concurrency integration coverage |
| 4 | Low | Dependencies | Three deprecation warnings from Starlette, websockets and Uvicorn | Track compatible dependency upgrades |

Previous PR #25 review concerns about fallback route selection, Gemini streaming failure coverage, probe cleanup, fakeredis clarification and bounded fake-provider holds were addressed. Successful Gemini streaming and explicit partial-content assertions remain optional coverage improvements.

## Module checklist

| Area | Status | Notes |
|---|---|---|
| Redis breaker store | OK | Real Redis state, TTL, fail-open and cross-process sharing verified; automated atomicity and fencing tests passed |
| Breaker contract tests | OK | Shared contract tests passed for in-memory and fakeredis stores; real Redis sharing manually verified |
| Health tracker | OK | Window expiry, percentiles, thresholds, retry accounting, client-error exclusion and cancellation tests passed |
| Status and /ready | OK (tested paths) | Authenticated status request succeeded; breaker_state reported closed; readiness returned 503 during Redis outage and 200 after restoration. Negative auth not separately tested in this run |
| Fake provider | OK | Control endpoints, deterministic failure injection, streaming cuts, timeout and hold recovery tests passed |
| Retry tests | OK | Retry limits, jitter, Retry-After, non-retryable errors and network failure tests passed; not all sleep/isolation internals re-inspected |
| conftest and fixtures | OK (reviewed paths) | PR #25 probe cleanup and isolated fake-provider fixtures reviewed; no failures in regression suite; exhaustive leak/shadowing audit not performed |
| Docs | Partial | PR #25 fakeredis clarification reviewed; clean-clone README and full documentation consistency audit pending |

## Things done well

- Atomic Redis state transitions with probe leases and fencing protect against stale probe outcomes.
- Shared contract tests exercise both breaker stores consistently.
- Fake-provider controls make failure injection and recovery reproducible without live API keys.
- Integration tests exercise real Groq and Gemini adapters against fake upstreams.
- Health tracking excludes local client errors, circuit-open rejections and cancellations from provider failure accounting.
- Concurrent probe cleanup and bounded hold timeouts improve test reliability.

## Explaining B's modules back (my own words)

- **Breaker store:** Redis stores provider-specific state under cb:<provider>, including consecutive failures, opening time and probe information. Atomic Lua operations keep state checks and mutations together so competing gateway processes cannot both claim the same half-open probe. A probe lease permits recovery if a probe disappears; a unique probe identifier fences stale completion or release operations. Store failures allow traffic through rather than making Redis a hard dependency for chat requests.
- **Health tracker:** A rolling observation window records provider attempts, errors and latency samples. p50 and p95 describe median and tail latency. Status is determined using configured failure streak, error-rate and latency thresholds, with minimum sample rules. Client-side errors and cancellations are excluded from provider failure accounting; retries count as separate provider attempts. Historical last-error information may remain after recovery.
- **/ready:** Checks configured dependencies such as PostgreSQL and Redis. It returns HTTP 200 when required checks pass and HTTP 503 when a required dependency is unavailable. Redis failure can make readiness fail while chat still works through the breaker's fail-open policy.
- **Fake provider:** A controllable local upstream supports normal replies, delays, jitter, forced HTTP errors, scripted failures, Retry-After, hangs, streaming cuts and held responses. Tests use these modes to exercise actual adapters, retries, fallback, breaker transitions and concurrency without relying on external providers.

## Open questions for Person B

- Should we add an optional real-Redis concurrent half-open probe integration test for CI or Week 5?
- Should development port bindings be restricted to localhost before tagging v0.2, if the template's finding is confirmed?
- Can we add successful Gemini streaming integration and explicit partial-content assertions in a later test improvement?

## Release recommendation

No blocker identified in the verified reliability paths. Complete the pending commit identification, clean-clone README check, main-branch verification and pyflakes check before final joint release approval. Manual provider tests used fake upstreams, not live Groq/Gemini availability tests.
