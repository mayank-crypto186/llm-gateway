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
- [x] Full regression suite — 327 passed, 0 failed
- [x] Documentation updated
- [ ] Successful live provider recovery demonstration
- [ ] Successful live Groq fallback demonstration
- [ ] Final PR review and merge

### Week 2 — Day 5: Person A

**Status:** Completed

- Implemented structured SSE error handling for mid-stream failures.
- Added explicit stream outcomes: completed, error and disconnected.
- Added regression coverage for Gemini and Groq timeouts, connection drops and malformed streaming data.
- Verified compatibility with provider health tracking and circuit-breaker behaviour.
- Confirmed no retry or fallback after streaming has started.
- Manually verified successful streaming, mid-stream failure and client disconnection using the Docker-based fake provider.

**Verification:**
- Syntax compilation: Passed.
- Streaming tests: 38 passed.
- Full regression suite: 344 passed, 3 dependency deprecation warnings.
- Manual healthy stream: 7 chunks followed by `[DONE]`.
- Manual failed stream: 3 chunks followed by `provider_unreachable`, without `[DONE]`.
- Client disconnection: Verified after 1 and 5 chunks without provider failure logs.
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

## Week 3 — Day 1: Person A

**Status:** Completed

- [x] Week 3 Day 1 — Person A: Token counting
  - Provider-reported usage priority
  - tiktoken estimation and heuristic fallback
  - Background encoder initialization
  - Usage source headers and structured logging
  - Structured usage logging through Python's `extra` parameter
  - Updated logging assertions and privacy tests
  - 384 regression tests passed, 0 failures, 3 existing warnings
  - Five live token-count comparisons completed
  - Docker structured JSON logging verified using fake Groq
  - All six usage fields and request ID correlation verified
  - Peer review implementation feedback addressed
  - Streaming usage deferred to Day 3

## Week 3 — Day 2: Person A

**Status:** Implementation and testing completed; merged in Week 3.

- [x] Week 3 Day 2 — Person A: Cost calculation
  - Model pricing YAML configuration
  - Input and output token-based cost calculation
  - Pricing configuration validation
  - Cost response header
  - Cost logging and request ID correlation
  - Actual serving model-based fallback cost calculation
  - Model routing and README updates
  - Pricing unit and end-to-end tests
  - Redis lifespan test compatibility
  - Compilation, linting and whitespace checks passed
  - Docker startup and readiness verified
  - Fake Gemini and Groq cost verification completed
  - Default route cost verification completed
  - Cross-provider fallback cost verification completed
  - Normal Docker configuration restored
  - Full regression suite: 559 passed, 0 failures.
  - Execution time: 148.02 seconds.
  - Three existing dependency deprecation warnings.
  - Python compilation, Pyflakes and Git whitespace checks passed.

### Peer Review Corrections

**Status:** Implementation and regression testing completed; reviewed and integrated.

- [x] Cached-token metadata preservation
- [x] Groq and Gemini cached-input pricing
- [x] Cached and uncached token cost calculation
- [x] Correct total cost rounding using Decimal
- [x] Scheduled Gemini pricing effective January 1, 2027
- [x] Automatic price selection based on UTC date
- [x] Exception-safe startup resource cleanup using AsyncExitStack
- [x] Model removal and migration documentation
- [x] Removed model HTTP 404 verification
- [x] Invalid cached-token metadata handling
- [x] Cached-token pricing after provider fallback
- [x] Structured cost logging
- [x] Cached-token regression tests
- [x] Startup failure cleanup regression tests
- [x] Scheduled pricing end-to-end tests
- [x] Documentation synchronized

### Verification Results

| Check | Result |
|---|---|
| Pricing tests | 51 passed |
| Token-counting tests | 33 passed |
| Health integration tests | 9 passed |
| End-to-end tests | 56 passed |
| Total focused tests | 149 passed |
| Additional regression cases | 46 passed |
| Previous regression baseline | 513 passed |
| Full regression suite | 559 passed |
| Failed tests | 0 |
| Execution time | 207.53 seconds |
| Dependency deprecation warnings | 3 existing warnings |
| Python compilation | Passed |
| Pyflakes | Zero findings |

### Integration with Person B

- [x] Synchronized with main after PR #32 merge
- [x] Resolved application lifecycle merge conflict
- [x] Preserved Redis rate limiting and circuit breaker
- [x] Preserved pricing and token-counting functionality
- [x] Combined regression suite — 585 passed, 0 failures
- [x] Git whitespace validation

### Additional Peer Review Corrections

- [x] Gemini response structure validation
- [x] Normalized malformed responses into HTTP 502
- [x] Malformed response regression tests
- [x] Valid response compatibility verification
- [x] Compilation, linting and whitespace validation
### Token Usage Consistency — Peer Review Correction

- [x] Reject inconsistent Gemini token counts
- [x] Normalize invalid usage into HTTP 502 provider_error
- [x] Preserve valid zero-completion-token responses
- [x] Add two regression tests
- [x] Gemini adapter suite — 42 passed
- [x] Full regression suite — 615 passed, 0 failures
- [x] Final peer review and merge (included in Week 3 main).


## Week 3 — Day 3: Person A

**Status:** Implementation, verification and combined integration completed.

### Implementation

- [x] PostgreSQL usage_logs schema
- [x] Asynchronous usage logging
- [x] Bounded queue and batched database writes
- [x] UUID-based idempotent insertion
- [x] Per-API-key usage attribution
- [x] Request ID correlation
- [x] Non-streaming usage and cost persistence
- [x] Streaming usage settlement
- [x] Gemini streaming usage metadata
- [x] Estimated streaming usage fallback
- [x] Streaming outcome classification
- [x] Provider failure and unknown-model logging
- [x] Actual serving provider and model attribution
- [x] Database write failure handling
- [x] Exception-safe application lifecycle integration
- [x] Graceful shutdown queue flushing

### Peer Review Corrections

- [x] Bounded streaming memory accounting
- [x] Full-response token estimation after buffer overflow
- [x] Positive usage logging configuration validation
- [x] Usage schema and record token validation
- [x] PostgreSQL non-negative token constraints
- [x] Combined Redis budget and PostgreSQL usage tests
- [x] Gemini metadata-only and malformed metadata tests
- [x] Disconnect and unstarted stream regression tests
- [x] Added 74 new regression test cases
- [x] Day 3 regression suites: 871 passed on the usage branch and 891 passed in later branch verification, with 0 failures in both.
- [x] Compilation, linting and whitespace checks passed
- [x] PostgreSQL constraint installation verified
- [x] Negative token insertion rejected
- [x] Existing records preserved; zero invalid legacy records
- [x] Docker combined accounting verification
- [x] Streaming and non-streaming usage persistence verified
- [x] Redis non-streaming settlement verified
- [x] Final peer review and merge for the Day 6 integration (PR #42).

### Person A — Admin API

- [x] Separate administrator authentication
- [x] Disabled-by-default admin API
- [x] API key creation endpoint
- [x] Paginated key listing
- [x] Key inspection and usage analytics
- [x] Idempotent key revocation
- [x] Existing PostgreSQL schema compatibility
- [x] Administrative privilege separation
- [x] Real PostgreSQL integration test
- [x] Live Docker verification
- [x] Raw key leakage check

### Week 3 Day 5 — Person A

#### Initial implementation and verification

- [x] Separate Locust environment configured.
- [x] Token-bucket correctness oracle implemented.
- [x] Burst, steady and isolation scenarios implemented.
- [x] 33 correctness-oracle regression tests passed.
- [x] All five initial live concurrency scenarios passed.
- [x] 64,658 observed requests across five load tests.
- [x] Two-instance shared Redis verification completed.
- [x] All 30 initial temporary API keys revoked.
- [x] Initial regression suite: 1,041 passed, 0 skipped.
- [x] Real PostgreSQL admin integration test passed.
- [x] Pull request #40 submitted.

#### Final integration and review verification

- [x] Integrated Person A and Person B load-test implementations.
- [x] Implemented all requested review fixes.
- [x] Full regression suite: 1,210 passed, 0 failures, 0 skipped.
- [x] Focused local and Docker tests: 202 passed each.
- [x] Real PostgreSQL integration verified.
- [x] Docker test build, collection and file inventory verified.
- [x] Fake-provider safety and authentication verified.
- [x] API-key revocation and cleanup verified.
- [x] Rate-limit header validation verified.
- [x] Improved concurrency detection verified.
- [x] All six single-instance and multi-instance scenarios passed.
- [x] 59,617 requests tested: 993 admitted, 58,624 rate-limited.
- [x] All 36 newly created test keys revoked.
- [x] All 66 cumulative load-test keys revoked; zero active keys.
- [x] Three existing dependency deprecation warnings documented.
- [x] Usage-count discrepancy and testing limitations documented.
- [x] PR #40 received teammate approval and merged into main.
- [x] PR #39 merged the deterministic verifier regressions into main.

### Week 3 Day 6 — Combined review

- [x] PR #41 merged the review notes and guide into main.
- [x] PR #42 re-reviewed and merged into main (`3a051f6`).
- [x] Malformed optional Groq usage is ignored without invalidating a valid stream.
- [x] Final re-review at `a8f7545`: 1,260 local passes, 0 failures, 0 skipped;
  345 focused integration passes, 29 Groq-specific passes and 240 focused Docker passes.
- At `bf8747d`, the reviewer reported 1,243 local passes including the PostgreSQL admin test, plus 223 focused Docker passes. GitHub Actions had no configured workflows and no runs for that commit.
- Concurrent requests can exceed soft budgets. PostgreSQL usage logging and Redis settlement are independent, best-effort operations. See [accounting limitations](contracts.md).


### Week 3 Day 7 — Joint release preparation (Person A and Person B)

Verification recorded on 2026-12-22 against merged main (`3a051f6`).
The release tag is not created yet; final merged-commit verification is required.

- [x] Week 3 implementation and reciprocal reviews integrated (PRs #30–42).
- [x] Person A: provider token accounting, pricing, usage logging, Admin API and load-test scenarios.
- [x] Person B: Redis rate limiting, daily/monthly budget enforcement, and deterministic limiter concurrency verification.
- [x] Prior release tags v0.1 and v0.2 verified locally and remotely.
- [x] Main regression suite: 1,260 passed, 0 failed, 0 skipped in 175.94 s; three dependency warnings.
- [x] Real PostgreSQL integration enabled; compileall, Pyflakes, test collection and whitespace checks passed; no nested test functions found.
- [x] Fresh clone at the same commit, new Compose volumes, fake-provider startup, health/readiness, admin authentication and fake-only preflight passed.
- [x] Four basic smoke checks passed; separate feature checks verified chat (including streaming), cost and usage accounting, 429/Retry-After, daily/monthly HTTP 402 and key revocation.
- [x] All three single-instance and all three two-instance Locust scenarios passed; exit code 0 for each runner.
- [x] Single-instance: 28,230 observed requests; 496 admitted and 27,734 rate-limited.
- [x] Two instances: 34,014 observed requests; 496 admitted and 33,518 rate-limited.
- [x] Total Day 7 load test results: 62,244 observed requests; 992 admitted and 61,252 rate-limited.
- [x] Server-side usage counts matched observed admissions for every Day 7 scenario; both gateways served traffic.
- [x] All 36 new Locust keys and four separate feature-test keys revoked.
- [x] `.env` ignored and untracked; initial heuristic secret scan returned no matches.
- [x] Release preparation changes: API metadata 0.3.0, README, configuration example and [v0.3 release notes](releases/v0.3.md).
- [ ] Confirm outstanding PRs and agree with Person B on documented limitations and deferred issues.
- [ ] Test release preparation branch; open PR and obtain Person B approval.
- [ ] Merge release PR and re-run the complete regression suite on the exact final main commit.
- [ ] Create and push one annotated v0.3 tag, verify a fresh tagged clone and publish the GitHub release.

The Day 7 load tests measure correctness, not production throughput or strict
budget guarantees. See the release notes for limitations and follow-ups.
