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

Verification recorded on 2026-12-22 against merged main
(`3a051f6`). The technical joint acceptance checks have passed.
The release tag has not yet been created.

#### Integration and regression verification

- [x] Week 3 implementation and reciprocal reviews integrated (PRs #30–42).
- [x] Person A: provider token accounting, pricing, usage logging, Admin API and load-test scenarios.
- [x] Person B: Redis rate limiting, daily/monthly budget enforcement and deterministic limiter concurrency verification.
- [x] Prior release tags v0.1 and v0.2 verified locally and remotely.
- [x] Main regression suite: 1,260 passed, 0 failed, 0 skipped in 175.94 s.
- [x] Release preparation branch regression: 1,260 passed, 0 failed, 0 skipped in 165.79 s.
- [x] Independent fresh-clone regression: 1,260 passed, 0 failed, 0 skipped in 167.27 s.
- [x] Real PostgreSQL integration test passed.
- [x] Python compilation, Pyflakes, test collection and whitespace checks passed.
- [x] Three existing dependency deprecation warnings documented.

#### Clean-clone verification

- [x] Fresh clone of merged main (`3a051f6`) completed.
- [x] Fresh Python virtual environment and dependency installation successful.
- [x] Docker Compose build and startup successful with new volumes.
- [x] Gateway, fake provider, Redis and PostgreSQL services healthy.
- [x] Health and readiness endpoints verified.
- [x] Admin authentication returned HTTP 200.
- [x] Fake-provider safety preflight verified.
- [x] Four basic smoke checks passed; optional authenticated smoke check skipped.
- [x] Separate authenticated feature tests verified chat, streaming, cost calculation, usage logging and key revocation.

#### Live concurrency and load verification

- [x] All three single-instance and all three two-instance Locust scenarios passed.
- [x] Both automated scenario runners exited with code 0.
- [x] Single-instance: 28,230 requests, 496 admitted and 27,734 rate-limited.
- [x] Two instances: 34,014 requests, 496 admitted and 33,518 rate-limited.
- [x] Total Locust results: 62,244 requests, 992 admitted and 61,252 rate-limited.
- [x] PostgreSQL usage counts matched observed admissions for every reported Day 7 scenario.
- [x] Traffic verified across both gateway instances.
- [x] All 36 temporary Locust keys and four separate feature-test keys revoked.

#### Joint acceptance — rate limiting and budget enforcement

- [x] Temporary API key configured with a rate limit of 5 requests/minute and a daily budget of $0.01.
- [x] Six concurrent chat requests produced five HTTP 200 responses and one HTTP 429 response.
- [x] X-RateLimit-Limit verified: 5.
- [x] X-RateLimit-Remaining verified: 0.
- [x] X-RateLimit-Reset verified: 60 seconds.
- [x] Retry-After verified: 12 seconds.
- [x] HTTP 402 budget rejection verified after waiting for a rate-limit token to refill.
- [x] X-Budget-Reset verified: 2026-12-23T00:00:00+00:00.
- [x] Daily budget remaining verified: $0.000000.
- [x] Five successful requests produced five priced PostgreSQL usage records.
- [x] HTTP response cost total: $0.0113437500.
- [x] PostgreSQL usage spend: $0.0113437500.
- [x] Redis daily spend: $0.0113437500.
- [x] Redis monthly spend: $0.0113437500.
- [x] All four accounting values matched exactly.
- [x] Rejected requests were not charged.
- [x] Temporary joint acceptance key successfully revoked.
- [x] All joint acceptance checks passed with exit code 0.

#### Independent limiter verifier

- [x] Fresh temporary key configured with a 5 RPM quota.
- [x] 100 requests executed with 50 concurrent workers.
- [x] Five requests admitted and 95 rate-limited.
- [x] Expected admission range: 5–5.
- [x] Execution time: 0.475 seconds.
- [x] Limiter verifier returned PASS with exit code 0.
- [x] Temporary verifier key successfully revoked.

Actual verifier output:

    requests=100 concurrency=50 elapsed=0.475s
    admitted=5 rejected=95 expected=5..5
    PASS

#### Documentation and release preparation

- [x] API metadata version updated to 0.3.0.
- [x] README updated with Week 3 features and configuration instructions.
- [x] Missing configuration settings added to `.env.example`.
- [x] Detailed [v0.3 release notes](releases/v0.3.md) prepared.
- [x] `.env` ignored and untracked; initial heuristic secret scan returned no matches.
- [x] Release preparation branch created and regression-tested.
- [x] Release preparation PR submitted.
- [x] Requested live joint acceptance verification completed.
- [ ] README feature checklist and Traffic control section updated with final acceptance evidence.
- [ ] Release notes updated with final joint acceptance results.
- [ ] Final documentation changes committed and pushed to the existing release PR.
- [ ] Acceptance evidence attached to the release PR.
- [ ] Person B re-review and approval received.
- [ ] Outstanding PRs and deferred limitations reviewed.
- [ ] Release preparation PR merged into main.
- [ ] Complete regression suite passed on the exact final main commit.
- [ ] Annotated v0.3 tag created and pushed.
- [ ] Fresh tagged clone verified.
- [ ] GitHub v0.3 Release published.

#### Documented limitations

- Monetary budgets remain soft limits. The joint acceptance
  test recorded $0.0113437500 against a daily budget of $0.01.
  Subsequent requests were correctly rejected with HTTP 402.
- PostgreSQL usage logging and Redis settlement remain
  independent, best-effort operations.
- Client-observed admission timing cannot prove the absence
  of every possible server-side race.
- Multi-instance access-log totals differed from client-observed
  request counts by 56 entries; the difference remains unexplained.
- Local load tests demonstrate observed correctness rather than
  production throughput or strict spending guarantees.
- Live upstream Gemini and Groq behavior was not verified by
  the fake-provider acceptance tests.
- Three existing dependency deprecation warnings remain.
- GitHub Actions CI was not configured during the recorded review.

See the [v0.3 release notes](releases/v0.3.md) for detailed
verification results, upgrade requirements and follow-ups.

## Week 4

### Week 4 Day 1 — Person A: Exact-match response cache

- [x] Redis-backed exact-match cache implemented.
- [x] Configurable TTL, scope, eligibility, entry size and timeout.
- [x] Canonical SHA-256 cache key construction.
- [x] Per-key cache isolation.
- [x] Cache startup and shutdown integrated.
- [x] Cache lookup after authentication, rate-limit and budget checks.
- [x] Cache storage after response usage settlement.
- [x] Streaming and non-deterministic request bypass.
- [x] Live MISS, HIT, HIT sequence verified.
- [x] Increasing Age header verified.
- [x] Fake-provider request counter increased by exactly one during the quota test.
- [x] Redis entry contained the fake response without the original test prompt.
- [x] Default TTL of 3600 seconds verified.
- [x] Short TTL test: MISS, HIT, MISS after expiration.
- [x] PostgreSQL cache-hit flags and original token counts verified.
- [x] Budget test: 10 requests, 1 paid request and 9 zero-cost hits.
- [x] PostgreSQL and Redis spend matched at $0.0000217500.
- [x] Rate-limit test: 5 admitted, 1 rejected with HTTP 429.
- [x] Redis failure: first cache lookup bypassed in 0.2527 s.
- [x] Cooldown: second cache lookup bypassed in 0.0002 s.
- [x] One cache Redis error recorded across both lookups.
- [x] Cache recovered after Redis restarted.
- [x] Default cache configuration restored.
- [x] All three temporary test keys revoked; zero active keys.
- [x] Focused cache and integration suite: 287 passed.
- [x] Full regression suite: 1,319 passed, 0 failed,0 skipped in 173.70s.
- [x] Real PostgreSQL integration verified.
- [x] Three existing dependency deprecation warnings documented.
- [x] Git whitespace checks passed.
- [x] Integrated latest main, including PR #44.
- [x] Addressed peer-review concern about fallback response caching.
- [x] Restricted cache storage to successful responses with zero fallbacks.
- [x] Verified fallback MISS, recovered primary MISS, subsequent HIT.
- [x] Verified provider attribution and cache-hit usage accounting.
- [x] Combined focused suite: 168 passed.
- [x] Combined regression suite: 1,339 passed, 0 failed,
      0 skipped in 185.26 seconds.
- [x] Real PostgreSQL integration passed.
- [x] Compilation, Pyflakes, dependency and whitespace checks passed.
- [ ] Teammate re-review and final approval.
- [ ] PR merged into main.
Known limitations:
- Full gateway Redis outage tests returned HTTP 504 with
  provider_timeout for both cache-eligible and cache-ineligible
  requests. Cache-specific failure handling passed.
- Concurrent identical first requests are not coalesced.
- Streaming responses are not cached.
- Semantic caching and advanced cache rules are deferred
  to subsequent Week 4 tasks.

### Week 4 Day 2 — Person A: Per-request cache rules

Initial verification: 2026-12-24.
Combined integration and review verification: 2026-12-25.

#### Implementation

- [x] Implemented X-Gateway-Cache-Control directive parsing.
- [x] Implemented opt-in, no-cache, no-store, max-age and ttl.
- [x] Added strict validation of malformed known directives.
- [x] Added configurable maximum TTL and opt-in settings.
- [x] Added cache bypass reasons and TTL response headers.
- [x] Implemented authenticated exact-cache purge endpoint.
- [x] Preserved Day 1 fallback-provider storage restriction.
- [x] Preserved per-key cache isolation.
- [x] Preserved cache-hit accounting and request-check ordering.
- [x] Preserved authentication, rate limiting and budget enforcement.
- [x] Preserved streaming exclusions.

#### Initial automated verification

- [x] Focused regression suite: 254 passed in 40.13 seconds.
- [x] Initial full regression suite: 1,418 passed, 0 failed,
      0 skipped in 220.21 seconds.
- [x] Pre-PR regression suite: 1,418 passed, 0 failed,
      0 skipped in 224.19 seconds.
- [x] Real PostgreSQL integration enabled.
- [x] Compilation, Pyflakes and dependency checks passed.
- [x] Git whitespace checks passed.
- [x] Three existing dependency deprecation warnings documented.

#### Live acceptance verification

- [x] All nine live cache-rule scenarios passed.
- [x] Missing temperature returned BYPASS with no_temperature.
- [x] Explicit opt-in verified: MISS followed by HIT.
- [x] no-cache returned REFRESH.
- [x] no-store returned BYPASS with no_store.
- [x] max-age freshness rejection verified.
- [x] Five-second TTL expiration verified.
- [x] Maximum TTL clamped to 86400 seconds.
- [x] Invalid TTL returned HTTP 400.
- [x] Streaming responses carried no cache headers.
- [x] Unauthorized purge returned HTTP 401.
- [x] Authenticated purge removed two exact-cache entries.
- [x] Exact-cache entry count decreased from 2 to 0.
- [x] Other Redis entry count remained unchanged at 87.
- [x] Post-purge requests returned MISS followed by HIT.
- [x] Fake-provider counter increased from 9 to 10.
- [x] Cache-hit cost verified as $0.0000000000.
- [x] Disabled-cache purge returned HTTP 409 cache_disabled.
- [x] Both requests with caching disabled returned HTTP 200.
- [x] Normal cost calculation remained active with caching disabled.
- [x] Original cache configuration restored.
- [x] PostgreSQL and Redis readiness verified.
- [x] Temporary test key revoked; zero active test keys.

#### Peer-review corrections and combined integration

- [x] Teammate reviewed the cache rules parser, freshness handling,
      admin purge and request lifecycle integration.
- [x] No blocking code-level issues reported.
- [x] Documented SCAN-based purge as best-effort during
      concurrent cache writes.
- [x] Documented that entries created or recreated during purge
      may remain after the operation completes.
- [x] Updated README, contracts and architectural decisions.
- [x] Integrated latest main, including Person B's PR #46
      (54e8421), without merge conflicts.
- [x] Preserved independent exact-cache and semantic-cache components.
- [x] Started isolated disposable PostgreSQL + pgvector service.
- [x] Semantic-cache migration executed successfully.
- [x] Real gateway PostgreSQL Admin API integration test passed.
- [x] Combined regression suite: 1,548 passed, 0 failed,
      0 skipped in 257.19 seconds.
- [x] All 130 semantic-cache tests included in combined validation.
- [x] Compilation, Pyflakes, dependency and whitespace checks passed.
- [x] Final self-review completed.

#### Combined regression summary

| Component | Test count |
|---|---:|
| Week 4 Day 1 baseline | 1,339 |
| Person A Day 2 additions | 79 |
| Person B Day 2 additions | 130 |
| Combined total | 1,548 |
| Failed | 0 |
| Skipped | 0 |

#### Known limitations

- SCAN-based cache purge is best-effort during concurrent writes;
  it does not provide atomic invalidation.
- No per-key purge endpoint.
- No single-flight protection for concurrent identical misses.
- Streaming responses remain uncacheable.
- Explicit opt-in may reuse non-deterministic responses.
- Cache-specific Redis failure handling does not guarantee
  complete gateway availability during Redis outages.
- Semantic-cache storage is available as an isolated prototype.
  Production semantic-cache reuse remains disabled.
- Live acceptance testing used the fake provider, not real
  upstream Gemini or Groq services.
- Three existing dependency deprecation warnings remain.

#### Final integration status

- [x] Implementation completed.
- [x] Automated and live acceptance testing completed.
- [x] README, contracts, decisions and configuration example updated.
- [x] Peer-review recommendations addressed.
- [x] Latest main integrated.
- [x] Combined regression verification completed.
- [ ] Review corrections committed and pushed.
- [ ] Final teammate approval.
- [ ] PR merged into main.

Next: Week 4 Day 3 — semantic-cache request lifecycle integration,
subject to eligibility, correctness and model-selection requirements.

### Week 4 Day 3 — Person A: Semantic cache integration

Verification recorded on 2026-12-25.

- [x] Integrated both Person A and Person B's Day 2 implementations.
- [x] Created independent Day 3 semantic cache branch.
- [x] Implemented semantic lookup after an eligible exact-cache miss.
- [x] Integrated existing PostgreSQL + pgvector storage.
- [x] Implemented versioned pointers to Redis exact-cache entries.
- [x] Preserved exact-cache lookup precedence.
- [x] Enforced per-key and request-context isolation.
- [x] Preserved original prompt identity and generation parameters.
- [x] Implemented no-semantic cache-control directive.
- [x] Preserved no-store, no-cache, max-age and TTL behavior.
- [x] Implemented semantic refresh without similarity search.
- [x] Implemented semantic similarity and match headers.
- [x] Verified stale and dangling pointer handling.
- [x] Implemented semantic timeout and cooldown handling.
- [x] Preserved authentication, rate limiting and budget checks.
- [x] Preserved zero-cost cache-hit usage accounting.
- [x] Prevented indexing of fallback-provider responses.
- [x] Extended authenticated admin purge to semantic pointers
      when the experimental backend is present.
- [x] Verified unrelated semantic records remain unaffected by purge.
- [x] Preserved existing exact-cache behavior.
- [x] Kept production semantic reuse disabled.
- [x] Verified startup does not select an unapproved embedding model.
- [x] Python compilation, Pyflakes and dependency checks passed.
- [x] Focused regression suite: 262 passed in 42.41 seconds.
- [x] PostgreSQL 16 + pgvector 1.0.0 integration verified.
- [x] Real gateway pointer adapter test passed.
- [x] Combined semantic regression: 156 passed in 11.08 seconds.
- [x] Real admin PostgreSQL integration passed.
- [x] Full regression suite: 1,557 passed, 0 failed,
      0 skipped in 147.10 seconds.
- [x] Targeted acceptance suite: 9 passed in 2.68 seconds.
- [x] Three existing dependency deprecation warnings documented.
- [x] Docker image build and container health checks passed.
- [x] Health, readiness and fake-only preflight passed.
- [x] Live exact-cache regression: MISS, HIT, HIT.
- [x] Exact-match response headers verified.
- [x] Initial request cost: $0.0000217500.
- [x] Both cache hits incurred zero additional cost.
- [x] Live semantic reuse confirmed disabled.
- [x] Temporary test API key revoked.
- [x] README, contracts, decisions and configuration example updated.
- [x] Latest main integrated at the time of validation.
- [ ] PR opened for teammate review.
- [ ] Teammate approval.
- [ ] PR merged into main.

Known limitations:

- Semantic matching is verified using controlled embeddings
  and real pgvector storage, not an approved production model.
- Production semantic reuse remains disabled until the required
  embedding precision threshold is satisfied.
- Semantic pointer expiry may occur independently of Redis eviction.
  Missing or stale references are treated as cache misses.
- Purging Redis entries and PostgreSQL pointers is not an atomic
  cross-storage operation during concurrent writes.
- Background pointer cleanup scheduling, production model
  initialization remain future work.
- [Offline threshold tuning](semantic_cache_tuning.md) now supports DEV selection,
  fixed TEST evaluation and score replay. Production semantic reuse stays disabled.

### Week 4 Day 5 — Person A: Intelligent routing rules

- [x] Implement deterministic routed alias and cheap/strong groups.
- [x] Add validated YAML policy, client override and operator switches.
- [x] Integrate response headers, usage-log fields and tier-aware cache identities.
- [x] Add offline CLI and regression tests.
- [x] Tune rules on bundled 40 synthetic prompts: 19 cheap, 21 strong.
- [x] Offline regression: 1,891 passed, 49 database-dependent tests skipped.
- [x] Python compilation and Pyflakes checks passed.
- [ ] Complete PostgreSQL/pgvector-backed regression suite on the local test stack.
- [ ] Verify fake-provider live routing, streaming, cache, and usage rows.
- [ ] Record actual provider comparison or explicitly note that it was not run.
- [ ] Complete integration with latest main and teammate review.

### Week 4 Day 5 — Person A: Intelligent routing rules

Verification recorded on 2026-12-30.

- [x] Implemented deterministic `auto` model routing.
- [x] Implemented cheap and strong routing tiers.
- [x] Added validated YAML routing policy.
- [x] Added ordered rule matching and request feature extraction.
- [x] Added configurable client routing overrides.
- [x] Added routing enablement and override settings.
- [x] Preserved existing provider retry and fallback behavior.
- [x] Integrated routing response headers.
- [x] Added route_tier and route_rule usage-log fields.
- [x] Implemented idempotent PostgreSQL schema upgrades.
- [x] Preserved originally requested model identity.
- [x] Preserved direct-model routing behavior.
- [x] Implemented tier-aware exact and semantic cache identities.
- [x] Preserved authentication, rate limiting and budget enforcement.
- [x] Kept production semantic-cache reuse disabled.
- [x] Added offline routing evaluation CLI.
- [x] Added a 40-prompt synthetic routing dataset.
- [x] Initial distribution: 28 cheap, 12 strong.
- [x] Refined distribution: 19 cheap, 21 strong.
- [x] Python compilation, Pyflakes and dependency checks passed.
- [x] Focused regression: 360 passed in 91.65 seconds.
- [x] Real PostgreSQL routing schema migration test passed.
- [x] Combined PostgreSQL/pgvector suite: 133 passed.
- [x] Canonical held-out dataset integrity preserved.
- [x] Embedding and evaluation regression: 243 passed.
- [x] Full regression: 1,940 passed, 0 failed,
      0 skipped in 270.37 seconds.
- [x] Three existing dependency deprecation warnings documented.
- [x] Docker test-stage build passed.
- [x] Gateway and fake-provider Docker builds passed.
- [x] PostgreSQL, Redis and fake-provider health verified.
- [x] Fake-only preflight passed for both routing groups.
- [x] Automatic cheap and strong routing verified.
- [x] Forced cheap and strong overrides verified.
- [x] Invalid routing override rejected with HTTP 400.
- [x] Direct-model routing bypass verified.
- [x] Streaming routing headers verified.
- [x] Tier-aware cache sequence: MISS, MISS, HIT, HIT.
- [x] Both cache hits incurred zero cost.
- [x] Exactly eight fake-provider calls recorded.
- [x] PostgreSQL usage logging verified.
- [x] Recorded 10 successful requests and one rejected request.
- [x] Recorded four cheap, five strong and one direct request.
- [x] Streaming usage settlement verified.
- [x] Temporary test API key revoked.
- [x] Latest main integrated at the time of verification.
- [ ] Final staged changes review.
- [ ] PR opened and teammate approval obtained.
- [ ] PR merged into main.

#### Simulated cost comparison

| Tier | Provider | Model | Cost (USD) |
|---|---|---|---:|
| Cheap | Groq | openai/gpt-oss-20b | 0.0000029900 |
| Strong | Gemini | gemini-3.6-flash | 0.0000240000 |

- Simulated cost reduction: 87.54%.
- Both comparable requests recorded 12 total tokens.
- Both cache hits recorded zero cost.
- Streaming usage settled at $0.0000322500.

#### Known limitations

- Routing uses deterministic English-language heuristics,
  not a trained complexity classifier.
- The 40-prompt tuning dataset is synthetic and does not
  establish independent routing accuracy.
- Fake-provider tests validate configured pricing and
  accounting, not actual provider charges or answer quality.
- Tier selection does not guarantee the serving provider
  because fallback routing remains available.
- Production semantic-cache reuse remains disabled.