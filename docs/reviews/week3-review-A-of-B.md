# Week 3 review: Person A reviewing Person B's modules

- Reviewer: Person A
- Reviewed on: 2026-12-21
- Reviewed commit: `ff0ea1b` (`main`, PR #39)
- Review branch: `person-a/week3-day6-review-swap`
- Scope: Redis token bucket (Lua), rate-limit middleware and headers, budget tracking and enforcement, limiter concurrency fixes, tests and documentation.
- Environment: Windows Git Bash, Python 3.12.5, Locust 2.48.0, Docker fake-provider stack, real Redis and PostgreSQL. All live chat probes used the local fake provider; recorded USD values are calculated costs, not actual provider charges.

## Summary

The per-key limiter behaved correctly within the tested admission bounds, including shared Redis enforcement across two gateway instances, and all seven Day 6 Locust scenarios passed. Budget accounting matched the inspected Redis and PostgreSQL totals, but the concurrent test confirmed that budgets are soft: a USD 0.0004 limit admitted USD 0.001053 of usage before rejection. I consider the implementation suitable for the Week 3 development release v0.3 after the team accepts the documented soft-limit and availability trade-offs and completes the final Day 7 release checks; it is not ready to be described as a strict spending cap or production-hardened service.

## What I ran

| Check | Result |
|---|---|
| `pytest -q` on main | 1,209 passed, 1 skipped, 3 dependency deprecation warnings; 232.51 seconds. The optional real PostgreSQL admin test was skipped because `TEST_DATABASE_URL` was not set. No test failed. |
| Static checks | Python compilation and Pyflakes passed; no conflict markers or TODO/FIXME matches in the inspected app, tests and docs. |
| Clean clone following the README | PASS after correcting a local .env syntax mistake and using the new checkout `llm-gateway-clean-week3` at `ff0ea1b`. Separate Compose project created new PostgreSQL and Redis volumes. All four containers healthy; health/readiness and admin authentication returned 200. Fake-only preflight passed, a key was created, models and chat returned 200, usage was recorded (1 chat, 6 tokens, USD 0.0000195000), revocation succeeded and the next request returned 401. The tracked tree remained clean and .env was ignored. |
| 5 requests allowed, then 429 with Retry-After | PASS. Five HTTP 200 responses followed by three HTTP 429 responses. Remaining quota reached 0; 429 included a whole-second Retry-After of 12 and gateway rate-limit error. A later request returned 200 after refill. |
| Bogus keys create no limiter keys | PASS. Twenty invalid bearer keys returned 401. Comparing the `rl:*` Redis namespace before and after showed no new key names. |
| Redis keys: names, TTL, no raw key or hash in them | PASS for the inspected bucket. `rl:<key UUID>` was a Redis hash with `units=240000` (four tokens), a millisecond timestamp in `ts`, and TTL 112 seconds. The identifier was the database UUID, not the bearer key or key hash. |
| SCRIPT FLUSH: next request still works | PASS. After flushing scripts only in the isolated local Redis instance, a valid chat returned 200 without restarting the gateway. |
| Redis stopped: chat and /ready | PASS for the intended availability policy. With Redis stopped, /ready returned 503; a valid uncapped test key still received a 200 chat response, without fabricated quota headers. Logs showed limiter fail-open and unconfirmed budget settlement. Restarting Redis restored PONG and readiness 200. The stricter budget-outage mode was not manually exercised in this probe. |
| Locust runner (burst, steady, isolation) | PASS; 19,940 requests, 495 admitted, 19,445 rate-limited; runner exit 0. |
| Two gateway instances (LOAD_HOSTS) | PASS for the two-instance burst scenario; 9,818 requests, 78 admitted, 9,740 rate-limited; both targets passed fake-only preflight. |
| Small rate limit (10 RPM heavy key) | PASS for burst, steady and isolation; 21,884 requests, 357 admitted, 21,527 rate-limited; runner exit 0 after correcting the local Python environment. |
| Daily budget: first rejection and spend | With USD 0.0003 daily cap and USD 0.0000195 per chat, requests 1–16 returned 200, requests 17–30 returned 402. PostgreSQL: 16 rows, USD 0.000312; Redis daily/monthly: 3,120,000 units each. Overshoot USD 0.000012 (4%). The 402 identified the daily budget and UTC reset. |
| 100 concurrent requests at a budget of approximately 20 chats | With USD 0.0004 daily cap and up to 50 concurrent workers: 54 HTTP 200 responses, 46 HTTP 402 responses. PostgreSQL: 54 rows, USD 0.001053; Redis daily: 10,530,000 units. Overshoot USD 0.000653 (163.25% above cap, 2.6325 times the cap). The concurrent Redis monthly value was not separately retrieved. |
| Rejected requests: charged or included in usage_logs? | SQL for both budget-test keys contained only the 16 and 54 successful chat rows, with costs matching the admitted requests. No additional charge or usage row for their budget rejections was observed. |
| Streaming and request precedence | An exhausted budget rejected a streaming request with 402 before SSE. A permitted stream completed with [DONE], one streamed usage row, estimated USD 0.0000292500 and matching Redis daily/monthly counters (292,500 units). With a 1 RPM key and zero daily budget, the first chat returned 402 and the next 429, confirming limiter-before-budget order. |
| Monthly budget and unknown model | Zero monthly budget returned 402 with reset 2027-01-01 00:00 UTC. Unknown model returned 404 model_not_found, consumed one rate token and created no spend counters for that key. Revocation then caused 401. |
| Raw keys found in logs | 0 exact matches for six available manual API keys and the available admin token. The original RL_KEY was unavailable at scan time, so its exact-string check was skipped. This is a scoped log check, not proof that all possible secret logging is absent. |
| Test-key cleanup | Original review database: 8/8 Day 6 manual keys revoked; 108/108 cumulative Locust keys revoked (42 new in Day 6); zero active keys in either group. The separate clean-clone smoke key was also revoked and rejected on its next request. |

### Day 6 live concurrency results

These are the new Day 6 runs only, not a repetition of the earlier Day 5 totals.

| Scenario | Sent | Admitted | Rate-limited | Result |
|---|---:|---:|---:|---|
| Single-instance burst | 7,959 | 77 | 7,882 | PASS |
| Single-instance steady | 150 | 150 | 0 | PASS |
| Single-instance isolation | 11,831 | 268 | 11,563 | PASS |
| Two-instance burst | 9,818 | 78 | 9,740 | PASS |
| Small-limit burst (10 RPM) | 8,716 | 13 | 8,703 | PASS |
| Small-limit steady | 150 | 150 | 0 | PASS |
| Small-limit isolation | 13,018 | 194 | 12,824 | PASS |
| **Total** | **51,642** | **930** | **50,712** | **PASS** |

Isolation totals include all paced keys. The steady and isolation scenarios had no false 429s for paced keys. Two heavy-key cross-checks differed by one usage row: 78 PostgreSQL rows versus 77 client-observed admissions in the single-instance burst, and 79 versus 78 in the two-instance burst. Both fell within the diagnostic tolerance; their cause was not established. The client measures request/response intervals, not exact server-side admission times.

## Findings

| # | Severity | Where | Issue / evidence | Suggested fix |
|---|---|---|---|---|
| 1 | High if marketed as a hard cap; documented limitation for Week 3 | `app/budget.py`, `app/budget_deps.py` | Budget admission does not reserve funds. The 100-request concurrent test at USD 0.0004 admitted USD 0.001053, 163.25% above the cap. Sequential requests also crossed the cap by one partial request's cost. | Keep the soft-limit warning prominent. If strict enforcement becomes required, implement atomic reservation, conservative cost estimates and idempotent reconciliation, with crash and concurrency tests. |
| 2 | High for production accounting; known trade-off | Redis outage / spend settlement | An authenticated fake chat succeeded during Redis outage; settlement was unconfirmed and deliberately not retried. Limits may not be enforced and Redis spend may undercount. | Decide the production outage policy; document and test BUDGET_FAIL_OPEN=false for capped keys, alert on settlement failures, and consider durable reconciliation. Do not blindly retry ambiguous writes. |
| 3 | Medium (deployment hardening) | `docker-compose.yml` | Both review stacks published app, PostgreSQL and Redis ports on all host interfaces (including IPv6). The reviewed default Compose configuration does not require a Redis password. No external reachability test was performed. | Bind development-only ports to loopback, or avoid publishing database/Redis ports where unnecessary. Require appropriate Redis authentication, network isolation and proxy restrictions for deployment. |
| 4 | Low (developer ergonomics) | Compose container naming | The original and independent clean-clone projects both used the same explicit gateway-* container names. I stopped the original stack before launching the new project, so no fixed-name collision was deliberately reproduced. Simultaneous checkouts can conflict. | Prefer Compose-generated project-scoped container names or document that the original stack must be stopped. Keep the existing separate-port second-instance procedure. |
| 5 | Low (observability / verification) | Locust PostgreSQL cross-check | Two heavy-key runs each had one extra usage row relative to client-observed admissions. Runs remained within tolerance. | Compare request IDs and server timestamps, establish the cause and retain explicit discrepancy reporting. Treat the counts as diagnostic rather than exact proof. |
| 6 | Low (documentation) | `.env.example`, `app/config.py` | A settings-name comparison found BUDGET_FAIL_OPEN, LOADTEST_FAKE_ONLY, GROQ_BASE_URL, GEMINI_BASE_URL, MODEL_ROUTES_PATH, PRICES_PATH and USAGE_LOG_STREAM_BUFFER_BYTES absent from the example. Some are intentional advanced or fake-overlay settings. | Document the user-facing settings and their defaults where appropriate. Keep the fake-only flag and fake URLs explained in the load-test README; avoid suggesting real credentials for load testing. |

The original candidate that the fake provider is published on all interfaces is not supported: the observed mapping was 127.0.0.1:9000. The candidate that tests are copied into the runtime app image is also not supported by the reviewed multi-stage Dockerfile: test files and helpers are copied in the test stage; runtime derives from base. These are not reported as unresolved defects.

## Module checklist

| Area | Status | Notes |
|---|---|---|
| Lua token bucket | OK in tested scope | Atomic refill/check/consume/update in one Redis script; Redis TIME is the shared time source, with integer-scaled fractional refill, rollback handling, bounded arithmetic and expiration. Script reload and live bucket inspection passed. |
| Rate-limit middleware and headers | OK in tested scope | Authentication precedes limiter consumption. Uses key UUID. Pure ASGI middleware attaches limit/remaining/reset at response start, including SSE/errors, and omits unknown quota headers on connectivity failure. 429 has the expected structured error and Retry-After. Chat and /v1/models are limited; health/readiness/admin are separate. |
| Budget logic | OK for documented soft limits | UTC day/month windows, Decimal money and Redis integer units (10^10 units/USD). Redis counters are the enforcement state; PostgreSQL records usage for inspection/reporting. NULL means unlimited, zero blocks immediately. Unknown pricing is not recorded as zero-dollar spend. |
| Budget enforcement | OK with significant documented limitation | Authentication -> rate limiter -> budget preflight -> handler/provider. The actual serving target's known cost is settled after usage is available, including partial stream accounting. Rejected budget requests produced no charge or usage row in the tested cases. No reservation, so there is no demonstrated strict concurrent overshoot bound. |
| Limiter fixes from load tests | OK in tested scope | Deterministic race tests and admission calculations, quota-header consistency, completion-prefix and short-window checks, fake-provider safety, verified cleanup and shared Redis support are integrated. All seven Day 6 live scenarios passed. |
| Tests | OK with one skipped integration test | Day 6 regression: 1,209 passed, 1 skipped, 3 warnings. The real Redis/PostgreSQL live probes passed in their measured scope. Earlier PR #39 validation also recorded 1,210 passed with the real database test enabled, and 202 focused tests passed in Docker. Deterministic clock and fake Redis race tests complement, but do not replace, live checks. |
| Docs and config | Minor follow-ups | Consult docs/contracts.md, docs/decisions.md and loadtests/README.md for the Redis, budget, API and load-test contracts. Record the soft cap, outage implications and development network restrictions. The clean-clone smoke test worked; audit the advanced settings listed in finding 6. |

## Things done well

- The Redis script makes per-key admission atomic across gateway instances without relying on process-local counters.
- Fractional token refill is preserved using integer units, and quota responses distinguish refill-to-next-token from refill-to-full-bucket.
- Authentication prevents invalid credentials from populating limiter buckets.
- Daily/monthly accounting agrees with the inspected PostgreSQL totals, including the successful streaming case.
- The settlement path does not replay a potentially applied Redis write after an ambiguous failure.
- The verifier combines deterministic concurrency tests with independent live tests, header checks, safety preflight and verified key revocation.
- The fresh-clone smoke test confirms schema initialization, dependencies, routing, usage recording and key lifecycle on an independent database.

## Explaining B's modules back (my own words)

- **Token bucket:** Each API key owns a Redis hash named using its UUID. The hash stores a balance in units and the last refill timestamp in milliseconds. One token equals 60,000 units; a key limited to L RPM earns L units per millisecond. A Lua invocation reads Redis TIME, refills up to capacity, consumes one token if available, saves the state and refreshes the TTL. With the default burst equal to RPM, the bucket starts full. Redis executes the script atomically, so two gateways cannot both consume the same token through interleaved reads and writes. A registered script can be reloaded after NOSCRIPT.
- **Middleware and headers:** The authentication dependency loads a valid non-revoked API key before the limiter dependency sees its database ID. The limiter places a decision in request state, and response-start middleware attaches X-RateLimit-Limit, X-RateLimit-Remaining and X-RateLimit-Reset (seconds until full). If insufficient capacity remains, the client sees HTTP 429 with Retry-After (seconds until a request is payable) and rate_limit_exceeded. The middleware is compatible with SSE.
- **Budgets:** The key's daily/monthly limits come from PostgreSQL. Redis maintains spend under gw:spend:<UUID>:d:<YYYYMMDD> and gw:spend:<UUID>:m:<YYYYMM>. USD calculations use Decimal and exact scaled integer counters; the daily and monthly updates are performed together by the counter script under normal operation. Before dispatch, the gateway checks current spend (the chat route does not reserve estimated cost). It settles a priced request at the actual serving model's cost, using provider usage where valid or an estimate otherwise. A 402 includes the exceeded period, UTC reset and Retry-After. Multiple requests can pass the check before their charges settle, which explains the measured USD 0.001053 spend against a USD 0.0004 cap. This is a soft limit, not a guaranteed upper bound.
- **Failure behaviour:** Connectivity failures intentionally let the limiter fail open; the readiness endpoint reports the Redis dependency as unavailable. Budget checks for nonzero capped keys can be configured to fail closed during an outage; zero limits are handled explicitly and invalid counter state is not silently accepted. Redis authentication/configuration errors are not ordinary connectivity fail-open cases. If a post-provider write cannot be confirmed, the code logs it and avoids replaying an ambiguous operation. This favours availability and avoids accidental double settlement, at the cost of possible undercounting. Redis and PostgreSQL are not one durable accounting transaction.

## Open questions for Person B

- Is the measured degree of soft-cap overshoot acceptable for v0.3, and when would we require atomic reservations?
- Which production outage policy should we choose for capped keys, and how should unconfirmed Redis settlements be reconciled with PostgreSQL?
- Can request-ID correlation explain the two one-row diagnostic discrepancies without weakening our admission checks?
- Should the default development Compose configuration bind all published service ports to loopback and drop fixed container names?
- Which advanced settings should be added to .env.example and which should remain explicitly documented only in the development/test overlay?

## Follow-ups

- [ ] Agree on the soft-budget and outage policy before tagging v0.3.
- [ ] Confirm the optional PostgreSQL regression is enabled in the final release validation; no skipped test should be reported as passed.
- [ ] Consider strict reservations, idempotent settlement and reconciliation as future accounting improvements.
- [ ] Investigate the usage-count discrepancies and review sensitive exception logging and full SSE cleanup latency.
- [ ] Restrict development port exposure and document Compose project/port separation.
- [ ] Update configuration documentation for relevant advanced settings.
- [ ] Run final Day 7 release checks, update release documentation/API metadata as needed, record the joint demo and coordinate the v0.3 tag with Person B.

No feature-code changes are proposed in this review-swap document.
