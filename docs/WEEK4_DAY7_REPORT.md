# Week 4 Day 7 release readiness

Reviewed on 2027-01-02 against `43f1d3a` (through PR #54).
**PostgreSQL and pgvector verified on the dedicated disposable service.**
Full-stack Compose startup remains unverified. Semantic reuse remains disabled.

## Integration audit

| Area | Evidence and limits |
| --- | --- |
| Embeddings, evaluation and tuning (#44, #47, #52) | The [hashing run](semantic_cache_tuning.md#day-7-offline-check) failed DEV qualification at 66.67% maximum precision. No TEST sweep or production model selection. |
| Exact cache and rules (#45, #48) | Authentication, rate limiting and budget checks precede lookup. Streaming dispatch precedes lookup. The demo below checks customer separation, response headers and free hits. |
| Experimental storage and hook (#46, #49) | Startup leaves the semantic backend detached. Corrected README purge scope to include pointer cleanup when a test backend is attached. |
| Routing and pooling (#53, #54) | The suite covers tier separation and fallback exclusions. The demo uses a direct model to isolate rotation from routing. |

## Reproduce the demo

Run from the repository root with development dependencies:

```powershell
python -B -m pytest -p no:cacheprovider -q -s tests/test_e2e.py::test_exact_cache_rotation_demo
```

The gateway authenticates two synthetic keys against a fake key table.
The Groq adapter calls an in-process fake provider. Slots are observed
on outgoing requests. Prices are fixture prices, not a provider bill.

| Customer | Prompt | HTTP | X-Gateway-Cache | Round-robin slot | Logged USD |
| --- | --- | --- | --- | --- | --- |
| A | How do I reset my password? | 200 | MISS | 1 | 0.0000080000 |
| A | How do I reset my password? | 200 | HIT | none | 0 |
| A | How do I reset my passcode? | 200 | MISS | 2 | 0.0000080000 |
| B | How do I reset my password? | 200 | MISS | 1 | 0.0000080000 |

Both variants observed the same gateway responses. The hit alone reported
`X-Gateway-Cache-Match: exact`. With a fixed cache clock,
`X-Gateway-Cache-Ttl` was 60 on every response. `X-Gateway-Cost-USD`
was 0.0000080000 per miss and 0.0000000000 on the hit.

In the second variant the fake provider returned HTTP 429 with Retry-After
60 on slot 1. The response hook observed (slot 1, 429) then (slot 2, 200)
for the first request, no provider attempt on the hit, and (slot 2, 200)
on each subsequent miss. The pool recorded one throttle on slot 1.
This demonstrates rotation after a synthetic throttle without assuming a
real upstream 429 identifies the scope of a quota.

The default demo uses a recording logger. In a separate database run, we
forwarded those four throttled-case records to the real asynchronous
`UsageLogger`, flushed it with `stop()` and queried `usage_logs` by request
ID. Exactly four distinct rows matched key, provider, model, status, cache
flag and cost. All were `ok`, with one free hit and three paid misses.

## Regression runs

Used `python -B -m pytest -p no:cacheprovider -q -rs` with both database
test URLs unset. The baseline collected before the demo had 2,321 passes,
49 skips and three deprecation warnings (Starlette, websockets and Uvicorn).
The temporary clone used the same virtual environment and identical demo
source. Its first run had 2,321 passes, 49 skips, three warnings and one
failure. The baseline and clone runs overlapped. The gateway returned the
expected HTTP 504, but elapsed time was 1.559 s against a 1.5 s ceiling in
`tests/test_retries.py::test_all_attempts_timing_out_returns_504_quickly`.
That case passed unchanged in isolation. The timer includes gateway setup
and teardown. The cause of the overrun is unconfirmed.

A second full clone run without the concurrent baseline returned 2,321
passes, 49 skips, three warnings and one failure. This time the 504 case
passed but `test_slow_provider_times_out_then_retry_succeeds` took 1.024 s
against 1.0 s. HTTP 200 and two calls were correct. Both timing tests
passed together on a focused rerun (2 passed, 3 warnings). Neither full
clone run was green.

### Follow-up on retry timing

A local timing probe separated client setup, request and context exit.
For the 200 case these measured 490, 348 and <1 ms. For the 504 case
they measured 636, 742 and <1 ms. Setup consumed a substantial part
of the old allowance. These samples cannot identify the precise cause
of the earlier overruns. The tests now measure the entire POST including
retry waits and retain the 1.0/1.5 s limits. They check two and three
upstream calls respectively. Five consecutive paired runs passed (10/10).
Host scheduling can still affect wall-clock assertions.

The updated offline suite passed in 256.71 s (2,323 passed, 49 database
skips, 3 dependency deprecation warnings). The separate database run
covered all 49 skips, for 2,372 distinct passing cases across both runs.
Both demo variants passed. Pyflakes on the changed tests, in-memory
compilation of 119 Python files and Git whitespace checks passed.

## Database and Compose

The clean local clone had no `.env`. A temporary Compose override rendered
with project `gwday7-9bdc2b71d64e`, internal networking, no published ports,
project-scoped volumes and synthetic provider endpoints. The initial engine
HTTP 500 prevented Compose startup. After Docker recovered, only the
authorized existing database container was started. The full Compose stack
was not launched. No existing volume was reset.

### Recovery evidence

- `gateway-week4-day3-semantic-test`, PostgreSQL 16.16, pgvector 1.0.0,
  port 55482. The public schema had no application tables. Running
  `db/init.sql` created pgcrypto 1.3 and the key table. The monthly column
  was already NUMERIC(12,4), so migration 002 was unnecessary.
- Applied missing migration 003 in a transaction. Verified vector(384),
  the primary key, unique namespace/scope/prompt-hash index, scoped
  expiry lookup and expiry index. Optional HNSW migration 003b stayed inactive.
- With both disposable test URLs configured, `python -B -m pytest -p
  no:cacheprovider -q --tb=short tests/test_admin_db.py tests/test_routing_db.py
  tests/test_semantic_cache.py` returned 133 passed, zero skipped and one
  warning. This includes 84 offline cases and all 49 database cases
  (admin round-trip, legacy routing upgrade and 47 pgvector cases).
