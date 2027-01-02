# Week 4 Day 7 release readiness

**Full-stack clean-clone verification passed** on 2027-01-02 at
`e63ef7a55ee22c21616a8bc3c1e4ff0b041886e4` (PR #55, based on `43f1d3a`).
Semantic reuse remains disabled. The [Compose run](#clean-clone-compose-verification)
used fresh storage and explicit migrations.

## Integration audit

| Area | Evidence and limits |
| --- | --- |
| Embeddings, evaluation and tuning (#44, #47, #52) | The [hashing run](semantic_cache_tuning.md#day-7-offline-check) failed DEV qualification at 66.67% maximum precision. No TEST sweep or production model selection. |
| Exact cache and rules (#45, #48) | Authentication, rate limiting and budget checks precede lookup. Streaming dispatch precedes lookup. The demo below checks customer separation, response headers and free hits. |
| Experimental storage and hook (#46, #49) | Startup leaves the semantic backend detached. Corrected README purge scope to include pointer cleanup when a test backend is attached. |
| Routing and pooling (#53, #54) | The suite covers tier separation and fallback exclusions. The demo uses a direct model to isolate rotation from routing. |

## Reproduce the in-process demo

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

## Earlier database-backed regression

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

## Clean-clone Compose verification

The final run used a fresh GitHub clone without a local `.env`, Docker Engine
27.4.0 and Compose 2.31.0. Project `w4d7-0a5f6851a4` combined
`docker-compose.yml` and `docker-compose.fake.yml` with a temporary override.
It removed fixed container names and host ports, used synthetic credentials
and sent both adapters to the fake provider. The internal network
`w4d7-0a5f6851a4_default` and volumes `w4d7-0a5f6851a4_pgdata` and
`w4d7-0a5f6851a4_redisdata` were newly created. No existing volume was used.

### Deployment order and schema

1. Start PostgreSQL, Redis and the fake provider. The base Compose file
   mounts only `db/init.sql` for first boot on an empty data directory.
   **Compose does not automatically run the numbered migrations.** The
   override used `pgvector/pgvector:pg16` in place of `postgres:16-alpine`
   to supply the extension required by 003. PostgreSQL 16.16 reported
   pgcrypto 1.3 and an empty `api_keys` table. Redis returned `PONG` and
   `DBSIZE` returned 0.
2. Run the migrations from the clone in PowerShell. Here `$pg.Id` was the
   inspected container ID after checking project labels and volume ownership.
   Each file ran in its own transaction with error stopping.

   ```powershell
   foreach ($file in '002_monthly_budget.sql', '003_semantic_cache.sql') {
       Get-Content -Raw -Encoding UTF8 "db/migrations/$file" |
           docker exec -i $pg.Id psql -X -v ON_ERROR_STOP=1 -1 -U day7 -d day7 -At -f -
       if ($LASTEXITCODE) { throw "Migration failed: $file" }
   }
   ```

   Migration 002 completed with an existing-column notice because initialization
   already created `monthly_budget_usd`. The catalog confirmed `NUMERIC(12,4)`.
   Migration 003 installed pgvector 1.0.0 and created `semantic_cache`.
   Catalog checks confirmed `embedding vector(384)`, `semantic_cache_pkey`,
   `idx_semantic_cache_identity` (unique namespace, scope and prompt hash),
   `idx_semantic_cache_lookup` and `idx_semantic_cache_expiry`.
   Optional `003b_semantic_cache_hnsw.sql` was **not applied**.
3. Start the gateway with Compose and wait for health checks. Docker reported
   `w4d7-0a5f6851a4-app-1`, `w4d7-0a5f6851a4-postgres-1`,
   `w4d7-0a5f6851a4-redis-1` and `w4d7-0a5f6851a4-fake-provider-1` healthy.
   PostgreSQL accepted connections and `GET /health` returned HTTP 200
   with `{"status":"ok"}`.

### Live gateway results

Six checks passed against the running stack. Four HTTP 200 requests used
`openai/gpt-oss-20b` at temperature zero. The fake provider recorded the
credential slot and status of each attempt. Costs use the gateway price
table rather than the in-process demo's fixture prices.

| Customer and prompt | X-Gateway-Cache | X-Gateway-Cache-Match | X-Gateway-Cost-USD | X-Gateway-Cache-Ttl | Provider attempts |
| --- | --- | --- | ---: | ---: | --- |
| A, password | MISS | absent | 0.0000028200 | 3600 | Slot 1 HTTP 429, then slot 2 HTTP 200 |
| A, password repeated | HIT | exact | 0.0000000000 | 3600 | None |
| A, passcode | MISS | absent | 0.0000028200 | 3600 | Slot 2 HTTP 200 |
| B, original password prompt | MISS | absent | 0.0000028200 | 3600 | Slot 2 HTTP 200 |

After the asynchronous writer flushed, all four distinct request IDs in
`usage_logs` matched the expected customer, cache flag, cost, status
(`ok`), provider and model. One free exact hit and three misses totaled
USD 0.0000084600. `semantic_cache_enabled=False` was verified, no semantic
response header appeared and the semantic table had zero rows.

### Selected Docker tests

The test image collected 2,372 cases. Only the following selection ran in
`w4d7-0a5f6851a4-tests-1` on the internal network:

```sh
python -B -m pytest -p no:cacheprovider -q --tb=short tests/test_admin_db.py tests/test_routing_db.py tests/test_e2e.py tests/test_retries.py
```

**149 passed, 0 failed, 0 skipped, 3 deprecation warnings in 10.74 s.**
The two database tests used the fresh Compose PostgreSQL service. The E2E
and retry suites used their existing doubles. The six live checks above
were separate. The earlier 2,372 distinct passes include these selected
tests. The full suite was not rerun during Compose verification.

After ownership checks, cleanup removed only this run's five containers,
five image tags, network, two volumes and temporary clone. No matching
project resources remained. The pre-existing database container stayed up.
