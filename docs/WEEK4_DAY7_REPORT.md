# Week 4 Day 7 release readiness

Reviewed on 2027-01-02 against `43f1d3a` (through PR #54).
**Infrastructure validation pending.** Semantic reuse remains disabled.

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

| Customer | Prompt | HTTP | X-Gateway-Cache | Provider slot | Logged USD |
| --- | --- | --- | --- | --- | --- |
| A | How do I reset my password? | 200 | MISS | 1 | 0.0000080000 |
| A | How do I reset my password? | 200 | HIT | none | 0 |
| A | How do I reset my passcode? | 200 | MISS | 2 | 0.0000080000 |
| B | How do I reset my password? | 200 | MISS | 1 | 0.0000080000 |

The hit reported `X-Gateway-Cache-Match: exact`. Four usage records
matched customer IDs, cache flags and response costs. A separate offline
check mapped `UsageRecord.as_row()` to the `INSERT_SQL` columns and found
four distinct request IDs, all with status `ok`. The recording logger
does not verify PostgreSQL persistence.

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
clone run was green. Keep the timing limits unchanged pending investigation.

## Database and Compose

The clean local clone had no `.env`. A temporary Compose override rendered
with project `gwday7-9bdc2b71d64e`, internal networking, no published ports,
project-scoped volumes and synthetic provider endpoints. Docker Desktop
reported running but the Linux engine returned HTTP 500 on version and
inventory checks. No containers started. Compose rendering alone does
not verify startup, network isolation or migrations.

Before release, run on a fresh isolated pgvector PostgreSQL 16 database:

1. Verify `db/init.sql` creates the API key table and pgcrypto on first boot.
   Check migration 002 twice and confirm the monthly column is NUMERIC(12,4).
2. Apply migration 003 twice in separate transactions and check vector(384).
   Keep optional 003b inactive. The offline SQL/schema parity test passed.
3. Verify gateway startup prepares `usage_logs` with route columns. Repeat the
   four requests and correlate request IDs with persisted key IDs, cache flags
   and costs after the async writer flushes.
4. Run the skipped admin and routing PostgreSQL cases and 47 pgvector cases
   against their dedicated disposable targets.
