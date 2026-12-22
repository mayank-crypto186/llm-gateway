> **Historical archive.** These Day 3 installation notes and results describe an earlier revision. For current setup and verification, see [README.md](README.md) and the [weekly tracker](docs/WEEKLY_TRACKER.md).

# Week 3 Day 3 — Person A review corrections

Base: the seven Python files provided from the merged Person A branch (797 passing tests before changes). Only the six changed application files and two new regression test modules are included. The merged app/main.py is unchanged.

## Installation

Use the existing person-a/week3-day3-usage-logging branch. Verify the working tree first. Copy each file under app/ to the matching path in the project, and add the two new files under tests/; do not remove existing files or replace the app/ or tests/ directories wholesale.

## What changed

- app/streaming.py: bounded retained UTF-8 completion text; after overflow, the buffer is cleared and full-stream byte count continues. Default cap 1 MiB. A metadata-only Gemini event is kept internal. Existing guarded stream cleanup and one-shot hook remain intact. Unstarted responses account for the prefetched chunk as partial usage.
- app/config.py: positive queue size, batch size, finite positive flush interval, and positive USAGE_LOG_STREAM_BUFFER_BYTES (default 1048576). Other defaults unchanged.
- app/tokens.py: full-byte estimate only for overflowing streams; provider usage wins, otherwise existing tokenizer/heuristic.
- app/schemas.py: strict nonnegative integer prompt/completion/total token counts. Missing totals retain the existing provider normalization path; no new total-equality invariant is assumed.
- app/usage_log.py: constructor guardrails and strict nonnegative PostgreSQL INTEGER-range token record validation. The startup schema adds a named nonnegative check for new tables and an idempotent NOT VALID constraint on old tables under the existing advisory lock. Historical rows are not rewritten or scanned. Streaming usage logs select the full stream byte estimate on buffer overflow. No Redis settlement is added.
- app/providers/gemini.py: malformed stream event/metadata/candidates/content/parts/finish-reason validation before the first role chunk; normalized invalid_stream_data error. Metadata received before or after finish is kept for terminal accounting; metadata-only payloads stay internal.
- tests/test_day3_review_regressions.py: validation, large streams, UTF-8 counts, metadata, disconnect and unstarted cleanup tests.
- tests/test_day3_combined_accounting.py: combined real FastAPI route, fakeredis and real usage writer with asyncpg pool double. Success, fallback, failed database write, budget rejection and successful streaming. These are not real PostgreSQL/Redis server integration tests.

## Documentation

Update the existing sections (avoid duplicate or contradictory copies):

### docs/contracts.md — Streaming usage and delivery guarantees

- Retain at most USAGE_LOG_STREAM_BUFFER_BYTES (default 1,048,576 UTF-8 bytes) of completion text for estimating tokens. Continue incrementing the total UTF-8 byte count throughout the stream. On overflow, discard buffered text; if no usable provider usage is reported, estimate completion tokens as ceil(total UTF-8 bytes / 4). Provider usage always takes precedence. No truncation is applied to the client-visible output.
- Preserve streaming usage metadata, including a separate metadata-only Gemini event after finish. Malformed stream data is normalized to invalid_stream_data (502 JSON before the first client-visible chunk, SSE error without DONE after streaming starts).
- For an unstarted downstream response, close the prefetched upstream stream and settle at most one disconnected usage record; the prefetched provider chunk is included when known. Partial estimates are not authoritative charges.
- Configuration rejects nonpositive usage log queue/batch/buffer sizes and nonpositive or non-finite flush intervals. The writer also validates its constructor bounds.
- Usage schema and record boundaries reject negative/non-integer counts. Record token fields must fit PostgreSQL INTEGER. New tables enforce usage_logs_tokens_nonnegative; existing tables receive the same named CHECK NOT VALID under the startup advisory lock, preventing new invalid records without rewriting legacy rows. Existing invalid rows must be audited before optional constraint validation.
- Keep the independent Redis non-streaming cost settlement and PostgreSQL analytics paths. Budget rejections do not create usage records in the current implementation. Streaming still checks recorded Redis balances, but does not settle streaming cost into Redis.

### docs/decisions.md — Review corrections

Record the decisions above, emphasizing bounded retained text, deterministic byte fallback, strict token validation, backward-compatible schema upgrade and combined test coverage. Do not replace prior Day 3 implementation history. Record actual pytest and Docker results once run.

### docs/WEEKLY_TRACKER.md — Review corrections

- [ ] Bounded stream accounting and large-stream regression
- [ ] Positive usage configuration and writer validation
- [ ] Usage schema/record and PostgreSQL token guards
- [ ] Combined budget and usage logging tests
- [ ] Gemini metadata-only, malformed data and stream lifecycle tests
- [ ] Full local regression suite and Docker verification
- [ ] Final peer review

## Verification

Run from the project root with the project's virtual environment:

    python -m pytest tests/test_day3_review_regressions.py tests/test_day3_combined_accounting.py -v
    python -m pytest tests/test_usage_log.py tests/test_usage_stream.py tests/test_budget_http.py -v
    python -m pytest tests/test_gemini.py tests/test_streaming.py -v
    python -m compileall -q app tests
    python -m pyflakes app tests
    python -m pytest -q
    git diff --check
    git status --short

If old test fixtures intentionally use flush_interval=0, update them to a small positive interval rather than removing behaviour assertions. If prior tests create negative Usage or UsageRecord instances to assert pricing or persistence behaviour, move the invalid schema/record case to a validation assertion and keep direct pricing-invalid-input tests using TokenUsage or database failure doubles.

After rebuilding the local Docker app, inspect the existing usage_logs table and constraint:

    docker compose exec postgres psql -U gateway -d gateway -P pager=off -c "SELECT conname, convalidated, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'usage_logs'::regclass AND conname = 'usage_logs_tokens_nonnegative';"

An existing table may have convalidated=false, which still enforces the check for new/updated rows. Audit old data without changing it:

    docker compose exec postgres psql -U gateway -d gateway -P pager=off -c "SELECT COUNT(*) AS invalid_legacy_rows FROM usage_logs WHERE prompt_tokens < 0 OR completion_tokens < 0 OR total_tokens < 0;"

Do not automatically delete, rewrite or validate historical data during this review. If a validation migration is desired, coordinate it after auditing the table.

Use the fake provider for the same Docker combined accounting smoke test previously verified (HTTP header, PostgreSQL cost and Redis counters), plus a successful stream and a rejected budget stream.

## Validation status

All eight Python files were compiled in the scratch workspace. Settings validation, strict Usage schema and full-byte token estimation were independently smoke-tested with the available Python dependencies. The full project source and local Redis/PostgreSQL test dependencies are not present in the scratch workspace, so the complete pytest suite and database runtime checks must be run in the user's repository. Test counts should be reported from actual local results, not inferred from this packet.
