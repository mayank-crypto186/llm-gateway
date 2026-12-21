# Review guide: Person A's Week 3 modules (for Person B)

- Author: Person A
- Review baseline: `ff0ea1b` on main (2026-12-21)
- Scope: token accounting, pricing, PostgreSQL usage logging, admin API and load-testing integration, including the shared changes from both Day 5 PRs.

## Where to look

| Area | Files |
|---|---|
| Token counting and provider usage translation | `app/tokens.py`, `app/schemas.py`, `app/providers/gemini.py`, `app/providers/groq.py` |
| Prices and cost | `app/pricing.py`, `app/model_prices.yaml`, `app/model_routes.yaml` |
| Usage logging (usage_logs) | `app/usage_log.py`, hooks in `app/main.py` and `app/streaming.py` |
| Budget/accounting integration | `app/budget.py`, `app/budget_deps.py` |
| Admin API | `app/admin.py`, `app/admin_store.py`, `app/auth.py`, `app/security.py` |
| Load tests and safety | `loadtests/locustfile.py`, `loadtests/limiter_oracle.py`, `loadtests/locust_support.py`, `loadtests/quota.py`, `loadtests/bounds.py`, `loadtests/verify_limiter.py`, `loadtests/run_limiter_checks.sh`, `loadtests/README.md`, `app/loadtest_safety.py` |
| Token/pricing/usage tests | `tests/test_tokens.py`, `tests/test_pricing.py`, `tests/test_usage_log.py`, `tests/test_usage_stream.py`, `tests/test_e2e.py`, `tests/test_day3_combined_accounting.py`, `tests/test_day3_review_regressions.py` |
| Admin and database tests | `tests/test_admin.py`, `tests/test_admin_store.py`, `tests/test_admin_db.py` |
| Limiter/load-test integration tests | `tests/test_loadtest_oracle.py`, `tests/test_loadtest_tools.py`, `tests/test_limiter_races.py`, `tests/test_loadtest_safety.py`, the limiter and budget HTTP tests |
| Configuration and contracts | `app/config.py`, `.env.example`, `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `docker-compose.fake.yml`, `docs/contracts.md`, `docs/decisions.md` |

## Run it

Use an authorized, isolated local development environment, with dummy provider credentials. Never share API keys, admin tokens, database passwords or .env contents in chat, screenshots or Git.

### 1. Regression checks (Windows Git Bash)

From a clean working tree:

```bash
git checkout main
git pull --ff-only origin main
git rev-parse --short HEAD

source .venv/Scripts/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m compileall -q app tests loadtests
python -m pytest -q -rs
git diff --check
```

Create .venv with `python -m venv .venv` first if it does not exist. Use the ordinary project Python environment for application tests. Pyflakes may be run separately if installed.

For the complete database regression, configure TEST_DATABASE_URL privately for the local test PostgreSQL instance; URL-encode credentials as necessary and do not print the connection string. Run `python -m pytest tests/test_admin_db.py -v`. Without TEST_DATABASE_URL this optional integration test is skipped, not passed.

### 2. Start the fake stack and verify the API

Set up the ignored .env as described in the project README. Use a private random ADMIN_TOKEN of at least 32 characters and dummy provider credentials. Stop any conflicting local stack first; fixed container names and published ports can conflict between checkouts. Do not delete database volumes merely to resolve a conflict.

```bash
git check-ignore .env

docker compose -f docker-compose.yml -f docker-compose.fake.yml config --quiet
docker compose -f docker-compose.yml -f docker-compose.fake.yml up -d --build

curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/ready

read -rsp "Enter admin token: " ADMIN_TOKEN
echo
export ADMIN_TOKEN

curl -fsS "http://127.0.0.1:8000/admin/keys?limit=1" \
  -H "Authorization: Bearer $ADMIN_TOKEN"

curl -fsS "http://127.0.0.1:8000/admin/loadtest/preflight?model=gemini-3.6-flash" \
  -H "Authorization: Bearer $ADMIN_TOKEN"
```

Require a successful fake-only preflight with fake_only=true and protocol=fake-only-v1. Follow the admin API commands in README.md to create a uniquely named temporary key, store it privately in an environment variable, and check /v1/models. Use the header X-Gateway-Loadtest: fake-only-v1 on test chat requests, inspect the key's usage using GET /admin/keys/{id}, revoke it, and confirm that the next authenticated request returns 401. Do not continue provider-facing tests if preflight fails. The fake provider is trusted local test infrastructure.

### 3. Focused tests and Docker integration

```bash
python -m pytest -q \
  tests/test_tokens.py tests/test_pricing.py \
  tests/test_usage_log.py tests/test_usage_stream.py \
  tests/test_admin.py tests/test_admin_store.py \
  tests/test_day3_combined_accounting.py tests/test_day3_review_regressions.py \
  tests/test_loadtest_oracle.py tests/test_loadtest_tools.py \
  tests/test_limiter_races.py tests/test_loadtest_safety.py

docker build --target test -t llm-gateway-week3-review .

docker run --rm --entrypoint python llm-gateway-week3-review \
  -m pytest -p no:cacheprovider -q \
  tests/test_loadtest_oracle.py tests/test_loadtest_safety.py \
  tests/test_loadtest_tools.py tests/test_limiter_races.py
```

Check that the test target includes the required load-test helper modules and that they are not copied into the runtime target.

### 4. Locust integration

Read loadtests/README.md first. Only target authorized loopback gateways configured for the local fake provider; every target must pass preflight before key creation. Use a separate Locust environment:

```bash
deactivate
# Create this environment first if it does not exist:
# python -m venv .venv-loadtest
source .venv-loadtest/Scripts/activate
python -m pip install -r loadtests/requirements.txt
python -m locust --version

export LOAD_MODEL=gemini-3.6-flash
unset LOAD_HOSTS LOAD_HEAVY_RPM

mkdir -p loadtests/results
set -o pipefail

bash loadtests/run_limiter_checks.sh http://127.0.0.1:8000 \
  2>&1 | tee loadtests/results/week3-person-b-review.txt

echo "Runner exit code: $?"
```

Use the separate two-instance instructions in loadtests/README.md for shared Redis verification. Both instances must use the same isolated PostgreSQL and Redis databases and fake provider. A native second gateway uses the ordinary .venv, not .venv-loadtest. Confirm all test-key revocations, treat a nonzero runner exit code as failure, and avoid committing generated result files or environments.

## What to check

- **Token counts:** Validate complete, coherent provider usage rather than treating any usage object as authoritative. Explicit prompt and completion counts are required in the normalized usage; preserve individual zero counts if the sum is positive. Missing or unsuitable normalized usage falls back to an estimate, while malformed provider responses may produce a provider error. Gemini normalizes usable usageMetadata, including tool/thinking token information when supplied. Streaming retains the latest valid breakdown for settlement when available. Non-streaming X-Gateway-Usage-Source and usage_logs.usage_source must identify provider versus estimated accounting.
- **Prices:** Read the configured USD-per-million-token price table and its as_of/source metadata. Independently verify current provider prices against official sources before release; this review did not revalidate external price pages. Cached-input prices and effective-dated schedules are supported. An unknown price yields NULL cost, not a false zero; a genuine zero cost remains zero. The actual serving provider/model determines cost after fallback, not the requested alias. Use Decimal, and check rounding and token breakdown validation.
- **Usage logging:** The design attempts one usage record per chat request that reaches the instrumented handler, covering provider errors, completed streams, partial failures and disconnects. Request IDs, key IDs, model/provider, status, counts, cost and latency are stored, not prompt/response bodies. The queue is asynchronous and bounded; graceful shutdown attempts a flush before database closure. Logging failures should not replace successful provider responses. Do not interpret this as guaranteed exactly-once durable delivery.
- **Budget integration:** The same calculated cost feeds Redis settlement and queued PostgreSQL usage independently. Unknown pricing skips Redis spend. Check that partial streaming outcomes are accounted for and that cancellation cleanup is shielded. Stream settlement has a two-second deadline after upstream closure; upstream cleanup itself may take longer. Ambiguous writes are not replayed.
- **Admin API:** Disabled for a missing or shorter-than-32-character token (404); wrong/missing credentials when enabled return 401. Authentication compares the bearer token in constant time. The raw generated key is returned only on creation; database stores the key hash, and subsequent responses must not expose raw keys/hashes. Revocation takes effect on the next authentication, repeated revoke is safe, unknown IDs give 404, and IDs are compared as text. Validate pagination, filtering, usage aggregates and budget precision (four decimal places for the configured limit fields, not the ten decimal places used for usage costs).
- **Load tests:** The default expected admission bound is capacity + refill_rate * elapsed_seconds + measurement slack, with capacity equal to key RPM and refill rate RPM/60. Validate the full run, completion prefixes and wholly-contained short windows; the oracle should reject racy over-admission, inconsistent quota headers, unexpected statuses and false 429s for paced keys. Retry-After, limit, remaining and reset must be consistent. Delayed responses can conceal admissions, so client observations cannot prove the absence of every race.
- **Load-test safety and cleanup:** Only verified loopback hosts, no redirects or remote overrides, fake-only adapter configuration and dummy credentials. Verify all hosts before creating keys. Marked test requests are refused outside the allowed fake-only path. Revocation must confirm HTTP success, matching ID and literal revoked=true; failure must fail the run. Exceptional cleanup is best effort if the process or database is unavailable.

## Try to break

These are suggested review probes, not additional tests that I claim were all run on Day 6. Use only disposable isolated local test resources, and restore any changed state.

- Create keys with blank/control-character/overlong names, unknown fields, negative or overflowing limits, and excessive monetary precision. Try valid boundary values, list pagination/filtering, unknown IDs and repeat revocation.
- Check wrong, missing and short admin tokens and the disabled-admin response. Restore the private configuration afterwards.
- Compare PostgreSQL usage with the same request IDs and known fake-provider costs. Inspect the behaviour of a gracefully stopped application with queued records. Contrast this with abrupt process termination, which may lose records; do not assume that a row will survive a crash.
- Temporarily make the usage writer's database/table unavailable in a disposable database and verify that successful fake-provider responses are preserved. Restore the table or discard only the disposable database after the check.
- Inspect completed, intentionally interrupted and client-disconnected streams. Check that the final observed usage record and Redis counters are consistent where settlement succeeds; test missing/inconsistent usage, individual zero counts, and the configured stream-text buffer limit.
- Use mocked provider responses or a disposable fake-only routing/pricing configuration with an unpriced model. Check NULL cost and absence of a spend increment. Do not confuse an unknown model rejected before provider execution with a valid but unpriced model.
- Run the local oracle tests with synthetic delayed responses and intentionally incorrect admission bounds. Optionally run a fake-only Locust scenario with a deliberately incorrect integral LIMITER_BURST_FACTOR; use a fresh test key and confirm cleanup. The wrong expectation should be detected when traffic exercises the affected bound, not treated as evidence of a real server defect.

## Known limitations (so you don't have to find them)

- **Token estimates:** tiktoken's configured encoding and the UTF-8 byte heuristic are approximations across providers. Non-text content is not included in text-based estimation; hidden thinking tokens may be missed. Encoder loading is background work and requests can use the heuristic until it is ready. Large streaming completions switch to a bounded-memory byte-based estimate for the full stream.
- **Streaming usage:** Gemini retains usable usageMetadata and attaches the latest valid breakdown to its finish chunk in the reviewed adapter; missing or unforwarded usage can cause estimation, particularly on interrupted streams. The Groq adapter does not explicitly request stream_options/include_usage in the reviewed source; it can use valid usage if actually received, otherwise estimates. Live upstream provider behavior was not verified during Day 6; the fake provider was used instead.
- **Prices:** Configuration models paid-tier text-token rates, including cached input and effective-dated changes, not every possible provider billing feature. The reviewed YAML has scheduled Gemini rates effective 2027-01-01 for gemini-3.6-flash and gemini-3.8-flash, and a source entry for openai/gpt-oss-20b. Recheck these against provider documentation before release; the old llama-3.1-8b-instant example is not part of this reviewed price table. Do not describe the fake-provider cost as a real charge.
- **Usage logging:** An in-memory queue (default flush interval one second) is best effort. Full queues can drop records, persistent database errors can lose batches, and abrupt crashes can lose pending rows. There is no verified retention policy in the reviewed implementation; key_id is TEXT without a foreign key. Authentication, quota rejection and other requests rejected before entering the instrumented handler generally do not produce usage rows. Graceful shutdown is bounded, not a durable-delivery guarantee.
- **Budget accounting:** No atomic admission reservation; simultaneous checks can overshoot a monetary limit. Redis connectivity failures can allow traffic under the default fail-open policy, and unconfirmed settlement may result in undercounting. Redis/PostgreSQL accounting is not a distributed transaction with durable deduplication. The two-second stream settlement deadline is not a bound for the whole upstream close sequence.
- **Admin API:** No dedicated failed-admin-login rate limiter is present in the reviewed implementation. Restrict admin access at the local network/proxy in deployment and use a strong random token. Key settings are not editable through the current endpoints; offset pagination may shift with concurrent inserts; rotating a configured admin token requires reloading/restarting the process.
- **Load tests:** One local generator shares machine resources with the gateway. Admission windows use client observations and a tolerance; they are correctness checks, not throughput benchmarks or proof of race freedom. Usage counts are diagnostics and can differ slightly from client-observed admissions. Cleanup is verified while the server/database respond, but an abrupt process kill or outage can prevent revocation. Strict monetary budget concurrency is not the Locust oracle's purpose.
- **Deployment:** Default review-stack app, PostgreSQL and Redis ports were published on all host interfaces; the fake provider's port was bound to loopback. Use isolated development infrastructure and tighten network access before production.

## Validation baseline for the reviewer

| Check | Observed result |
|---|---|
| Day 6 full regression at ff0ea1b | 1,209 passed, 1 skipped, 3 warnings |
| Earlier PR #39 regression with TEST_DATABASE_URL | 1,210 passed, 0 skipped, 3 warnings |
| Earlier integrated Day 5 focused tests | 202 passed in Docker (and previously locally) |
| Day 6 Locust | Seven scenarios passed; 51,642 sent, 930 admitted, 50,712 rate-limited |
| Diagnostic usage-count differences | Two burst scenarios each had one extra PostgreSQL row; both within tolerance; exact cause unknown |
| Sequential daily budget | 16 admitted before 402; USD 0.000312 settled at a USD 0.0003 cap |
| Concurrent daily budget | 54 admitted / 46 rejected; USD 0.001053 settled at a USD 0.0004 cap |
| Clean-clone smoke | Independent volumes; health, readiness, admin, preflight, models, fake chat, usage and revocation passed |
| Cleanup | All 8 Day 6 manual keys and all 108 cumulative Locust keys revoked in the review database; separate smoke key revoked |

Current review results establish behavior under local fake-provider workloads. The teammate review, final release validation and agreement on documented limitations are still required before tagging v0.3.
