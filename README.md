# LLM Gateway

A multi-provider LLM gateway built with FastAPI. It provides an OpenAI-compatible API for accessing Groq and Gemini models, with reliable routing, request quotas and usage-based cost tracking.

See the [v0.3 release notes](docs/releases/v0.3.md) and the
[implementation contracts](docs/contracts.md). This is a development release,
not a production-hardened billing service.

## Features

- [x] OpenAI-compatible chat completions endpoint
- [x] Streaming chat responses
- [x] API-key authentication
- [x] Model listing endpoint
- [x] Groq and Gemini provider integrations
- [x] PostgreSQL-backed API key management
- [x] Docker Compose setup
- [x] Retries, ordered model fallback, provider health and circuit breakers
- [x] Redis-backed per-key token-bucket rate limiting
- [x] HTTP 429 responses and rate-limit headers
- [x] Daily/monthly soft budgets with HTTP 402 and reset headers
- [x] Provider-reported token accounting, estimated fallback and model pricing
- [x] Asynchronous PostgreSQL usage records for chat requests, including streaming
- [x] Admin API for key creation, listing, inspection and revocation
- [x] Fake-provider testing and concurrency/load-test tools
- [x] Single-instance and multi-instance load verification
- [x] Live rate-limit, budget and accounting acceptance verification
- [x] Automated test suite
- [x] Redis-backed exact-match response caching for deterministic requests
- [x] Per-request cache controls, TTL overrides and freshness rules
- [x] Admin-only exact-match cache invalidation

## Prerequisites

- Docker Desktop with Docker Compose and BuildKit enabled
- Python 3.12 for local development and the examples that call Python
- Git Bash (Windows) or a compatible Bash shell for shell-script examples
- A Groq API key and/or Gemini API key only for real provider requests; no
  real provider keys are required for the fake-provider workflow

## Setup

Clone the repository:

```bash
git clone https://github.com/mayank-crypto186/llm-gateway.git
cd llm-gateway
```

Create a local environment file if one does not already exist:

```bash
[ -f .env ] || cp .env.example .env
git check-ignore .env
```

PowerShell equivalent: `if (-not (Test-Path .env)) { Copy-Item .env.example .env }`.

Set a private PostgreSQL password in `.env` and keep `DATABASE_URL` consistent
with the local user, password and database. Compose supplies the container-local
database and Redis URLs automatically. The sample password is for development
only. Existing PostgreSQL volumes require the applicable migrations before
starting the new application; see [Upgrade notes](docs/releases/v0.3.md#upgrade-notes).

For local testing without real credentials, skip to [Fake providers](#fake-providers).
For live requests, add your provider API key(s) to `.env`:

```env
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
```

Keep your API keys private. Do not commit `.env`.

Build and start the services:

```bash
docker compose up -d --build
docker compose ps
```

The API is available at `http://localhost:8000`. Check
`GET /health` and `GET /ready` before sending requests.

The default Compose stack publishes app, PostgreSQL and Redis ports on host
interfaces. Run it only on an isolated, trusted development machine. Production
requires appropriate network restrictions, authentication, TLS and restricted
admin access; the default development stack is not intended for public exposure.

### Fake providers

Use a fresh local setup with ports 8000, 9000, 5432 and 6379 free. The two modes share
container names and volumes. Check for existing services first and avoid running
`up` against a stack you need to preserve. Leave provider keys blank in `.env`.

```bash
docker ps -a
docker compose -f docker-compose.yml -f docker-compose.fake.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.fake.yml ps
curl http://127.0.0.1:9000/health
curl http://127.0.0.1:8000/ready
```

The override sets `LOADTEST_FAKE_ONLY=true` and routes both adapters to
the local fake provider using dummy keys. It disables upstream environment proxies
and redirects. Use both `-f` arguments whenever starting fake mode. Starting with
the base file alone selects the live provider configuration. Stop another
checkout's stack first because container names are fixed.

For fake-only chat and load tests, configure the Admin API below, verify
`/admin/loadtest/preflight` and include `X-Gateway-Loadtest: fake-only-v1` on
chat requests. Do not proceed if the preflight is unsuccessful. Inspect fake
call counts at `GET http://127.0.0.1:9000/_control`. The
[fake-provider guide](tools/fake_provider/README.md) describes failure injection.

## API Key Management

Create an API key:

```bash
docker compose exec app python -m scripts.manage_keys create --name demo
```

The raw key is displayed only once. Save it securely.

List API keys:

```bash
docker compose exec app python -m scripts.manage_keys list
```

Revoke a key:

```bash
docker compose exec app python -m scripts.manage_keys revoke --id YOUR_KEY_ID
```

Use the generated key as a Bearer token when calling protected endpoints.

### Admin API (Week 3)

Set a private random `ADMIN_TOKEN` of at least 32 characters in your ignored
`.env` file before starting the gateway. For example, generate a value in your
private terminal with `python -c "import secrets; print(secrets.token_urlsafe(32))"`
and put it on the `ADMIN_TOKEN=` line (not the command itself). Restart/recreate
the application after changing the token. The Admin API is disabled when the
token is missing or too short. Do not expose these routes publicly.

In a private Bash terminal, enter the same token without echoing it:

```bash
read -rsp "Admin token: " ADMIN_TOKEN
echo
export ADMIN_TOKEN
```

Create a key with request and spending limits, saving the once-returned
credential in a shell variable rather than printing it:

```bash
CREATED=$(curl -fsS -X POST http://127.0.0.1:8000/admin/keys \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"name":"demo","rate_limit":60,"daily_budget":"1","monthly_budget":"10"}')
```

Stop if creation fails. On success:

```bash
export DEMO_KEY=$(printf '%s' "$CREATED" | python -c 'import sys,json; print(json.load(sys.stdin)["key"])')
export DEMO_ID=$(printf '%s' "$CREATED" | python -c 'import sys,json; print(json.load(sys.stdin)["id"])')
unset CREATED

# List keys (no raw credentials returned).
curl -fsS "http://127.0.0.1:8000/admin/keys?limit=10" \
  -H "Authorization: Bearer $ADMIN_TOKEN"

# Inspect a key and its day/month/total usage (eventually consistent).
curl -fsS "http://127.0.0.1:8000/admin/keys/$DEMO_ID" \
  -H "Authorization: Bearer $ADMIN_TOKEN"
```

With the fake stack running, verify the configured model before chat testing:

```bash
curl -fsS "http://127.0.0.1:8000/admin/loadtest/preflight?model=gemini-3.6-flash" \
  -H "Authorization: Bearer $ADMIN_TOKEN"
```

Require `fake_only: true` and `protocol: fake-only-v1` before proceeding.

```bash
curl -fsS -i -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $DEMO_KEY" \
  -H "X-Gateway-Loadtest: fake-only-v1" \
  -H "Content-Type: application/json" \
  -d '{"model":"gemini-3.6-flash","messages":[{"role":"user","content":"hi"}]}'
```

When finished, revoke the demo key, verify the response has `revoked: true`
and confirm the revoked credential returns 401:

```bash
curl -fsS -X POST "http://127.0.0.1:8000/admin/keys/$DEMO_ID/revoke" \
  -H "Authorization: Bearer $ADMIN_TOKEN"
curl -sS -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $DEMO_KEY"
unset DEMO_KEY DEMO_ID ADMIN_TOKEN
```

## API Usage

### Health Check

```bash
curl http://localhost:8000/health
```

### List Available Models

```bash
curl http://localhost:8000/v1/models \
  -H "Authorization: Bearer YOUR_GATEWAY_API_KEY"
```

### Intelligent routing (Week 4 Day 5)

Send `"model": "auto"` for deterministic cheap/strong routing. Short,
simple requests select the Groq-first `cheap-first` group; unmatched
requests use the strong/default group. Successful replies identify the
decision in `X-Gateway-Route-Tier` and `X-Gateway-Route-Rule`, alongside
the actual serving model/provider and settled cost. Override an `auto`
request with `X-Gateway-Route: cheap` or `strong`. Cache entries and
usage metadata are separated by tier. Production semantic reuse stays disabled.

Inspect the rules without provider calls:

```bash
python -m scripts.route_check --explain "What is the capital of France?"
python -m scripts.route_check --file data/routing_examples.txt
```

The bundled 40-prompt heuristic check is not a model-quality or live cost
benchmark. See [routing contracts](docs/contracts.md#routing-rules-week-4-day-5).

#### Routing verification

The routing policy was evaluated against 40 synthetic prompts.
The refined policy classified 19 prompts as cheap and 21 as strong.

Live fake-provider verification confirmed automatic routing,
client overrides, streaming headers and tier-aware caching.

| Tier | Simulated request cost (USD) |
|---|---:|
| Cheap | 0.0000029900 |
| Strong | 0.0000240000 |

The comparable cheap request demonstrated an 87.54% simulated
cost reduction. These results validate gateway pricing and
accounting, not actual provider charges or response quality.

Full regression: 1,940 passed, 0 failed, 0 skipped.

Production semantic-cache reuse remains disabled.

### Chat Completion

This live example uses `openai/gpt-oss-20b` and requires a Groq API key.
If you only have a Gemini key, choose a Gemini model or a route configured for Gemini
in [the routing table](app/model_routes.yaml).

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_GATEWAY_API_KEY" \
  -d '{
    "model": "openai/gpt-oss-20b",
    "messages": [
      {"role": "user", "content": "Say hello in one sentence."}
    ]
  }'
```

Example response shape (illustrative; actual output depends on the provider):

```json
{
  "id": "chatcmpl-example",
  "object": "chat.completion",
  "model": "openai/gpt-oss-20b",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hello! How can I help you today?"
      },
      "finish_reason": "stop"
    }
  ]
}
```

### Streaming

Add `"stream": true` to the chat completion request body and use `curl -N` to view streamed output without buffering.

## Reliability

- Transient errors get up to two retries per target by default, with exponential
  backoff, jitter and support for numeric `Retry-After` values.
- Use `"model": "default"` for ordered fallback across eligible targets in
  [the routing table](app/model_routes.yaml). After streaming begins, failures
  produce an SSE error without `[DONE]`. The gateway does not restart the stream.
- Per-provider circuit breakers skip failing providers and allow a recovery
  probe after cooldown. Redis shares breaker state across gateway processes.
- `GET /ready` checks PostgreSQL and configured Redis connectivity.
  `GET /v1/providers/status` requires a gateway key and reports observed
  provider health and breaker state.

## Traffic control

- Authenticated `/v1/models` and chat requests share each key's Redis token
  bucket. Capacity starts at the configured requests per minute and refills
  continuously. A quota rejection returns HTTP 429 and `Retry-After`.
  `X-RateLimit-Limit`, `X-RateLimit-Remaining` and `X-RateLimit-Reset` report
  the known bucket state.
- Chat requests also check daily and monthly USD budgets before an upstream
  attempt. NULL disables a budget, zero denies immediately, and a reached
  limit returns HTTP 402 (`budget_exceeded`). Limits are soft: requests are
  not reserved in advance and concurrent or individual requests can overshoot.
- The final serving model determines price. Complete coherent provider usage
  takes priority over estimated token counts. Successful non-streaming responses
  expose `X-Gateway-Usage-Source` and, when known, `X-Gateway-Cost-USD`.
  Cached input discounts require a provider-reported cache hit. Unknown costs
  remain unknown rather than being charged as zero.
- Completed and partial streams account for observed usage without exposing
  internal metadata in SSE. Final stream costs are not sent in response headers
  because headers have already been transmitted.
- PostgreSQL usage logging and Redis settlement are independent best-effort
  operations. Usage records omit raw keys, prompts and response content.
  The Admin API reports asynchronous analytics, not the authoritative live
  Redis balance. Costs are estimates from the pricing table, not provider invoices.
- Redis connection failures fail open for request quotas; budget checks also
  fail open by default. Set `BUDGET_FAIL_OPEN=false` to reject required budget
  checks when Redis is unavailable. This does not turn budgets into a hard cap.

See [contracts](docs/contracts.md) and [release notes](docs/releases/v0.3.md)
for edge cases and limitations.

### Live limiter verification

Verified on 2026-12-22 against merged main (`3a051f6`)
using an isolated local fake-provider stack with real Redis
and PostgreSQL.

Use a fresh temporary API key configured with a limit of
5 requests per minute. Provide the key through the verifier's
hidden prompt and revoke it after verification.

```bash
python -m loadtests.verify_limiter \
  --url http://127.0.0.1:8000 \
  --limit 5 \
  --requests 100 \
  --concurrency 50
```

Actual verification output:

```text
requests=100 concurrency=50 elapsed=0.475s
admitted=5 rejected=95 expected=5..5
PASS
```

The temporary verification key was successfully revoked.

### Joint rate-limit and budget acceptance

A temporary API key was configured with a rate limit of
5 requests per minute and a daily budget of $0.01.

| Check | Observed result |
|---|---|
| Successful requests | 5 (HTTP 200) |
| Rate-limited requests | 1 (HTTP 429) |
| X-RateLimit-Limit | 5 |
| X-RateLimit-Remaining | 0 |
| X-RateLimit-Reset | 60 seconds |
| Retry-After on HTTP 429 | 12 seconds |
| Budget rejection after token refill | HTTP 402 |
| X-Budget-Reset | 2026-12-23T00:00:00+00:00 |
| Daily budget remaining | $0.000000 |
| Response cost total | $0.0113437500 |
| PostgreSQL usage records | 5 |
| PostgreSQL spend | $0.0113437500 |
| Redis daily spend | $0.0113437500 |
| Redis monthly spend | $0.0113437500 |
| Rejected requests charged | No |
| Temporary key revoked | Yes |

All joint acceptance checks passed with exit code 0.

The observed spend exceeded the configured budget by
$0.00134375, consistent with the documented soft-budget
behavior. Subsequent requests were rejected with HTTP 402.

These tests demonstrate observed correctness in an isolated
local environment, not strict concurrent spending guarantees
or production performance benchmarks.

## Caching

The gateway provides Redis-backed exact-match response caching
for eligible non-streaming chat completion requests.

Requests with `"temperature": 0` are cacheable by default.
Clients can explicitly opt in to caching through the
`X-Gateway-Cache-Control` request header.

Cache entries are private to each API key by default and
expire after 3600 seconds.

### Per-request cache rules

| Directive | Behaviour |
|---|---|
| `opt-in` | Explicitly enable caching for an otherwise temperature-ineligible request |
| `no-cache` | Skip lookup and refresh the cached answer when eligible |
| `no-store` | Bypass cache lookup and storage |
| `max-age=N` | Accept entries younger than N seconds |
| `ttl=N` | Set the lifetime of a newly stored response, subject to the configured cap |

Multiple directives can be combined using commas.

```http
X-Gateway-Cache-Control: opt-in, ttl=60
```

Malformed known directives return HTTP 400 with
`invalid_cache_control`. Unknown directives are ignored.

Streaming requests and requests with `n > 1` are never cached.
Successful fallback-provider responses are not stored.

### Cache response headers

| Header | Description |
|---|---|
| `X-Gateway-Cache` | HIT, MISS, REFRESH or BYPASS |
| `X-Gateway-Cache-Reason` | Reason for bypassing the cache |
| `X-Gateway-Cache-TTL` | Remaining TTL on hits or configured lifetime after successful storage |
| `Age` | Age of a cached response in seconds |

Cache hits retain the original token counts, incur zero new
calculated cost and still consume request quota. Authentication,
rate-limit and budget checks run before cache lookup.

### Cache administration

Administrators can purge all exact-match cache entries:

```bash
curl -X POST http://localhost:8000/admin/cache/purge \
  -H "Authorization: Bearer $ADMIN_TOKEN"
```
Purge is best-effort during concurrent cache writes. Entries
created or recreated while scanning may remain after the operation.

Redis deletion is limited to `cache:exact:*`. If an experimental semantic
backend is attached, the endpoint also purges its pointers. Production
startup leaves that backend detached.

The endpoint returns HTTP 401 without valid admin authentication,
HTTP 409 when caching is disabled, and HTTP 503 when cache
storage is unavailable.

### Live verification

Verified using the local fake-provider stack:

```text
Without temperature:      BYPASS
Explicit opt-in:          MISS -> HIT
no-cache:                 REFRESH
no-store:                 BYPASS
max-age=1:                MISS after 2 seconds
ttl=5:                    MISS -> HIT -> MISS
Maximum TTL:              86400 seconds
Invalid TTL:              HTTP 400
Unauthorized purge:       HTTP 401
Disabled-cache purge:     HTTP 409
```

Purge verification:

```text
Cache entries before:     2
Cache entries after:      0
Other Redis entries:     87 -> 87
Fake-provider requests:   9 -> 10
Post-purge requests:      MISS -> HIT
Cache-hit cost:           0.0000000000
```

Cache-specific Redis failure handling uses bounded timeouts
and a cooldown period. Full gateway availability during Redis
outages is not guaranteed.

Semantic caching is not enabled by this implementation.

### Reproduce the Week 4 exact-cache demo

From the repository root with development dependencies installed, run:

```powershell
python -m pytest -q -s tests/test_e2e.py::test_exact_cache_rotation_demo
```

The test sends four requests through the gateway using synthetic customer
keys, an in-memory cache and a fake Groq-compatible ASGI service. The observed
`X-Gateway-Cache` values were `MISS → HIT → MISS → MISS` for the original
prompt, its repeat, a one-word change and the original under a second key.
Only the three misses reached the fake provider. The round-robin case used
slots 1, 2 and 1. In the throttled case slot 1 returned HTTP 429 on the first
attempt, slot 2 completed the retry, and both subsequent misses used slot 2.
The hit reported `X-Gateway-Cache-Match: exact` and zero cost.
See the [Day 7 report](docs/WEEK4_DAY7_REPORT.md) for headers and a separate
PostgreSQL verification of the four usage records.

### Experimental semantic cache (Week 4 Day 3)

The request hook is available for controlled tests with the existing pgvector
storage. Production semantic reuse remains disabled because no embedding model
has met the precision target. Exact matching remains first. The experimental
hook supports strict per-key context isolation, pointer-based retrieval, and
the `no-semantic` cache-control directive. Exact hits report
`X-Gateway-Cache-Match: exact`; a controlled semantic hit reports `semantic`
and its similarity. Both use the existing zero-cost hit accounting.
See [the contracts](docs/contracts.md) for limitations and test-only setup.

## Offline semantic threshold evaluation

Use the [tuning guide](docs/semantic_cache_tuning.md) for DEV selection, held-out
evaluation and score replay. Run the hashing baseline from the repository root
with development dependencies installed and a fresh output path.

```powershell
python -m scripts.tune_threshold --models hashing --out hashing-run.md
```

Exit 1 means no candidate qualified or held-out precision failed. Hashing is
a diagnostic baseline only. Production semantic reuse stays disabled.

## Configuration

See [`.env.example`](.env.example) for the full example. Defaults below are
application defaults unless noted; provider keys, admin token and database
passwords are private. Per-key rate and budget limits are set through key
management, not global environment variables.

| Variable | Default / purpose |
|---|---|
| `POSTGRES_USER`, `POSTGRES_DB` | `gateway` in the Compose example |
| `POSTGRES_PASSWORD` | Private development password; change the placeholder |
| `DATABASE_URL` | Empty application default; Compose sets the database connection |
| `REDIS_URL` | `redis://localhost:6379/0`; Compose sets its service address |
| `GROQ_API_KEY`, `GEMINI_API_KEY` | Empty; fake overlay supplies dummy keys |
| `GROQ_BASE_URL`, `GEMINI_BASE_URL` | Provider API endpoints; advanced overrides in the example |
| `PROVIDER_CONNECT_TIMEOUT` | 5 seconds |
| `PROVIDER_READ_TIMEOUT`, `PROVIDER_STREAM_READ_TIMEOUT` | 60 seconds (stream timeout is per read gap) |
| `PROVIDER_WRITE_TIMEOUT`, `PROVIDER_POOL_TIMEOUT` | 10 and 5 seconds |
| `RETRY_MAX_RETRIES` | 2 retries per target |
| `RETRY_BASE_DELAY`, `RETRY_MAX_DELAY` | 0.5 and 8 seconds |
| `BREAKER_ENABLED`, `BREAKER_FAILURE_THRESHOLD` | true, 5 failures |
| `BREAKER_COOLDOWN_SECONDS`, `BREAKER_PROBE_LEASE_SECONDS` | 30 and 90 seconds |
| `MODEL_ROUTES_PATH`, `PRICES_PATH` | Empty: use shipped YAML files |
| `ROUTING_RULES_PATH` | Empty: use app/routing_rules.yaml |
| `ROUTING_ENABLED`, `ROUTING_ALLOW_OVERRIDE` | true; false uses default tier / ignores override respectively |
| `BUDGET_FAIL_OPEN` | true; false rejects unavailable required budget checks |
| `TOKEN_ENCODING` | `cl100k_base`; empty uses the character heuristic |
| `USAGE_LOG_ENABLED` | true |
| `USAGE_LOG_QUEUE_SIZE`, `USAGE_LOG_BATCH_SIZE` | 10000, 100 |
| `USAGE_LOG_FLUSH_INTERVAL` | 1.0 second |
| `USAGE_LOG_STREAM_BUFFER_BYTES` | 1048576 bytes; overflow uses the full observed byte count |
| `ADMIN_TOKEN` | Empty; a private token of 32+ characters enables admin |
| `LOADTEST_FAKE_ONLY` | false; enabled by the isolated fake-provider overlay only |
| `TEST_DATABASE_URL` | Optional isolated PostgreSQL DSN for the real-table integration test |
| `CACHE_ENABLED` | true |
| `CACHE_TTL_SECONDS` | 3600 seconds |
| `CACHE_MAX_TEMPERATURE` | 0.0 |
| `CACHE_SCOPE` | key; optional global |
| `CACHE_MAX_ENTRY_BYTES` | 262144 bytes |
| `CACHE_TIMEOUT_SECONDS` | 0.25 seconds |
| `CACHE_MAX_TTL_SECONDS` | 86400 seconds |
| `CACHE_ALLOW_OPT_IN` | true |
## Running Tests

Week 3 Day 7 verification on main (`3a051f6`) recorded **1,260 passing tests,
zero failures and zero skips**, with an isolated PostgreSQL test enabled.
The previous Week 2 Day 7 baseline recorded 357 passes on `fbc7130`.
See [v0.3 verification](docs/releases/v0.3.md#verification) for the complete
release-preparation results.
From the repository root, build the dedicated test image and run it in isolation.
No running Compose services, provider credentials or environment file are required
for the offline suite. The optional real PostgreSQL test is skipped unless a
working `TEST_DATABASE_URL` is configured; a skip is not a pass.

```bash
docker build --target test -t llm-gateway-tests:day7 .
docker run --rm --network none llm-gateway-tests:day7
```

The default Docker build produces the runtime image. For local development,
run these commands in a fresh virtual environment:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q -rs --tb=line
python -m compileall -q app tests loadtests
python -m pyflakes app tests loadtests
```

For the optional real PostgreSQL test, use an isolated development database and
configure `TEST_DATABASE_URL` privately with its correct credentials. Run
`python -m pytest tests/test_admin_db.py -q --tb=line` first. Do not publish
database URLs or tracebacks containing credentials.

Run the basic smoke script against your local running stack:

```bash
bash scripts/smoke_test.sh http://127.0.0.1:8000
```

The smoke script checks unauthenticated and invalid-key requests. To include the
authenticated model-listing check, set `GATEWAY_KEY` to a temporary local key;
revoke the key afterward. For the full feature and concurrency verification,
use the fake stack, the admin examples above and the load-test guide.

## Stopping the Services

For fake mode, stop the stack with both Compose files:

```bash
docker compose -f docker-compose.yml -f docker-compose.fake.yml stop
```

For the standard stack:

```bash
docker compose down
```

To also remove persisted database volumes:

```bash
docker compose down -v
```

**Warning:** `docker compose down -v` deletes the persisted database data.

### Model availability and migration

The Week 3 Day 2 update removes two model IDs that are no
longer available through our current provider setup.

| Removed model | Recommended replacement |
|---|---|
| `gemini-3.7-flash` | `gemini-3.8-flash` |
| `llama-3.1-8b-instant` | `openai/gpt-oss-20b` |

This is a breaking change for clients explicitly requesting
the removed model IDs.

Existing requests for these models return HTTP 404 with
the `model_not_found` error code.

Clients should update their configured model names or query
`GET /v1/models` to discover supported models.

The `default` model group remains available for automatic
provider routing and fallback.

Removed models are not silently mapped to replacement models,
because their capabilities, behavior and pricing may differ.

## Load Testing

The gateway includes Locust-based concurrency tests for per-key
rate-limiter correctness, including burst, steady, isolation,
and multi-instance scenarios.

Use only the isolated fake-provider stack and verify all targets before the
run. From a separate Locust environment on Windows Git Bash:

```bash
python -m venv .venv-loadtest
source .venv-loadtest/Scripts/activate
python -m pip install -r loadtests/requirements.txt
read -rsp "Admin token: " ADMIN_TOKEN
echo
export ADMIN_TOKEN
bash loadtests/run_limiter_checks.sh http://127.0.0.1:8000
unset ADMIN_TOKEN
```

See [Load Testing Guide](loadtests/README.md) for setup, the two-instance
procedure, safety guard, cleanup requirements and result interpretation.
The correctness oracle is not a proof of race freedom or a production
performance benchmark.

## Project documentation

- [Contracts](docs/contracts.md)
- [Design decisions](docs/decisions.md)
- [Weekly tracker](docs/WEEKLY_TRACKER.md)
- [Week 3 review: Person A reviewing Person B](docs/reviews/week3-review-A-of-B.md)
- [Week 3 review: Person B reviewing Person A](docs/reviews/week3-review-B-of-A.md)
- [v0.3 release notes](docs/releases/v0.3.md)
