# Load tests: per-key rate limiter

Two complementary local verification tools are available:
- Locust scenarios: exercise chat routing, the rate limiter and usage logging, with a correctness oracle.
- The standalone HTTP verifier: exercise the rate limiter through GET /v1/models without calling a provider.

## Locust scenarios

- **Burst:** many users hammer one fresh key to detect over-admission.
- **Steady:** paced keys remain below their configured rate; any gateway 429 fails.
- **Isolation:** combine the two workloads to check cross-key isolation.
- Every admitted response and rate-limit rejection must carry consistent integer quota
  headers. A 429 must have the gateway rate-limit error code/type.
- The oracle evaluates the full run, time-ordered completion prefixes, and 0.1, 1
  and 5 second windows counting only requests wholly contained in each window.
- PostgreSQL usage counts are reported as a diagnostic cross-check. 5xx, unrelated
  429s, missing quota evidence, malformed headers, and failed cleanup fail the run.
- Remaining balances are not assumed monotonic in response-completion order.
  Delayed responses may conceal earlier admissions; this is not a proof of absence of races.

### Safe setup

1. Start the isolated fake stack:

   ```bash
   docker compose -f docker-compose.yml -f docker-compose.fake.yml up -d --build
   curl -fsS http://127.0.0.1:8000/ready
   ```

   The fake overlay enables `LOADTEST_FAKE_ONLY=true`, sets BOTH local fake-provider
   URLs, and installs dummy credentials `fake-groq-only` and `fake-gemini-only`.
   Invalid fake-only configuration prevents startup. The mode disables upstream
   environment proxies and redirects. Normal gateway mode remains the default.

2. Configure a private ADMIN_TOKEN (at least 32 characters) in the ignored local
   .env, then enter the actual value at the hidden prompt in the load-test terminal:

   ```bash
   read -rsp "Enter admin token: " ADMIN_TOKEN
   echo
   export ADMIN_TOKEN
   ```

3. Use a separate Locust environment (Windows Git Bash):

   ```bash
   python -m venv .venv-loadtest
   source .venv-loadtest/Scripts/activate
   python -m pip install -r loadtests/requirements.txt
   ```

All targets, including secondary gateways, must be verified through the authenticated
`GET /admin/loadtest/preflight?model=...` endpoint before creating any keys.
The gateway checks effective adapter configuration, dummy credentials, model routing
and the fake provider's read-only control response. Marked chat requests are refused
outside fake-only mode, even if configuration changes between preflight and a request.
The local fake service and its DNS/listener are trusted test infrastructure, not
cryptographic proof of identity. Never use this for a production or shared gateway.
Only loopback HTTP origins are permitted; localhost is normalized to 127.0.0.1.
No remote override, redirects or environment proxies are allowed.

### Run

```bash
bash loadtests/run_limiter_checks.sh
```

Or independently:

```bash
python -m locust -f loadtests/locustfile.py --headless --host http://127.0.0.1:8000 -u 100 -r 100 -t 20s BurstUser
python -m locust -f loadtests/locustfile.py --headless --host http://127.0.0.1:8000 -u 10 -r 10 -t 30s PacedUser
python -m locust -f loadtests/locustfile.py --headless --host http://127.0.0.1:8000 -u 60 -r 60 -t 30s BurstUser PacedUser
```

CSV/HTML artifacts are optional (`--csv loadtests/results/burst --html loadtests/results/burst.html`).
The Locust web UI is supported by omitting --headless, but only a single local
runner is supported; distributed Locust workers are rejected.

### Two gateway instances

Start a second local gateway using the SAME isolated PostgreSQL database, Redis
database, admin token and fake provider. For a native second process set these
additional environment variables (using the project's ordinary Python environment):

```bash
export LOADTEST_FAKE_ONLY=true
export GEMINI_BASE_URL=http://127.0.0.1:9000/v1beta
export GROQ_BASE_URL=http://127.0.0.1:9000/v1
export GEMINI_API_KEY=fake-gemini-only
export GROQ_API_KEY=fake-groq-only
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

The database/Redis URL must refer to the same local stores and both /ready endpoints
must succeed. From the Locust environment:

```bash
LOAD_HOSTS=http://127.0.0.1:8000,http://127.0.0.1:8001 bash loadtests/run_limiter_checks.sh
```

Stop the native instance and unset temporary environment overrides after testing.

### Results and cleanup

Every run creates unique temporary keys. Cleanup attempts all revocations, checks
HTTP 200 and literal `revoked: true` with matching key ID, and fails the process
if any revocation is unconfirmed. Evaluation failures still trigger cleanup;
the quitting hook retries remaining keys. An ambiguous create is searched by
its exact run-specific key name. A process kill or unavailable database/network
can prevent confirmation; inspect and revoke only the named test keys manually,
never clear Redis or revoke unrelated keys. Use the process exit status (not
only the oracle's printed table) as the final verdict.

If the run is inconclusive, use a fresh key and enough traffic to exercise a
rate-limit rejection. Watch logs for usage_log_queue_full and usage_log_write_failed.
Local CPU saturation affects duration; results are correctness observations, not
production benchmarks.

### Settings

| Variable | Default | Meaning |
|---|---|---|
| ADMIN_TOKEN | required | Admin authentication |
| LOAD_MODEL | gemini-3.6-flash | A routed model verified in fake-only mode |
| LOAD_HEAVY_RPM | 60 | Hammered key rate |
| LOAD_LIGHT_RPM / LOAD_LIGHT_KEYS | 120 / 5 | Paced rates and number of keys |
| LOAD_PACED_RPS | 0.5 | Per-user paced requests per second |
| LIMITER_BURST_FACTOR | 1.0 | Expected capacity multiplier; integral capacity required |
| LIMITER_REFILL_FACTOR | 1.0 | Production rate must match key RPM |
| LIMITER_SLACK | 2 | Admission measurement tolerance, in requests |
| LOAD_HOSTS | primary --host | Comma-separated verified loopback gateways |

---

## Standalone verifier and deterministic concurrency checks

Run from the repository root in PowerShell with the project's Python environment.
The offline tests use pytest, pytest-asyncio, fakeredis with Lua, and HTTPX
from the existing development requirements. Use Python 3.11+ for asyncio.Barrier.
No gateway, database, Docker,
Locust or real API key is needed.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_limiter_races.py tests/test_loadtest_tools.py
```

The race tests synchronize all unsafe reads before any writes, then use the
production Redis Lua limiter with isolated UUID buckets and controlled Redis
time. The budget test separates concurrent admission from settlement to
demonstrate soft-limit overshoot while checking both exact spend totals.

## Live verification (requires separate approval)

Use only an authorized, isolated local gateway with PostgreSQL authentication
and Redis rate limiting enabled. Check the listener and database identity
before using credentials. The tool sends only GET /v1/models, which shares a
bucket with chat but does not call an LLM. It accepts only literal loopback
origins (127.0.0.1 or [::1], not localhost),
ignores proxy environment settings and does not follow redirects.

Use a fresh temporary key for each run. Obtain it through the approved key
management workflow and retain its database UUID separately for revocation.
GET /ready does not consume the key's quota. An authenticated GET /v1/models
or chat request does. Keep other traffic off the test key throughout the run.
The limit must match the key's rate_limit_per_min. Burst defaults to that
limit. Supply --burst only if the gateway actually overrides capacity.
Neither option changes the gateway configuration.
Limit and burst each accept 1 through 2,147,483,647. To bound local memory
and socket usage, requests must be 1 through 100,000 and concurrency must be
1 through 500 and no greater than requests. Defaults are 500 requests and
100 workers. Choose a capacity small enough to exercise rejection.

Prefer a private interactive terminal and the hidden prompt. Never put the
credential in command arguments, PowerShell history, .env, screenshots or logs.
If GATEWAY_KEY is already set, the verifier uses it instead of prompting.
For automation, inject it only into the verifier process via a secret manager.
Do not run with an unrelated inherited credential. Only the current gateway
key format (gw_ followed by 43 URL-safe characters) is accepted. With no
interactive terminal or safe hidden input, missing credentials exit with code 2.

```powershell
if (Test-Path Env:GATEWAY_KEY) { throw "Use a clean session for the hidden prompt" }
.\.venv\Scripts\python.exe -m loadtests.verify_limiter --url http://127.0.0.1:8000 --limit 60 --requests 500 --concurrency 100
$LASTEXITCODE
```

After every authorized run, including failures, revoke only the temporary
key by its recorded UUID using the same isolated database and the approved
key management workflow. Verify revocation. Never clear Redis to reset a run.

## Interpret the result

For a fresh bucket of capacity B and rate L per minute, Redis counts whole
milliseconds. The maximum unit-cost admissions are B + floor(L × ms / 60,000).
Controlled tests use exact milliseconds. For HTTP, round elapsed time up to
the next whole millisecond if fractional. This bounds the difference of two
floored timestamps assuming stable clocks with no jumps or material drift.
At 60/min with a burst of 60, five seconds allow at most 65 admissions.

The verifier checks the cumulative number of completed admissions from run
start at each successful completion and again at the end. Later delays cannot
erase a detected violation. Each success proves admission by its completion
time. Delayed replies can still hide an earlier server-side burst. Completion
order can differ from admission order, so the verifier does not require
monotonic balances or apply sliding windows to bunched replies.

Success requires a JSON model-list envelope. A 429 must carry the gateway's
rate_limit_error type, rate_limit_exceeded code and a nonempty message.
Quota headers must agree with the configured capacity and refill rate.
Remaining is floored and reset and retry delays round up. Both delays must
fit the same fractional balance and possible Redis rollback lag (0–5 seconds).
Retry-After on rejection must be positive and no greater than reset.

- PASS (0) requires a complete run with valid headers, admissions in range
  and at least one rate-limit rejection.
- FAIL (1) indicates an admission or response-contract violation. Check key
  freshness, expected capacity, other traffic and the target before diagnosing a race.
- INCOMPLETE (2) indicates missing enforcement evidence, a transport error,
  missing credentials or insufficient pressure. Invalid CLI arguments also exit 2.
  A valid 200 missing all three quota headers can mean Redis is disabled
  or the limiter failed open. Partial headers, malformed values or missing
  quota headers on a 429 are failures.
  A confirmed failure takes precedence over incomplete evidence.

Compare concurrency levels using a fresh key and the measured duration for
each run. A longer run can admit more requests through refill. This check
cannot prove the absence of races or establish an exact refill rate from
a single run. Sustained Locust testing is a separate step.
