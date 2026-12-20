# Day 5 rate-limit concurrency checks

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
