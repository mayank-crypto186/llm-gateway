# Load tests: per-key rate limiter

Locust scenarios that check the rate limiter under concurrent load, with a pass/fail verdict.
The decision logic is in `limiter_oracle.py` and is unit tested (`tests/test_loadtest_oracle.py`).

## What they check
- **burst** (`BurstUser`): many users hammer one key. A correct limiter admits at most
  `burst + refill/60 x T` requests however many arrive at once. More = a race (over-admission);
  far fewer than `burst` = false rejections.
- **steady** (`PacedUser`): keys that stay below their limit must see no 429s.
- **isolation** (`BurstUser PacedUser`): a hammered key must not throttle the others.
- Every 429 carries a valid `Retry-After`; a "remaining" header (if any) is a non-negative
  integer and 0 on a 429.
- Cross-check: the gateway's own usage rows per key are compared with what the client counted.

## Setup
1. Start the stack with the fake provider (it must be healthy):
   `docker compose -f docker-compose.yml -f docker-compose.fake.yml up -d --build`.
   The Groq adapter then talks to the fake provider; `GROQ_API_KEY` needs any non-empty value in `.env`.
2. Set `ADMIN_TOKEN` in `.env` (at least 32 characters; see the admin API in docs/contracts.md) and export the same value:
   `read -s ADMIN_TOKEN; export ADMIN_TOKEN`.
3. A separate environment for Locust:
   `python -m venv .venv-loadtest && source .venv-loadtest/Scripts/activate && pip install -r loadtests/requirements.txt`

## Run
    bash loadtests/run_limiter_checks.sh                # all three, exit code 1 if any fails

or one at a time:

    locust -f loadtests/locustfile.py --headless --host http://localhost:8000 -u 100 -r 100 -t 20s BurstUser
    locust -f loadtests/locustfile.py --headless --host http://localhost:8000 -u 10 -r 10 -t 30s PacedUser
    locust -f loadtests/locustfile.py --headless --host http://localhost:8000 -u 60 -r 60 -t 30s BurstUser PacedUser

Optional extras: `--csv loadtests/results/burst --html loadtests/results/burst.html`, or the
Locust web UI (drop `--headless`, open http://localhost:8089).

### Two gateway instances (where a non-atomic limiter really breaks)
Start a second instance against the same Postgres, Redis and fake provider, then spread requests over both:

    LOAD_HOSTS=http://localhost:8000,http://localhost:8001 bash loadtests/run_limiter_checks.sh

## Reading the result
    key        limit    sent  admitted  limited  max allowed   window  result
    heavy         60    4123        79     4044           82    20.4s  PASS

- `max allowed` is the most a correct limiter may admit in that window. `FAIL` with
  "over-admission" means the limiter let more through than that.
- "inconclusive" means the run did not push hard enough to prove anything: use more users or a longer run.
- Other statuses (401, 404, 0) mean the test setup is wrong or the gateway failed, not the limiter.
- Also look at the app log during a run:
  `docker compose logs app | grep -E "usage_log_queue_full|usage_log_write_failed|Traceback"`.

## Settings (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| `ADMIN_TOKEN` | required | admin token, used to create and revoke test keys |
| `LOAD_MODEL` | `llama-3.1-8b-instant` | a model that routes to the fake provider |
| `LOAD_HEAVY_RPM` | 60 | the rate limit of the hammered key |
| `LOAD_LIGHT_RPM`, `LOAD_LIGHT_KEYS` | 120, 5 | limit and number of the paced keys |
| `LOAD_PACED_RPS` | 0.5 | requests per second of each paced user (keep users per key x this x 60 below `LOAD_LIGHT_RPM`) |
| `LIMITER_BURST_FACTOR` | 1.0 | capacity = rpm x this (token bucket with another capacity; 2 for a fixed window) |
| `LIMITER_REFILL_FACTOR` | 1.0 | refill per minute = rpm x this (0 for a sliding window in runs under a minute) |
| `LIMITER_SLACK` | 2 | measurement tolerance, in requests |
| `LOAD_HOSTS` | the `--host` | comma-separated gateways to spread requests over |
| `LOAD_ALLOW_REMOTE` | unset | `1` allows a non-local host (do not point this at production) |

## Limits of these tests
They run on one machine against Docker, so timings include local overhead. They are
correctness checks, not benchmarks (those are in Week 6). Locust and the gateway share the same CPU:
if Locust reports high CPU use, lower `-u`.
