# Week 1 review: Person A reviewing Person B's modules

- Reviewer: Person A
- Reviewed on: <fill in date>
- Commit reviewed: <fill in: output of `git rev-parse --short HEAD`>
- Scope: auth and key handling, database lifespan, key script, error format, request ID and logging, Docker setup, tests, README

## Summary

<fill in 2-3 sentences: overall verdict, the most important finding, and whether v0.1 can be tagged>

## What I ran

| Check | Result |
|---|---|
| `scripts/smoke_test.sh` against the running stack | 5/5 PASS |
| `docker compose up -d --build`, then `docker compose ps` | <fill in: all services healthy?> |
| `pytest -q` | <fill in: N passed> |
| Clean clone, following the README step by step | <fill in: worked / stopped at step N> |
| Auth by hand: wrong scheme (`Basic`) | <fill in: expected 401> |
| Auth by hand: revoked key | <fill in: expected 401> |
| `X-Request-ID` returned in the response and present in the JSON logs | <fill in> |
| Logs checked for leaked keys or prompt text (`docker compose logs app`) | <fill in> |

Smoke test detail:

| Case | Expected | Result |
|---|---|---|
| `/health` without a key | 200 | PASS |
| `/v1/models` without a key | 401 | PASS |
| `/v1/chat/completions` without a key | 401 | PASS |
| `/v1/chat/completions` with a wrong key | 401 | PASS |
| `/v1/models` with a valid key | 200 | PASS |

## Observed behaviour (verified)

- A request without a key gets a 401 in the OpenAI-style error shape, with type `authentication_error` and code `missing_api_key`. The message tells the caller to send `Authorization: Bearer <key>`.
- Keys are hashed with SHA-256 before storage (`app/security.py`).
- `scripts/manage_keys.py create` accepts a name, a rate limit and a budget, and prints the raw key once.
- The app creates the Postgres connection pool at startup (`app/db.py`, through the lifespan), so it does not start while the database is unreachable.

## Findings

Severities are my suggestions. Adjust them if you disagree.

| # | Severity | Where | Issue | Suggested fix |
|---|----------|-------|-------|---------------|
| 1 | Low | README, `scripts/manage_keys.py` | Running `python scripts/manage_keys.py ...` from the repo root fails with "No module named app" because the script's folder, not the repo root, is on the import path. | Document `PYTHONPATH=. python scripts/manage_keys.py ...` (or `python -m scripts.manage_keys`), or make the script add the repo root to `sys.path`. |
| 2 | Medium | README (setup / troubleshooting) | A local Windows Postgres service can listen on port 5432 next to Docker's. The app then connects to the wrong server and fails at startup with `password authentication failed for user "gateway"`. `netstat -ano \| findstr :5432` showed two listeners. | Add a troubleshooting note (stop the local service, or map the container to another port such as 5433 and update `DATABASE_URL`). |
| 3 | Low | README | Docker Desktop must be running. Otherwise every compose command fails with `open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified`. | Add "start Docker Desktop and wait for the engine to be running" as step 0. |
| 4 | Medium | README | Creating the first gateway key from the host needs Postgres published on a host port. With the database unreachable the script fails with `ConnectionRefusedError [WinError 1225]`. The README does not say how a new user creates the first key. | Document the exact command and prerequisites, including whether to run it on the host or with `docker compose exec`. |
| 5 | Low | `app/db.py`, startup | The app refuses to start when Postgres is unreachable. This is reasonable for a service that cannot work without keys, but it fails with a long traceback. | Optionally log one clear line ("cannot reach database at host:port") before exiting. Document the behaviour either way. |
| <6> | <fill in> | <file:line> | <anything else I verified> | <fix> |

## Module review checklist

| Area | Status | Notes |
|---|---|---|
| Key hashing (`app/security.py`) | <ok / issue / not checked> | SHA-256 hexdigest seen on line 22. <check: keys random and high-entropy, raw key never logged> |
| Key script (`scripts/manage_keys.py`) | <fill in> | <check: key shown once, revoke works, bad input handled> |
| Auth dependency | <fill in> | <check: malformed and wrong-scheme headers give 401, revoked and unknown keys give the same shape, a DB failure gives 5xx not 401> |
| Database (`app/db.py`, `db/`) | <fill in> | <check: pool closed on shutdown, queries parameterized, schema matches `docs/contracts.md`> |
| Error handlers (`app/errors.py`) | <fill in> | <check: OpenAI shape, no stack traces in responses> |
| Request ID and logging | <fill in> | <check: ID in response header and logs, no Authorization header or prompt text logged> |
| Docker (`Dockerfile`, `.dockerignore`, compose) | <fill in> | <check: pinned base image, non-root user, no `.env` in the image, health checks, named volumes> |
| Tests | <fill in> | <check: run without a live database or network, mocks reflect real behaviour> |

## Things done well

- Unauthenticated requests are rejected consistently, with a clear and well-formed error body.
- Keys are stored only as hashes, and the smoke test shows valid and invalid keys are told apart correctly.
- <fill in: specific things worth keeping, e.g. the weekly tracker, the mock helpers, the compose health checks>

## Explaining B's modules back (my own words)

- Auth flow: <request arrives -> header parsed -> key hashed -> looked up in Postgres -> allowed or rejected. Fill in the details and what happens on a database error.>
- Key lifecycle: <create -> raw key shown once -> only the hash stored -> revoke. Fill in what the script does for each step.>
- Request ID and logging: <where the ID is created, how it reaches the logs, and what is deliberately not logged>
- Docker setup: <services, health checks, volumes, which user the app runs as>
- Database lifespan: <when the pool is created, what happens on shutdown>

## Open questions for Person B

- Which database does `scripts/manage_keys.py` write to, and how does it find it? Can a key end up in a different database than the one the app checks (host Postgres vs the container)?
- What is the supported way to create the first key on a fresh checkout?
- <fill in>

## Follow-ups

- [ ] README: add the `PYTHONPATH=.` note, the port 5432 troubleshooting, and "start Docker Desktop" (findings 1-4)
- [ ] Decide whether the key script should add the repo root to its import path
- [ ] <fill in>