"""Check a fresh key's GET /v1/models quota on an isolated local gateway."""
import argparse
import asyncio
import getpass
import os
import re
import sys
import time
import warnings
from collections import Counter

import httpx

from loadtests.bounds import completion_bound

PASS, FAIL, INCOMPLETE = 0, 1, 2
QUOTA = {"x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset"}


def bounded_integer(name, maximum):
    def validate(value):
        number = int(value)
        if not 1 <= number <= maximum:
            raise argparse.ArgumentTypeError(f"{name} must be between 1 and {maximum}")
        return number
    return validate


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--limit", type=bounded_integer("limit", 2**31 - 1), required=True)
    parser.add_argument("--burst", type=bounded_integer("burst", 2**31 - 1),
                        help="expected gateway capacity (defaults to limit)")
    parser.add_argument("--requests", type=bounded_integer("requests", 100_000), default=500)
    parser.add_argument("--concurrency", type=bounded_integer("concurrency", 500), default=100)
    args = parser.parse_args(argv)
    args.burst = args.burst or args.limit
    if args.concurrency > args.requests:
        parser.error("concurrency cannot exceed requests")
    try:
        url = httpx.URL(args.url)
        valid = (url.scheme in ("http", "https") and url.host in ("127.0.0.1", "::1")
                 and not url.userinfo and url.raw_path == b"/" and not url.fragment
                 and (url.port is None or 1 <= url.port <= 65535))
    except (httpx.InvalidURL, ValueError):
        valid = False
    if not valid:
        parser.error("use an HTTP(S) origin at 127.0.0.1 or [::1] without credentials, path or query")
    return args


def header_number(response, name):
    value = response.headers.get(name, "")
    return int(value) if value.isascii() and value.isdecimal() and len(value) <= 12 else -1


def plausible_quota(remaining, reset, retry, burst, limit):
    """Intersect floored balance and rounded waits as in app/ratelimit.py."""
    if not 0 <= remaining < burst or reset < 1:
        return False
    low = remaining * 60_000
    high = min(low + 59_999, (burst - 1) * 60_000) if retry is None else 59_999
    waits = [(burst, reset)]
    if retry is not None:
        if remaining != 0 or not 1 <= retry <= reset:
            return False
        waits.append((1, retry))

    # Each wait constrains balance minus rollback_ms * limit. Both waits
    # must work for the same fractional balance and lag (0..5000 ms).
    minimum, maximum = low - 5000 * limit, high
    for target, seconds in waits:
        minimum = max(minimum, target * 60_000 - seconds * 1000 * limit)
        maximum = min(maximum, target * 60_000 - (seconds - 1) * 1000 * limit - 1)
    lag = max(0, (low - maximum + limit - 1) // limit)
    return minimum <= maximum and lag <= 5000 and high - lag * limit >= minimum


def check_response(response, burst, limit):
    """Return one counter label without exposing response data or credentials."""
    code = response.status_code
    if code not in (200, 429):
        return f"HTTP {code}"
    try:
        body = response.json()
    except (ValueError, RecursionError):
        return "invalid JSON"
    if not isinstance(body, dict):
        return "invalid envelope"
    retry = None
    if code == 200:
        if "error" in body or body.get("object") != "list" or not isinstance(body.get("data"), list):
            return "invalid model list"
    else:
        error = body.get("error")
        if (not isinstance(error, dict) or error.get("code") != "rate_limit_exceeded"
                or error.get("type") != "rate_limit_error"
                or not isinstance(error.get("message"), str) or not error["message"].strip()):
            return "invalid rejection"
        retry = header_number(response, "retry-after")
    if code == 200 and QUOTA.isdisjoint(response.headers):
        return "quota unavailable"
    remaining = header_number(response, "x-ratelimit-remaining")
    reset = header_number(response, "x-ratelimit-reset")
    if (header_number(response, "x-ratelimit-limit") != burst
            or not plausible_quota(remaining, reset, retry, burst, limit)):
        return "invalid quota"
    return "admitted" if code == 200 else "rejected"


async def run(args, key, *, transport=None, clock=time.perf_counter_ns):
    headers = {"Authorization": f"Bearer {key}"}
    work = iter(range(args.requests))
    async with httpx.AsyncClient(
        base_url=args.url, timeout=30, trust_env=False, follow_redirects=False,
        limits=httpx.Limits(max_connections=args.concurrency), transport=transport,
    ) as client:
        async def worker():
            observations = []
            for _ in work:
                try:
                    response = await client.get("/v1/models", headers=headers)
                except httpx.RequestError:
                    observations.append((clock() - start, "transport error"))
                else:
                    completed = clock() - start
                    observations.append((completed, check_response(response, args.burst, args.limit)))
            return observations

        start = clock()
        results = await asyncio.gather(*(worker() for _ in range(args.concurrency)))
        elapsed = clock() - start

    counts = Counter()
    violation = False
    for completed, label in sorted(obs for worker_results in results for obs in worker_results):
        counts[label] += 1
        if label == "admitted" and not violation:
            bound = completion_bound(args.burst, args.limit, completed)
            if counts[label] > bound:
                print(f"At {completed} ns: {counts[label]} completed admissions exceed {bound}")
                violation = True
    upper = completion_bound(args.burst, args.limit, elapsed)
    lower = min(args.requests, args.burst)
    admitted, rejected = counts["admitted"], counts["rejected"]
    print(f"requests={args.requests} concurrency={args.concurrency} elapsed={elapsed / 1e9:.3f}s")
    print(f"admitted={admitted} rejected={rejected} expected={lower}..{min(upper, args.requests)}")
    problems = {k: n for k, n in counts.items() if k not in ("admitted", "rejected")}
    if problems:
        print(problems)
    if violation or admitted > upper or problems.keys() - {"transport error", "quota unavailable"}:
        print("FAIL: over-admission or invalid response contract")
        return FAIL
    if admitted + rejected != args.requests:
        print("INCOMPLETE: transport failure or quota unavailable (disabled or fail-open)")
        return INCOMPLETE
    if admitted < lower:
        print("FAIL: under-admission; check fresh key and configured limit")
        return FAIL
    if not rejected:
        print("INCOMPLETE: no rejection observed; increase pressure")
        return INCOMPLETE
    print("PASS")
    return PASS


def main():
    args = parse_args()
    key = os.environ.get("GATEWAY_KEY")
    if key is None and sys.stdin is not None and sys.stdin.isatty():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                key = getpass.getpass("Temporary gateway key: ")
        except (EOFError, OSError, KeyboardInterrupt, getpass.GetPassWarning):
            return INCOMPLETE
    if not key or not re.fullmatch(r"gw_[A-Za-z0-9_-]{43}", key):
        print("INCOMPLETE: provide a valid temporary key via hidden prompt or GATEWAY_KEY")
        return INCOMPLETE
    return asyncio.run(run(args, key))


if __name__ == "__main__":
    sys.exit(main())
