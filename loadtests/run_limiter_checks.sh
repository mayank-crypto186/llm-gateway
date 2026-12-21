#!/usr/bin/env bash
# Run the limiter scenarios one after another.
# Usage: ADMIN_TOKEN=... bash loadtests/run_limiter_checks.sh [host]
# Needs: the stack running with the fake provider, and `locust` on the PATH
# (activate .venv-loadtest first).
set -u
HOST="${1:-http://127.0.0.1:8000}"
cd "$(dirname "$0")/.."
status=0

run() {  # name, then locust arguments
  name="$1"; shift
  echo
  echo "=============================================================="
  echo "$name"
  echo "=============================================================="
  python -m locust -f loadtests/locustfile.py --headless --host "$HOST" "$@" || status=1
}

run "1. burst on one key (races, over-admission)"           -u 100 -r 100 -t 20s BurstUser
run "2. steady traffic below the limit (no false 429s)"     -u 10  -r 10  -t 30s PacedUser
run "3. isolation: one key hammered, others paced"          -u 60  -r 60  -t 30s BurstUser PacedUser

echo
if [ "$status" -eq 0 ]; then echo "ALL SCENARIOS PASSED"; else echo "AT LEAST ONE SCENARIO FAILED"; fi
exit "$status"
