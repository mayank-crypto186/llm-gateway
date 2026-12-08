#!/usr/bin/env bash
# Basic checks against a running gateway.
# Usage: GATEWAY_KEY=... bash scripts/smoke_test.sh [base_url]
BASE="${1:-http://localhost:8000}"
fail=0

check() {  # name expected actual
  if [ "$2" = "$3" ]; then
    echo "PASS  $1"
  else
    echo "FAIL  $1 (expected $2, got $3)"
    fail=1
  fi
}

status() { curl -s -o /dev/null -w "%{http_code}" "$@"; }

BODY='{"model":"gemini-3.6-flash","messages":[{"role":"user","content":"hi"}]}'

check "health is open"       200 "$(status "$BASE/health")"
check "models without key"   401 "$(status "$BASE/v1/models")"
check "chat without key"     401 "$(status -X POST "$BASE/v1/chat/completions" -H "Content-Type: application/json" -d "$BODY")"
check "chat with bad key"    401 "$(status -X POST "$BASE/v1/chat/completions" -H "Authorization: Bearer not-a-real-key" -H "Content-Type: application/json" -d "$BODY")"

if [ -n "$GATEWAY_KEY" ]; then
  check "models with valid key" 200 "$(status "$BASE/v1/models" -H "Authorization: Bearer $GATEWAY_KEY")"
else
  echo "SKIP  authenticated checks (set GATEWAY_KEY to run them)"
fi

exit $fail