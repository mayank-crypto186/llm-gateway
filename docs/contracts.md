# Contracts (agreed Day 1)

## Provider interface
See app/providers/base.py. Owner: Person A.
- chat(req) -> ChatCompletionResponse
- stream(req) -> async iterator of ChatCompletionChunk
- health() -> bool
- Errors raised as ProviderError(status_code, code, message, retryable)

## Redis key names
- rl:{api_key_id}        rate limit bucket (Person B)
- budget:{api_key_id}:{yyyymmdd}   daily spend (Person B)
- cb:{provider}          circuit breaker state (Person A)
- cache:exact:{hash}     exact-match cache (Person A)
- cache:sem:{id}         semantic cache entries (Person A)

## Postgres schema
api_keys: id, key_hash, name, created_at, revoked, rpm_limit, daily_budget, monthly_budget
usage_logs: id, key_id, request_id, model, provider, prompt_tokens, completion_tokens,
            cost, latency_ms, cache_hit, status, created_at

## Provider error normalization
Adapters raise ProviderError(status_code, code, message, retryable, provider, upstream_status).

| Situation | status | code | type | retryable |
|---|---|---|---|---|
| Provider 401/403 (our key is bad) | 502 | provider_auth_error | api_error | no |
| Provider 429 | 429 | provider_rate_limited | rate_limit_error | yes |
| Provider 5xx | 502 | provider_error | api_error | yes |
| Provider 408/504 or network timeout | 504 | provider_timeout | timeout_error | yes |
| Connection failure | 502 | provider_unreachable | api_error | yes |
| Provider 4xx (other) | same | provider_bad_request | invalid_request_error | no (409 yes) |
| Stream ended early | 502 | stream_truncated | api_error | no |
| Unsupported input (image, tool role, n>1) | 400 | unsupported_* | invalid_request_error | no |

Client body: {"error": {"message", "type", "code", "provider"}} (provider omitted when unknown).
Timeouts (env vars, seconds): PROVIDER_CONNECT_TIMEOUT=5, PROVIDER_READ_TIMEOUT=60,
PROVIDER_STREAM_READ_TIMEOUT=60 (max gap between chunks), PROVIDER_WRITE_TIMEOUT=10,
PROVIDER_POOL_TIMEOUT=5.