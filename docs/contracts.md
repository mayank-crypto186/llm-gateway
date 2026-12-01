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