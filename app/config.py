from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal

class Settings(BaseSettings):
    groq_api_key: str = Field(default="", repr=False)
    gemini_api_key: str = Field(default="", repr=False)
    groq_api_keys: str | None = Field(default=None, repr=False)
    gemini_api_keys: str | None = Field(default=None, repr=False)
    groq_key_rpm: int | None = Field(default=None, gt=0, le=2**31 - 1)
    gemini_key_rpm: int | None = Field(default=None, gt=0, le=2**31 - 1)
    provider_key_strategy: Literal["least_loaded", "round_robin"] = "least_loaded"
    database_url: str = ""
    redis_url: str = "redis://localhost:6379/0"
    budget_fail_open: bool = True
    # Opt-in only for isolated fake-provider load tests.
    loadtest_fake_only: bool = False
    groq_base_url: str = "https://api.groq.com/openai/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    # Provider timeouts, in seconds. Override with env vars such as
    # PROVIDER_READ_TIMEOUT=30.
    provider_connect_timeout: float = 5.0
    provider_read_timeout: float = 60.0  # non-streaming: wait for the response
    provider_stream_read_timeout: float = 60.0  # streaming: max gap between chunks
    provider_write_timeout: float = 10.0
    provider_pool_timeout: float = 5.0
    # Retries (apply only to errors marked retryable)
    retry_max_retries: int = 2  # retries after the first attempt (3 attempts total)
    retry_base_delay: float = 0.5  # seconds; the backoff ceiling doubles each retry
    retry_max_delay: float = 8.0  # cap for one wait, and the longest Retry-After honored

    # Path to the model routing YAML. Empty means app/model_routes.yaml.
    model_routes_path: str = ""

    # Routing rules (app/routing_rules.yaml): pick a model tier from the content of a request.
    routing_rules_path: str = ""  # empty means app/routing_rules.yaml
    routing_enabled: bool = True  # false: a routed model always uses its default tier
    routing_allow_override: bool = True  # honour the X-Gateway-Route request header

    # Circuit breaker
    breaker_enabled: bool = True
    breaker_failure_threshold: int = 5
    breaker_cooldown_seconds: float = 30.0
    breaker_probe_lease_seconds: float = 90.0

    # Exact-match response cache (Redis). Only non-streaming requests that send a low
    # temperature are cached.
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600
    cache_max_temperature: float = 0.0  # highest temperature that is still cached
    cache_scope: Literal["key", "global"] = "key"  # per key (private) or shared by all keys
    cache_max_entry_bytes: int = 262_144
    cache_timeout_seconds: float = 0.25  # per Redis call; a slow Redis is bypassed, never waited for
    cache_max_ttl_seconds: int = 86_400  # upper bound for a per-request ttl, and for the default
    cache_allow_opt_in: bool = True  # honour the opt-in directive

    # Experimental semantic hook. No production model has been approved yet.
    semantic_cache_enabled: bool = False
    semantic_threshold: float = 0.95
    semantic_max_chars: int = 2000
    semantic_timeout_seconds: float = 0.25
    # Token counting. Provider-reported usage always wins; this encoding is only
    # used to estimate when a provider reports nothing. Empty disables tiktoken
    # (a character heuristic is used instead).
    token_encoding: str = "cl100k_base"

    # Path to the price table YAML. Empty means app/model_prices.yaml.
    prices_path: str = ""

    # Admin API (create, list, inspect and revoke gateway keys). Empty disables it.
    # Must be at least 32 characters. Generate one with:
    #   python -c "import secrets; print(secrets.token_urlsafe(32))"
    admin_token: str = ""

    # Usage logging (Postgres usage_logs, written in the background)
    usage_log_enabled: bool = True
    usage_log_queue_size: int = Field(default=10000, gt=0)
    usage_log_batch_size: int = Field(default=100, gt=0)
    usage_log_flush_interval: float = Field(
        default=1.0, gt=0, allow_inf_nan=False
    )
    # Retained completion text for streaming token estimates (UTF-8 bytes).
    # After this limit, use the full stream's byte count instead of buffering.
    usage_log_stream_buffer_bytes: int = Field(default=1_048_576, gt=0)

    # Ignore extra variables from .env
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
