from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    groq_api_key: str = ""
    gemini_api_key: str = ""
    database_url: str = ""
    redis_url: str = "redis://localhost:6379/0"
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
    
        # Circuit breaker (per provider)
    breaker_enabled: bool = True
    breaker_failure_threshold: int = 5  # consecutive provider failures that open the circuit
    breaker_cooldown_seconds: float = 30.0  # how long the circuit stays open
    breaker_probe_lease_seconds: float = 90.0  # a lost half-open probe is replaced after this
    
    # extra="ignore" so Person B's POSTGRES_* variables in .env don't cause errors
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()