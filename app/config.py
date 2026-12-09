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

    # extra="ignore" so Person B's POSTGRES_* variables in .env don't cause errors
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()