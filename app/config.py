from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    groq_api_key: str = ""
    gemini_api_key: str = ""
    database_url: str = ""
    redis_url: str = "redis://localhost:6379/0"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    # extra="ignore" so Person B's POSTGRES_* variables in .env don't cause errors
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()