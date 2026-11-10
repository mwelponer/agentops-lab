
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AgentOps Lab"
    environment: str = "development"

    database_url: str
    redis_url: str

    llm_model: str = "openai/gpt-4.1-mini"
    llm_api_key: SecretStr | None = None
    llm_api_base: str | None = None


settings = Settings()
