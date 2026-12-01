
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    DB_HOST: str = "localhost"
    DB_PORT: int = 5432
    DB_NAME: str = "knowflow"
    DB_USER: str = "postgres"
    DB_PASSWORD: str

    GEMINI_API_KEY: str

    QUERY_REWRITING_ENABLED: bool = False
    QUERY_REWRITE_TIMEOUT_MS: int = Field(default=5_000, ge=100, le=30_000)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
