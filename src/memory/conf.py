"""Settings — one BaseSettings, env-driven, MEMORY_ prefix."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MEMORY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    database_path: str = "./data/memory.db"

    # OpenAI / Azure OpenAI. The service supports both:
    #   - Plain OpenAI: set MEMORY_OPENAI_API_KEY (and optional model overrides).
    #   - Azure OpenAI: ALSO set MEMORY_AZURE_ENDPOINT + MEMORY_AZURE_API_VERSION;
    #     the helper uses AsyncAzureOpenAI and the model strings are deployment names.
    openai_api_key: str | None = None
    extraction_model: str = "gpt-4o-mini"
    embedding_model: str | None = "text-embedding-3-small"
    azure_endpoint: str | None = None         # e.g. https://example.openai.azure.com/
    azure_api_version: str | None = None      # e.g. 2025-01-01-preview

    default_recall_budget: int = 1024
    auth_token: str | None = None
    log_level: str = "INFO"
    # Hard cap on /turns body content size (sum of message contents) before we 413.
    max_request_chars: int = 200_000


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Test helper — drop the cached singleton so env changes are re-read."""
    global _settings
    _settings = None
