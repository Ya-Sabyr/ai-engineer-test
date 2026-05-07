"""Settings — env-driven configuration.

Most variables use the MEMORY_ prefix (e.g. MEMORY_DATABASE_PATH). The two
exceptions are conventional names that any LLM-using process is likely to
already export — `OPENAI_API_KEY` and `AZURE_OPENAI_*`. We accept those as
fallbacks so the service can pick up an existing shell environment without
re-renaming everything to MEMORY_*.
"""

from __future__ import annotations

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MEMORY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    database_path: str = "./data/memory.db"

    # OpenAI / Azure OpenAI. Plain OpenAI: set OPENAI_API_KEY (or
    # MEMORY_OPENAI_API_KEY) — both are read. Azure: set those plus the two
    # AZURE_* fields below, and the helper switches to AsyncAzureOpenAI.
    openai_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("MEMORY_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    extraction_model: str = "gpt-4o-mini"
    embedding_model: str | None = "text-embedding-3-small"
    azure_endpoint: str | None = Field(
        default=None,
        validation_alias=AliasChoices("MEMORY_AZURE_ENDPOINT", "AZURE_OPENAI_ENDPOINT"),
    )
    azure_api_version: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "MEMORY_AZURE_API_VERSION", "AZURE_OPENAI_API_VERSION", "OPENAI_API_VERSION",
        ),
    )

    default_recall_budget: int = 1024
    auth_token: str | None = None
    log_level: str = "INFO"
    # Hard cap on /turns body content size (sum of every message's content
    # PLUS the JSON-serialised metadata) before we 413. Keeping metadata in
    # the budget is what stops a caller from tunnelling arbitrary payloads
    # through the metadata field.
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
