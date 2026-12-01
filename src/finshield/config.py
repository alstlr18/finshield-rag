"""Application settings loaded from environment variables (.env)."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration supporting Gemini, OpenRouter, and OpenAI providers."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["gemini", "openrouter", "openai"] = Field(default="gemini")
    embedding_provider: Literal["gemini", "openai", "huggingface"] = Field(default="gemini")

    # Google Gemini (Google AI Studio)
    google_api_key: str = Field(default="")
    gemini_llm_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_embedding_model: str = Field(default="models/gemini-embedding-001")

    # OpenRouter (Open-weight & multi-model gateway)
    openrouter_api_key: str = Field(default="")
    openrouter_default_model: str = Field(default="google/gemini-2.0-flash-exp:free")

    # OpenAI (optional)
    openai_api_key: str = Field(default="")
    openai_llm_model: str = Field(default="gpt-4o-mini")
    openai_embedding_model: str = Field(default="text-embedding-3-small")

    # Paths
    data_dir: Path = Field(default=Path("./data"))
    chroma_persist_dir: Path = Field(default=Path("./chroma_db"))

    def active_api_key_configured(self) -> bool:
        """Check whether the currently selected LLM provider has an API key set."""
        key_map = {
            "gemini": self.google_api_key,
            "openrouter": self.openrouter_api_key,
            "openai": self.openai_api_key,
        }
        key = key_map[self.llm_provider].strip()
        return bool(key) and not key.startswith("your_")


def get_settings() -> Settings:
    """Return a freshly loaded Settings instance."""
    return Settings()
