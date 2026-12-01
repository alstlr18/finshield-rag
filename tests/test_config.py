"""Smoke tests for FinShield AI configuration."""

from finshield import __version__
from finshield.config import Settings


def test_version_defined() -> None:
    assert __version__ == "0.1.0"


def test_default_settings_provider() -> None:
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "gemini"
    assert settings.embedding_provider == "gemini"
    assert settings.active_api_key_configured() is False


def test_api_key_detection() -> None:
    settings = Settings(_env_file=None, llm_provider="gemini", google_api_key="AIzaSyRealKeyExample")
    assert settings.active_api_key_configured() is True
