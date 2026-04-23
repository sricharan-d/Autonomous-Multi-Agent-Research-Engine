"""
config/settings.py
Central pydantic-settings configuration. Reads from .env automatically.
"""
from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────────────
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    gemini_model: str = Field(default="gemini-1.5-flash")

    # ── Search ───────────────────────────────────────────────────────
    tavily_api_key: str = Field(default="", description="Tavily search API key")
    serper_api_key: str = Field(default="", description="Serper.dev fallback key")

    # ── Memory ───────────────────────────────────────────────────────
    use_redis: bool = Field(default=False)
    redis_url: str = Field(default="redis://localhost:6379/0")

    # ── Agent behaviour ──────────────────────────────────────────────
    max_iterations: int = Field(default=3, ge=1, le=10)
    search_max_results: int = Field(default=8, ge=1, le=20)
    research_rate_limit: float = Field(default=2.0, description="RPS")
    factcheck_rate_limit: float = Field(default=5.0, description="RPS")
    agent_max_retries: int = Field(default=3, ge=1, le=10)

    # ── Logging ──────────────────────────────────────────────────────
    log_level: str = Field(default="INFO")
    log_format: str = Field(default="json")

    # ── App ──────────────────────────────────────────────────────────
    app_env: str = Field(default="development")

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"


# Singleton — import `settings` everywhere
settings = Settings()
