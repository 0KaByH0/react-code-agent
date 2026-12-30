"""Settings from .env or environment variables (pydantic-settings)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""
    model_agent: str = "gpt-6-luna"
    model_cheap: str = "gpt-6-luna"

    repo_path: Path = Path("data/mirrors/react.git")
    repo_web_url: str = "https://github.com/facebook/react"
    default_ref: str = "main"

    # Limits for one question
    max_steps: int = 10
    max_input_tokens: int = 150_000
    timeout_s: float = 90.0

    # Maximum size of one tool result, in characters
    max_tool_output_chars: int = 8000

    # Telegram
    telegram_bot_token: str = ""
    telegram_bot_secret: str = ""

    # Queue, deduplication and conversation memory
    redis_url: str = "redis://localhost:6379"

    # Questions per user per day
    rate_limit_per_day: int = 20

    # Langfuse; tracing is off without keys
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"
    # HMAC key for Telegram ids sent to Langfuse. Empty = TELEGRAM_BOT_SECRET is used
    user_hash_key: str = ""

    @property
    def hash_key(self) -> str:
        return self.user_hash_key or self.telegram_bot_secret


@lru_cache
def get_settings() -> Settings:
    return Settings()
