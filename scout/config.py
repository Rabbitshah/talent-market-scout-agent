"""Settings read from environment variables (.env). One place to tune the agent."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # LLM, written as "provider:model", e.g. "anthropic:claude-sonnet-5-5",
    # "openai:gpt-5.1" or "google_genai:gemini-3-pro". Parsed by init_chat_model.
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "anthropic:claude-sonnet-5-5"))
    # Optional second model, used only if the first one keeps returning malformed output.
    fallback_llm_model: str = field(default_factory=lambda: os.getenv("FALLBACK_LLM_MODEL", ""))

    adzuna_app_id: str = field(default_factory=lambda: os.getenv("ADZUNA_APP_ID", ""))
    adzuna_app_key: str = field(default_factory=lambda: os.getenv("ADZUNA_APP_KEY", ""))

    # Below this many relevant postings we broaden the search and fetch again.
    min_postings: int = field(default_factory=lambda: _int("SCOUT_MIN_POSTINGS", 30))
    # Stop fetching once we have this many unique postings (keeps API calls and cost bounded).
    target_postings: int = field(default_factory=lambda: _int("SCOUT_TARGET_POSTINGS", 250))
    max_fetch_retries: int = 2  # the spec says "at most twice"
    max_clarify_rounds: int = 2  # after this, proceed with stated assumptions
    max_tool_calls_per_round: int = field(default_factory=lambda: _int("SCOUT_MAX_TOOL_CALLS", 10))
    # Postings per LLM analysis batch. Batches run in parallel via the Send API.
    batch_size: int = field(default_factory=lambda: _int("SCOUT_BATCH_SIZE", 50))


def get_settings() -> Settings:
    return Settings()
