from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover - fallback for minimal environments
    def load_dotenv() -> None:
        return None

from .constants import DEFAULT_INDEX_NAME


@dataclass(frozen=True)
class Settings:
    """Runtime configuration loaded from environment variables."""

    search_backend: str
    endee_base_url: str | None
    endee_token: str | None
    endee_index: str
    embedding_model: str


def load_settings() -> Settings:
    """Load settings from environment variables and .env file."""
    load_dotenv()
    return Settings(
        search_backend=os.getenv("SEARCH_BACKEND", "endee").lower(),
        endee_base_url=os.getenv("ENDEE_BASE_URL") or None,
        endee_token=os.getenv("ENDEE_TOKEN") or None,
        endee_index=os.getenv("ENDEE_INDEX", DEFAULT_INDEX_NAME),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
    )
