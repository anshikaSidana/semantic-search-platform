from __future__ import annotations

from typing import Any, Protocol


class SearchIndex(Protocol):
    """Protocol describing index operations needed by the search pipeline."""

    def upsert(self, payloads: list[dict[str, Any]]) -> Any:
        """Insert or update payloads in the target vector index."""
        ...

    def query(
        self, vector: list[float], top_k: int, filter: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        """Return top-k nearest neighbors for query vector and optional filter."""
        ...


class SearchBackend(Protocol):
    """Protocol for pluggable semantic search backends."""

    def get_or_create_index(self, dimension: int) -> SearchIndex:
        """Return an index with requested dimension, creating it if needed."""
        ...
