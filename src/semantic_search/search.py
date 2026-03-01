from __future__ import annotations

from typing import Callable

from .backends.factory import create_backend
from .backends.base import SearchBackend
from .config import Settings
from .embedder import Embedder
from .utils import print_results


class SearchService:
    """Service object responsible for query embedding and vector search execution."""

    def __init__(
        self,
        settings: Settings,
        backend_factory: Callable[[Settings], SearchBackend] | None = None,
        embedder_cls: type[Embedder] | None = None,
    ) -> None:
        """Initialize search dependencies with optional test-time overrides."""
        self.settings = settings
        self._backend_factory = backend_factory or create_backend
        self._embedder_cls = embedder_cls or Embedder

    @staticmethod
    def _build_filter(category: str | None, tag: str | None) -> list[dict[str, object]] | None:
        """Build backend filter object from optional category and tag fields."""
        if not category and not tag:
            return None
        filter_obj: list[dict[str, object]] = []
        if category:
            filter_obj.append({"category": {"$eq": category}})
        if tag:
            filter_obj.append({"tags": {"$eq": tag}})
        return filter_obj

    def run(
        self,
        query: str,
        top_k: int,
        category: str | None = None,
        tag: str | None = None,
    ) -> None:
        """Execute semantic search and print ranked results."""
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        embedder = self._embedder_cls(self.settings.embedding_model)
        backend = self._backend_factory(self.settings)
        index = backend.get_or_create_index(embedder.dimension)
        vector = embedder.embed([normalized_query])[0]
        filter_obj = self._build_filter(category=category, tag=tag)

        try:
            results = index.query(vector=vector, top_k=top_k, filter=filter_obj)
        except Exception as exc:
            raise RuntimeError(
                "Search query failed against vector index. Verify backend settings and index availability."
            ) from exc
        print_results(results)


def run_search(
    query: str,
    top_k: int,
    settings: Settings,
    category: str | None = None,
    tag: str | None = None,
) -> None:
    """Backward-compatible functional wrapper for search execution."""
    SearchService(settings=settings).run(
        query=query,
        top_k=top_k,
        category=category,
        tag=tag,
    )
