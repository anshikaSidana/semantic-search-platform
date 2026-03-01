from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from semantic_search.config import Settings
from semantic_search.search import run_search


class _FakeEmbedder:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.dimension = 3

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class SearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(
            search_backend="endee",
            endee_base_url=None,
            endee_token=None,
            endee_index="internship_docs",
            embedding_model="dummy-model",
        )

    def test_run_search_with_filters(self) -> None:
        index = MagicMock()
        index.query.return_value = [{"similarity": 0.9, "meta": {"title": "A", "text": "B"}}]
        backend = MagicMock()
        backend.get_or_create_index.return_value = index

        with (
            patch("semantic_search.search.Embedder", _FakeEmbedder),
            patch("semantic_search.search.create_backend", return_value=backend),
            patch("semantic_search.search.print_results"),
        ):
            run_search(
                query="remote work policy",
                top_k=5,
                settings=self.settings,
                category="HR",
                tag="policy",
            )

        backend.get_or_create_index.assert_called_once_with(3)
        index.query.assert_called_once_with(
            vector=[0.1, 0.2, 0.3],
            top_k=5,
            filter=[{"category": {"$eq": "HR"}}, {"tags": {"$eq": "policy"}}],
        )

    def test_run_search_without_filters(self) -> None:
        index = MagicMock()
        index.query.return_value = []
        backend = MagicMock()
        backend.get_or_create_index.return_value = index

        with (
            patch("semantic_search.search.Embedder", _FakeEmbedder),
            patch("semantic_search.search.create_backend", return_value=backend),
            patch("semantic_search.search.print_results"),
        ):
            run_search(query="security", top_k=3, settings=self.settings)

        index.query.assert_called_once_with(vector=[0.1, 0.2, 0.3], top_k=3, filter=None)

    def test_run_search_rejects_empty_query(self) -> None:
        with self.assertRaises(ValueError):
            run_search(query="   ", top_k=3, settings=self.settings)

    def test_run_search_rejects_non_positive_top_k(self) -> None:
        with self.assertRaises(ValueError):
            run_search(query="security", top_k=0, settings=self.settings)

    def test_run_search_wraps_backend_query_errors(self) -> None:
        index = MagicMock()
        index.query.side_effect = RuntimeError("backend down")
        backend = MagicMock()
        backend.get_or_create_index.return_value = index

        with (
            patch("semantic_search.search.Embedder", _FakeEmbedder),
            patch("semantic_search.search.create_backend", return_value=backend),
        ):
            with self.assertRaises(RuntimeError):
                run_search(query="security", top_k=3, settings=self.settings)


if __name__ == "__main__":
    unittest.main()
