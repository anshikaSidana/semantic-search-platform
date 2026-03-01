from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from semantic_search.config import Settings
from semantic_search.dataset import Document
from semantic_search.ingest import ingest_dataset


class _FakeEmbedder:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.dimension = 3

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(i), float(i + 1), float(i + 2)] for i, _ in enumerate(texts, start=1)]


class IngestTests(unittest.TestCase):
    def test_ingest_builds_payloads_and_upserts_in_batches(self) -> None:
        docs = [
            Document(id="1", title="Remote", text="Work policy", tags=["hr"], category="HR"),
            Document(id="2", title="Security", text="Rotate keys", tags=["security"], category="IT"),
            Document(id="3", title="Reviews", text="Two approvals", tags=["eng"], category="Engineering"),
        ]
        index = MagicMock()
        backend = MagicMock()
        backend.get_or_create_index.return_value = index
        settings = Settings(
            search_backend="endee",
            endee_base_url=None,
            endee_token=None,
            endee_index="internship_docs",
            embedding_model="dummy-model",
        )

        with (
            patch("semantic_search.ingest.load_documents", return_value=docs),
            patch("semantic_search.ingest.Embedder", _FakeEmbedder),
            patch("semantic_search.ingest.create_backend", return_value=backend),
            patch("semantic_search.ingest.track", side_effect=lambda x, description=None: x),
            patch("semantic_search.ingest.console.print"),
        ):
            ingest_dataset(data_path="unused.jsonl", batch_size=2, settings=settings)

        backend.get_or_create_index.assert_called_once_with(3)
        self.assertEqual(2, index.upsert.call_count)

        first_batch_payloads = index.upsert.call_args_list[0].args[0]
        self.assertEqual("1", first_batch_payloads[0]["id"])
        self.assertEqual("Remote", first_batch_payloads[0]["meta"]["title"])
        self.assertEqual("HR", first_batch_payloads[0]["filter"]["category"])


if __name__ == "__main__":
    unittest.main()
