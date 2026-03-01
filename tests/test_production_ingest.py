from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from semantic_search.config import Settings
from semantic_search.production_ingest import (
    bootstrap_source_from_jsonl,
    enqueue_all_documents,
    print_queue_status,
    process_event_queue,
)
from semantic_search.production_store import enqueue_events, get_document, init_db, queue_counts


class _FakeEmbedder:
    """Deterministic embedder used for ingestion worker tests."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.dimension = 3

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class ProductionIngestTests(unittest.TestCase):
    """Tests for DB bootstrap and event-driven ingestion worker."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "queue.db"
        self.data_path = Path(self.tmpdir.name) / "docs.jsonl"
        self.data_path.write_text(
            "\n".join(
                [
                    '{"id":"doc1","title":"Remote Work","text":"Policy","tags":["hr"],"category":"HR"}',
                    '{"id":"doc2","title":"Security","text":"MFA required","tags":["security"],"category":"Security"}',
                ]
            ),
            encoding="utf-8",
        )
        self.settings = Settings(
            search_backend="endee",
            endee_base_url=None,
            endee_token=None,
            endee_index="internship_docs",
            embedding_model="dummy-model",
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_bootstrap_and_enqueue(self) -> None:
        """Load JSONL into source DB and queue all documents."""
        count = bootstrap_source_from_jsonl(self.data_path, self.db_path)
        self.assertEqual(2, count)
        doc = get_document(self.db_path, "doc1")
        assert doc is not None
        self.assertEqual("Remote Work", doc.title)

        queued = enqueue_all_documents(self.db_path)
        self.assertEqual(2, queued)
        counts = queue_counts(self.db_path)
        self.assertEqual(2, counts["pending"])

    def test_process_event_queue_upserts_payloads(self) -> None:
        """Worker should consume events and upsert vectors into index."""
        init_db(self.db_path)
        bootstrap_source_from_jsonl(self.data_path, self.db_path)
        enqueue_all_documents(self.db_path)

        index = MagicMock()
        backend = MagicMock()
        backend.get_or_create_index.return_value = index

        with (
            patch("semantic_search.production_ingest.Embedder", _FakeEmbedder),
            patch("semantic_search.production_ingest.create_backend", return_value=backend),
        ):
            processed = process_event_queue(
                db_path=self.db_path,
                settings=self.settings,
                batch_size=10,
                max_events=10,
            )

        self.assertEqual(2, processed)
        self.assertEqual(2, index.upsert.call_count)
        payload = index.upsert.call_args_list[0].args[0][0]
        self.assertIn("id", payload)
        self.assertIn("meta", payload)
        self.assertIn("filter", payload)

        counts = queue_counts(self.db_path)
        self.assertEqual(2, counts["done"])
        self.assertEqual(0, counts["pending"])

    def test_process_event_queue_delete_event_marks_done(self) -> None:
        """Delete events should complete without backend upsert."""
        init_db(self.db_path)
        enqueue_events(self.db_path, ["doc1"], event_type="delete")
        index = MagicMock()
        backend = MagicMock()
        backend.get_or_create_index.return_value = index

        with (
            patch("semantic_search.production_ingest.Embedder", _FakeEmbedder),
            patch("semantic_search.production_ingest.create_backend", return_value=backend),
        ):
            processed = process_event_queue(
                db_path=self.db_path,
                settings=self.settings,
                batch_size=10,
                max_events=10,
            )

        self.assertEqual(1, processed)
        index.upsert.assert_not_called()
        counts = queue_counts(self.db_path)
        self.assertEqual(1, counts["done"])
        self.assertEqual(0, counts["pending"])

    def test_process_event_queue_missing_doc_requeues_event(self) -> None:
        """Missing upsert doc should increment attempts and return event to pending."""
        init_db(self.db_path)
        enqueue_events(self.db_path, ["missing-doc"], event_type="upsert")

        with (
            patch("semantic_search.production_ingest.Embedder", _FakeEmbedder),
            patch("semantic_search.production_ingest.create_backend"),
        ):
            processed = process_event_queue(
                db_path=self.db_path,
                settings=self.settings,
                batch_size=10,
                max_events=10,
            )

        self.assertEqual(0, processed)
        counts = queue_counts(self.db_path)
        self.assertEqual(1, counts["pending"])
        self.assertEqual(0, counts["done"])

    def test_process_event_queue_no_events_skips_heavy_init(self) -> None:
        """No queue work should avoid backend/embedder initialization entirely."""
        init_db(self.db_path)
        with (
            patch("semantic_search.production_ingest.Embedder") as embedder_cls,
            patch("semantic_search.production_ingest.create_backend") as create_backend_fn,
        ):
            processed = process_event_queue(
                db_path=self.db_path,
                settings=self.settings,
                batch_size=10,
                max_events=10,
            )

        self.assertEqual(0, processed)
        embedder_cls.assert_not_called()
        create_backend_fn.assert_not_called()

    def test_print_queue_status_outputs_counts(self) -> None:
        """Queue status output should include all status counters."""
        init_db(self.db_path)
        with patch("semantic_search.production_ingest.console.print") as console_print:
            print_queue_status(self.db_path)

        console_print.assert_called_once()
        msg = console_print.call_args.args[0]
        self.assertIn("pending=0", msg)
        self.assertIn("processing=0", msg)
        self.assertIn("done=0", msg)
        self.assertIn("failed=0", msg)


if __name__ == "__main__":
    unittest.main()
