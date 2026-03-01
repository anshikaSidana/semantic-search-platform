from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from semantic_search.production_store import (
    SourceDocument,
    enqueue_events,
    fetch_pending_events,
    get_document,
    init_db,
    list_documents,
    mark_event_done,
    mark_event_failed,
    queue_counts,
    upsert_document,
)


class ProductionStoreTests(unittest.TestCase):
    """Tests for SQLite source-of-truth and queue operations."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "store.db"
        init_db(self.db_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_document_upsert_and_read(self) -> None:
        """Upsert document content and read it back from source DB."""
        upsert_document(
            self.db_path,
            SourceDocument(
                id="doc1",
                title="Remote Work Policy",
                text="Work remotely up to 3 days.",
                tags=["hr", "policy"],
                category="HR",
            ),
        )
        doc = get_document(self.db_path, "doc1")
        assert doc is not None
        self.assertEqual("Remote Work Policy", doc.title)
        self.assertEqual(["hr", "policy"], doc.tags)
        self.assertEqual("HR", doc.category)

    def test_source_document_payload(self) -> None:
        """Payload should concatenate title and text for embeddings."""
        doc = SourceDocument(
            id="doc1",
            title="Remote Work Policy",
            text="Work remotely up to 3 days.",
            tags=["hr", "policy"],
            category="HR",
        )
        self.assertEqual("Remote Work Policy\n\nWork remotely up to 3 days.", doc.payload)

    def test_get_document_missing_returns_none(self) -> None:
        """Missing source document id should return None."""
        self.assertIsNone(get_document(self.db_path, "missing-id"))

    def test_enqueue_events_empty_input(self) -> None:
        """Empty event enqueue should no-op and return 0."""
        self.assertEqual(0, enqueue_events(self.db_path, [], event_type="upsert"))

    def test_enqueue_claim_and_mark_event(self) -> None:
        """Queue events, claim them, and track done/failed transitions."""
        queued = enqueue_events(self.db_path, ["doc1", "doc2"], event_type="upsert")
        self.assertEqual(2, queued)

        events = fetch_pending_events(self.db_path, limit=10)
        self.assertEqual(2, len(events))
        self.assertEqual("doc1", events[0].doc_id)
        self.assertEqual("doc2", events[1].doc_id)

        mark_event_done(self.db_path, events[0].id)
        mark_event_failed(self.db_path, events[1].id, "temporary issue")

        counts = queue_counts(self.db_path)
        self.assertEqual(1, counts["done"])
        self.assertEqual(1, counts["pending"])

    def test_fetch_pending_events_marks_events_processing(self) -> None:
        """Claiming events should transition them from pending to processing."""
        enqueue_events(self.db_path, ["doc1"], event_type="upsert")
        events = fetch_pending_events(self.db_path, limit=1)
        self.assertEqual(1, len(events))
        counts = queue_counts(self.db_path)
        self.assertEqual(0, counts["pending"])
        self.assertEqual(1, counts["processing"])

    def test_mark_event_failed_truncates_error(self) -> None:
        """Persisted queue error text should be truncated to safe length."""
        enqueue_events(self.db_path, ["doc1"], event_type="upsert")
        event = fetch_pending_events(self.db_path, limit=1)[0]
        long_error = "x" * 999
        mark_event_failed(self.db_path, event.id, long_error)

        with sqlite3.connect(str(self.db_path)) as conn:
            row = conn.execute(
                "SELECT attempts, error FROM ingestion_events WHERE id = ?",
                (event.id,),
            ).fetchone()
        assert row is not None
        self.assertEqual(1, row[0])
        self.assertEqual(500, len(row[1]))

    def test_list_documents_sorted(self) -> None:
        """Return source documents sorted by id for deterministic processing."""
        upsert_document(
            self.db_path,
            SourceDocument(id="b", title="B", text="B", tags=[], category="General"),
        )
        upsert_document(
            self.db_path,
            SourceDocument(id="a", title="A", text="A", tags=[], category="General"),
        )
        docs = list_documents(self.db_path)
        self.assertEqual(["a", "b"], [doc.id for doc in docs])


if __name__ == "__main__":
    unittest.main()
