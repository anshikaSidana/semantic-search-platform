from __future__ import annotations

from pathlib import Path
from typing import Callable

from .backends.factory import create_backend
from .backends.base import SearchBackend
from .config import Settings
from .dataset import load_documents
from .embedder import Embedder
from .payloads import DocumentPayloadBuilder
from .production_store import (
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
from .utils import console


class ProductionIngestionService:
    """Service that manages source synchronization and queue-based ingestion."""

    def __init__(
        self,
        settings: Settings,
        backend_factory: Callable[[Settings], SearchBackend] | None = None,
        embedder_cls: type[Embedder] | None = None,
        payload_builder: DocumentPayloadBuilder | None = None,
    ) -> None:
        """Initialize service with injectable dependencies for future extensibility."""
        self.settings = settings
        self._backend_factory = backend_factory or create_backend
        self._embedder_cls = embedder_cls or Embedder
        self._payload_builder = payload_builder or DocumentPayloadBuilder()

    @staticmethod
    def bootstrap_source_from_jsonl(data_path: str | Path, db_path: str | Path) -> int:
        """Load a JSONL source snapshot into the source database."""
        init_db(db_path)
        documents = load_documents(data_path)
        for doc in documents:
            upsert_document(
                db_path,
                SourceDocument(
                    id=doc.id,
                    title=doc.title,
                    text=doc.text,
                    tags=doc.tags,
                    category=doc.category,
                ),
            )
        return len(documents)

    @staticmethod
    def enqueue_all_documents(db_path: str | Path) -> int:
        """Enqueue upsert events for all source documents."""
        documents = list_documents(db_path)
        return enqueue_events(db_path, [doc.id for doc in documents], event_type="upsert")

    @staticmethod
    def print_queue_status(db_path: str | Path) -> None:
        """Print current queue statistics for local operations."""
        counts = queue_counts(db_path)
        console.print(
            "Queue status | "
            f"pending={counts['pending']} "
            f"processing={counts['processing']} "
            f"done={counts['done']} "
            f"failed={counts['failed']}"
        )

    def process_event_queue(
        self,
        db_path: str | Path,
        batch_size: int = 32,
        max_events: int = 1000,
    ) -> int:
        """Process pending ingestion events and upsert vectors into configured backend."""
        processed = 0
        attempted = 0
        index = None
        embedder = None

        while attempted < max_events:
            remaining = max_events - attempted
            events = fetch_pending_events(db_path, min(batch_size, remaining))
            if not events:
                break
            attempted += len(events)

            if embedder is None:
                embedder = self._embedder_cls(self.settings.embedding_model)
            if index is None:
                backend = self._backend_factory(self.settings)
                index = backend.get_or_create_index(embedder.dimension)

            for event in events:
                try:
                    if event.event_type == "delete":
                        mark_event_done(db_path, event.id)
                        processed += 1
                        continue

                    doc = get_document(db_path, event.doc_id)
                    if doc is None:
                        raise ValueError(f"Document not found for id={event.doc_id}")

                    vector = embedder.embed([doc.payload])[0]
                    payload = self._payload_builder.build(doc, vector)
                    index.upsert([payload])
                    mark_event_done(db_path, event.id)
                    processed += 1
                except Exception as exc:  # pragma: no cover - error path is unit-tested
                    mark_event_failed(db_path, event.id, str(exc))

        return processed


def bootstrap_source_from_jsonl(data_path: str | Path, db_path: str | Path) -> int:
    """Backward-compatible wrapper for source bootstrap."""
    return ProductionIngestionService.bootstrap_source_from_jsonl(
        data_path=data_path,
        db_path=db_path,
    )


def enqueue_all_documents(db_path: str | Path) -> int:
    """Backward-compatible wrapper for bulk enqueue."""
    return ProductionIngestionService.enqueue_all_documents(db_path=db_path)


def process_event_queue(
    db_path: str | Path,
    settings: Settings,
    batch_size: int = 32,
    max_events: int = 1000,
) -> int:
    """Backward-compatible wrapper for event queue processing."""
    service = ProductionIngestionService(settings=settings)
    return service.process_event_queue(
        db_path=db_path,
        batch_size=batch_size,
        max_events=max_events,
    )


def print_queue_status(db_path: str | Path) -> None:
    """Backward-compatible wrapper for queue status printing."""
    ProductionIngestionService.print_queue_status(db_path=db_path)
