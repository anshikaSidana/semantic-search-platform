from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class SourceDocument:
    """Document stored in the source-of-truth database."""

    id: str
    title: str
    text: str
    tags: list[str]
    category: str

    @property
    def payload(self) -> str:
        """Return the text payload used for embedding."""
        return f"{self.title}\n\n{self.text}"


@dataclass(frozen=True)
class IngestionEvent:
    """Single queued ingestion event."""

    id: int
    doc_id: str
    event_type: str
    attempts: int


def _connect(db_path: str | Path) -> sqlite3.Connection:
    """Return a SQLite connection to the configured data store."""
    return sqlite3.connect(str(db_path))


@contextmanager
def _db_connection(db_path: str | Path):
    """Provide a connection that is always closed after use."""
    conn = _connect(db_path)
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: str | Path) -> None:
    """Create required source and event tables if they do not exist."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _db_connection(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                category TEXT NOT NULL,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ingestion_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                event_type TEXT NOT NULL CHECK (event_type IN ('upsert', 'delete')),
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'processing', 'done', 'failed')),
                attempts INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def upsert_document(db_path: str | Path, document: SourceDocument) -> None:
    """Insert or update a source document in the database."""
    with _db_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (id, title, text, tags_json, category, updated_at)
            VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                text = excluded.text,
                tags_json = excluded.tags_json,
                category = excluded.category,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                document.id,
                document.title,
                document.text,
                json.dumps(document.tags),
                document.category,
            ),
        )
        conn.commit()


def get_document(db_path: str | Path, doc_id: str) -> SourceDocument | None:
    """Fetch one source document by id."""
    with _db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, title, text, tags_json, category FROM documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
    if row is None:
        return None
    return SourceDocument(
        id=row[0],
        title=row[1],
        text=row[2],
        tags=list(json.loads(row[3])),
        category=row[4],
    )


def list_documents(db_path: str | Path) -> list[SourceDocument]:
    """List all source documents stored in the database."""
    with _db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, title, text, tags_json, category FROM documents ORDER BY id"
        ).fetchall()
    return [
        SourceDocument(
            id=row[0],
            title=row[1],
            text=row[2],
            tags=list(json.loads(row[3])),
            category=row[4],
        )
        for row in rows
    ]


def enqueue_events(
    db_path: str | Path,
    doc_ids: Iterable[str],
    event_type: str = "upsert",
) -> int:
    """Enqueue ingestion events for the provided document ids."""
    ids = list(doc_ids)
    if not ids:
        return 0
    with _db_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO ingestion_events (doc_id, event_type, status, attempts)
            VALUES (?, ?, 'pending', 0)
            """,
            [(doc_id, event_type) for doc_id in ids],
        )
        conn.commit()
    return len(ids)


def fetch_pending_events(db_path: str | Path, limit: int) -> list[IngestionEvent]:
    """Atomically claim pending events and return them for worker processing."""
    with _db_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, doc_id, event_type, attempts
            FROM ingestion_events
            WHERE status = 'pending'
            ORDER BY id
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        if not rows:
            return []

        event_ids = [row[0] for row in rows]
        placeholders = ",".join("?" for _ in event_ids)
        conn.execute(
            f"""
            UPDATE ingestion_events
            SET status = 'processing',
                updated_at = CURRENT_TIMESTAMP
            WHERE id IN ({placeholders})
            """,
            event_ids,
        )
        conn.commit()

    return [
        IngestionEvent(
            id=row[0],
            doc_id=row[1],
            event_type=row[2],
            attempts=row[3],
        )
        for row in rows
    ]


def mark_event_done(db_path: str | Path, event_id: int) -> None:
    """Mark an event as successfully processed."""
    with _db_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE ingestion_events
            SET status = 'done',
                attempts = attempts + 1,
                error = NULL,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (event_id,),
        )
        conn.commit()


def mark_event_failed(db_path: str | Path, event_id: int, error: str) -> None:
    """Mark an event as failed and return it to the pending queue."""
    with _db_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE ingestion_events
            SET status = 'pending',
                attempts = attempts + 1,
                error = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (error[:500], event_id),
        )
        conn.commit()


def queue_counts(db_path: str | Path) -> dict[str, int]:
    """Return counts for each queue status."""
    with _db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT status, COUNT(*) FROM ingestion_events GROUP BY status"
        ).fetchall()
    counts = {"pending": 0, "processing": 0, "done": 0, "failed": 0}
    for status, count in rows:
        counts[status] = int(count)
    return counts
