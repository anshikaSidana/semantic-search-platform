from __future__ import annotations

import typer

from .config import load_settings
from .constants import DEFAULT_DATA_PATH, DEFAULT_DB_PATH, DEFAULT_TOP_K
from .ingest import ingest_dataset
from .production_ingest import (
    bootstrap_source_from_jsonl,
    enqueue_all_documents,
    print_queue_status,
    process_event_queue,
)
from .production_store import init_db
from .search import run_search

app = typer.Typer(add_completion=False, help="Semantic search using Endee as the vector database.")


@app.command()
def ingest(
    data_path: str = typer.Option(DEFAULT_DATA_PATH, help="Path to JSONL dataset"),
    batch_size: int = typer.Option(8, help="Batch size for embedding"),
) -> None:
    """Ingest documents from JSONL into the configured backend index."""
    settings = load_settings()
    ingest_dataset(data_path=data_path, batch_size=batch_size, settings=settings)


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    top_k: int = typer.Option(DEFAULT_TOP_K, help="Number of results"),
    category: str | None = typer.Option(None, help="Optional category filter"),
    tag: str | None = typer.Option(None, help="Optional tag filter"),
) -> None:
    """Execute semantic search for a query and print ranked matches."""
    settings = load_settings()
    run_search(query=query, top_k=top_k, settings=settings, category=category, tag=tag)


@app.command("init-db")
def init_db_command(
    db_path: str = typer.Option(DEFAULT_DB_PATH, help="Path to SQLite source database"),
) -> None:
    """Initialize source DB and ingestion queue tables."""
    init_db(db_path)
    typer.echo(f"Initialized database: {db_path}")


@app.command("sync-source")
def sync_source_command(
    data_path: str = typer.Option(DEFAULT_DATA_PATH, help="Path to JSONL source dataset"),
    db_path: str = typer.Option(DEFAULT_DB_PATH, help="Path to SQLite source database"),
    enqueue: bool = typer.Option(True, "--enqueue/--no-enqueue", help="Queue upsert events"),
) -> None:
    """Load JSONL into source DB and optionally queue events."""
    count = bootstrap_source_from_jsonl(data_path=data_path, db_path=db_path)
    typer.echo(f"Synced {count} documents to source DB: {db_path}")
    if enqueue:
        queued = enqueue_all_documents(db_path=db_path)
        typer.echo(f"Queued {queued} upsert events")
        print_queue_status(db_path)


@app.command("run-worker")
def run_worker_command(
    db_path: str = typer.Option(DEFAULT_DB_PATH, help="Path to SQLite source database"),
    batch_size: int = typer.Option(32, help="Number of events to claim per batch"),
    max_events: int = typer.Option(1000, help="Max events to process in this run"),
) -> None:
    """Process queued events and upsert vectors into Endee."""
    settings = load_settings()
    processed = process_event_queue(
        db_path=db_path,
        settings=settings,
        batch_size=batch_size,
        max_events=max_events,
    )
    typer.echo(f"Processed events: {processed}")
    print_queue_status(db_path)


if __name__ == "__main__":
    app()
