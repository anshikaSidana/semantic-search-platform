from __future__ import annotations

from typing import Callable

try:
    from rich.progress import track
except ModuleNotFoundError:  # pragma: no cover - fallback for minimal environments

    def track(iterable, description: str | None = None):
        """Return iterable unchanged when Rich is unavailable."""
        return iterable

from .backends.factory import create_backend
from .backends.base import SearchBackend
from .config import Settings
from .dataset import load_documents, iter_batches
from .embedder import Embedder
from .payloads import DocumentPayloadBuilder
from .utils import console


class DatasetIngestionService:
    """Service object for dataset ingestion into the configured vector backend."""

    def __init__(
        self,
        settings: Settings,
        backend_factory: Callable[[Settings], SearchBackend] | None = None,
        embedder_cls: type[Embedder] | None = None,
        payload_builder: DocumentPayloadBuilder | None = None,
    ) -> None:
        """Initialize ingestion dependencies with test-friendly dependency injection."""
        self.settings = settings
        self._backend_factory = backend_factory or create_backend
        self._embedder_cls = embedder_cls or Embedder
        self._payload_builder = payload_builder or DocumentPayloadBuilder()

    def ingest(self, data_path: str, batch_size: int) -> int:
        """Embed documents and upsert them in batches; returns processed document count."""
        documents = load_documents(data_path)
        if not documents:
            console.print("No documents found.")
            return 0

        embedder = self._embedder_cls(self.settings.embedding_model)
        backend = self._backend_factory(self.settings)
        index = backend.get_or_create_index(embedder.dimension)

        console.print(
            f"Index: [bold]{self.settings.endee_index}[/bold] | Documents: {len(documents)} | "
            f"Embedding dim: {embedder.dimension}"
        )

        for batch in track(
            list(iter_batches(documents, batch_size)),
            description="Embedding & upserting",
        ):
            texts = [doc.payload for doc in batch]
            vectors = embedder.embed(texts)
            payloads = self._payload_builder.build_batch(batch, vectors)
            index.upsert(payloads)

        console.print("Ingestion complete.")
        return len(documents)


def ingest_dataset(data_path: str, batch_size: int, settings: Settings) -> None:
    """Backward-compatible functional wrapper for dataset ingestion."""
    DatasetIngestionService(settings=settings).ingest(
        data_path=data_path,
        batch_size=batch_size,
    )
