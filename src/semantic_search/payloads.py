from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class PayloadDocument(Protocol):
    """Protocol for document-like objects that can be converted to vector payloads."""

    id: str
    title: str
    text: str
    tags: list[str]
    category: str


@dataclass(frozen=True)
class VectorPayload:
    """Serializable payload that can be inserted into a vector index."""

    id: str
    vector: list[float]
    meta: dict[str, object]
    filter: dict[str, object]

    def as_dict(self) -> dict[str, object]:
        """Return payload in backend-agnostic dictionary form."""
        return {
            "id": self.id,
            "vector": self.vector,
            "meta": self.meta,
            "filter": self.filter,
        }


class DocumentPayloadBuilder:
    """Builds index payloads from source documents and computed vectors."""

    def build(self, document: PayloadDocument, vector: list[float]) -> dict[str, object]:
        """Build one backend payload for a single document/vector pair."""
        payload = VectorPayload(
            id=document.id,
            vector=vector,
            meta={
                "title": document.title,
                "text": document.text,
                "tags": document.tags,
                "category": document.category,
            },
            filter={
                "category": document.category,
                "tags": document.tags,
            },
        )
        return payload.as_dict()

    def build_batch(
        self,
        documents: list[PayloadDocument],
        vectors: list[list[float]],
    ) -> list[dict[str, object]]:
        """Build deterministic payload list from aligned documents and vectors."""
        payloads: list[dict[str, object]] = []
        for document, vector in zip(documents, vectors, strict=False):
            payloads.append(self.build(document, vector))
        return payloads
