from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Document:
    """Represents a single document in the corpus."""

    id: str
    title: str
    text: str
    tags: list[str]
    category: str

    @property
    def payload(self) -> str:
        """Return the text payload used for embedding."""
        return f"{self.title}\n\n{self.text}"


def load_documents(path: str | Path) -> list[Document]:
    """Load documents from a JSONL file."""
    path = Path(path)
    docs: list[Document] = []

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            data = json.loads(line)
            docs.append(
                Document(
                    id=data["id"],
                    title=data["title"],
                    text=data["text"],
                    tags=list(data.get("tags", [])),
                    category=data.get("category", "General"),
                )
            )

    return docs


def iter_batches(items: list[Document], batch_size: int) -> Iterable[list[Document]]:
    """Yield items in fixed-size batches."""
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]
