from __future__ import annotations

import os


def _is_truthy(value: str | None) -> bool:
    """Return True when env-like values express an enabled flag."""
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Embedder:
    """Thin wrapper around SentenceTransformers used by the pipelines."""

    def __init__(self, model_name: str) -> None:
        """Initialize the embedding model."""
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        local_files_only = (
            _is_truthy(os.getenv("EMBEDDING_LOCAL_FILES_ONLY"))
            or _is_truthy(os.getenv("HF_HUB_OFFLINE"))
            or _is_truthy(os.getenv("TRANSFORMERS_OFFLINE"))
        )

        try:
            self._model = SentenceTransformer(
                model_name,
                local_files_only=local_files_only,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{model_name}'. "
                "If network access is restricted, set EMBEDDING_LOCAL_FILES_ONLY=1 "
                "and make sure the model is already cached locally."
            ) from exc

    @property
    def dimension(self) -> int:
        """Return embedding vector dimensionality."""
        return self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts into normalized vectors."""
        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]
