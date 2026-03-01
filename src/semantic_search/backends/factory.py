from __future__ import annotations

from typing import Callable

from semantic_search.backends.base import SearchBackend
from semantic_search.config import Settings


BackendBuilder = Callable[[Settings], SearchBackend]


class BackendRegistry:
    """Registry that resolves backend names to backend constructors."""

    def __init__(self) -> None:
        """Initialize an empty backend registry."""
        self._builders: dict[str, BackendBuilder] = {}

    def register(self, name: str, builder: BackendBuilder) -> None:
        """Register or replace a backend constructor for a backend name."""
        key = name.strip().lower()
        if not key:
            raise ValueError("Backend name must not be empty.")
        self._builders[key] = builder

    def create(self, settings: Settings) -> SearchBackend:
        """Create backend instance for configured settings."""
        key = settings.search_backend.strip().lower()
        try:
            builder = self._builders[key]
        except KeyError as exc:
            supported = ", ".join(sorted(self._builders)) or "<none>"
            raise ValueError(
                f"Unsupported SEARCH_BACKEND: {settings.search_backend}. "
                f"Supported backends: {supported}"
            ) from exc
        return builder(settings)

    def supported_backends(self) -> list[str]:
        """Return registered backend names sorted for deterministic diagnostics."""
        return sorted(self._builders)


def _build_endee(settings: Settings) -> SearchBackend:
    """Create the built-in Endee backend implementation."""
    from semantic_search.backends.endee import EndeeSearchBackend

    return EndeeSearchBackend(settings)


DEFAULT_BACKEND_REGISTRY = BackendRegistry()
DEFAULT_BACKEND_REGISTRY.register("endee", _build_endee)


def create_backend(settings: Settings) -> SearchBackend:
    """Create and return backend using the default registry."""
    return DEFAULT_BACKEND_REGISTRY.create(settings)
