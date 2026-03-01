from __future__ import annotations

from typing import Any
import requests
import msgpack

from endee import Endee, Precision

from semantic_search.config import Settings


class EndeeSearchBackend:
    """Search backend implementation backed by the Endee vector database."""

    def __init__(self, settings: Settings) -> None:
        """Initialize Endee client settings and networking defaults."""
        self.settings = settings
        self.client = Endee(token=settings.endee_token) if settings.endee_token else Endee()
        if settings.endee_base_url:
            self.client.set_base_url(settings.endee_base_url)
        # Avoid proxy env vars for local/self-hosted endpoints.
        if hasattr(self.client, "session_manager"):
            self.client.session_manager.get_session().trust_env = False

    def _safe_list_indexes(self) -> list[Any]:
        """Return indexes from Endee, handling both SDK/API response variants."""
        try:
            raw = self.client.list_indexes()
        except Exception as sdk_exc:
            if not getattr(self.client, "base_url", None):
                raise RuntimeError(
                    "Endee base URL is not configured. Set ENDEE_BASE_URL "
                    "or ensure SDK defaults are valid."
                ) from sdk_exc

            headers: dict[str, str] = {}
            token = getattr(self.client, "token", None)
            if token:
                headers["Authorization"] = str(token)

            session = None
            try:
                session = requests.Session()
                session.trust_env = False
                response = session.get(
                    f"{self.client.base_url}/index/list",
                    headers=headers,
                    timeout=15,
                )
                response.raise_for_status()
                raw = []
                if response.content:
                    try:
                        raw = response.json()
                    except ValueError:
                        try:
                            raw = msgpack.unpackb(response.content, raw=False)
                        except Exception:
                            raw = []
            except Exception as http_exc:
                raise RuntimeError(
                    "Failed to list Endee indexes via SDK and HTTP fallback."
                ) from http_exc
            finally:
                if session is not None:
                    try:
                        session.close()
                    except Exception:
                        pass

        if isinstance(raw, dict):
            indexes = raw.get("indexes", [])
            return indexes if isinstance(indexes, list) else []
        if isinstance(raw, list):
            return raw
        return []

    def get_or_create_index(self, dimension: int) -> Any:
        """Return the configured index, creating it when missing."""
        name = self.settings.endee_index
        existing = self._safe_list_indexes()
        if any((item == name) or (isinstance(item, dict) and item.get("name") == name) for item in existing):
            return self.client.get_index(name=name)

        precision = (
            getattr(Precision, "FLOAT16", None)
            or getattr(Precision, "INT8D", None)
            or getattr(Precision, "INT8")
        )

        self.client.create_index(
            name=name,
            dimension=dimension,
            space_type="cosine",
            precision=precision,
        )
        return self.client.get_index(name=name)

    def list_indexes(self) -> list[dict[str, Any]]:
        """Return all indexes visible to the current Endee client."""
        return self._safe_list_indexes()
