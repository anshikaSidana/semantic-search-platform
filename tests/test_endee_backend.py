from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from semantic_search.backends.endee import EndeeSearchBackend
from semantic_search.config import Settings


def _settings() -> Settings:
    """Build settings used by backend unit tests."""
    return Settings(
        search_backend="endee",
        endee_base_url="http://127.0.0.1:8080/api/v1",
        endee_token="",
        endee_index="internship_docs",
        embedding_model="dummy-model",
    )


class EndeeBackendTests(unittest.TestCase):
    """Tests for Endee backend compatibility and fallback behavior."""

    def test_get_or_create_uses_existing_index(self) -> None:
        """Skip creation when target index already exists."""
        client = MagicMock()
        client.list_indexes.return_value = [{"name": "internship_docs"}]
        client.get_index.return_value = "existing-index"
        session = SimpleNamespace(trust_env=True)
        client.session_manager.get_session.return_value = session

        with patch("semantic_search.backends.endee.Endee", return_value=client):
            backend = EndeeSearchBackend(_settings())
            result = backend.get_or_create_index(384)

        self.assertEqual("existing-index", result)
        client.create_index.assert_not_called()
        client.get_index.assert_called_once_with(name="internship_docs")
        self.assertFalse(session.trust_env)

    def test_get_or_create_uses_precision_fallback(self) -> None:
        """Use INT8D fallback when FLOAT16 is unavailable."""
        client = MagicMock()
        client.list_indexes.return_value = []
        client.get_index.return_value = "new-index"
        session = SimpleNamespace(trust_env=True)
        client.session_manager.get_session.return_value = session

        precision = SimpleNamespace(FLOAT16=None, INT8D="INT8D", INT8="INT8")
        with (
            patch("semantic_search.backends.endee.Endee", return_value=client),
            patch("semantic_search.backends.endee.Precision", precision),
        ):
            backend = EndeeSearchBackend(_settings())
            result = backend.get_or_create_index(384)

        self.assertEqual("new-index", result)
        client.create_index.assert_called_once_with(
            name="internship_docs",
            dimension=384,
            space_type="cosine",
            precision="INT8D",
        )

    def test_safe_list_indexes_normalizes_dict_response(self) -> None:
        """Normalize SDK dict responses with an indexes field."""
        client = MagicMock()
        client.list_indexes.return_value = {"indexes": [{"name": "idx-a"}, {"name": "idx-b"}]}
        session = SimpleNamespace(trust_env=True)
        client.session_manager.get_session.return_value = session

        with patch("semantic_search.backends.endee.Endee", return_value=client):
            backend = EndeeSearchBackend(_settings())
            indexes = backend.list_indexes()

        self.assertEqual([{"name": "idx-a"}, {"name": "idx-b"}], indexes)

    def test_safe_list_indexes_falls_back_to_http_json(self) -> None:
        """Use HTTP list endpoint when SDK list_indexes raises."""
        client = MagicMock()
        client.list_indexes.side_effect = RuntimeError("sdk failure")
        client.base_url = "http://127.0.0.1:8080/api/v1"
        client.token = ""
        session = SimpleNamespace(trust_env=True)
        client.session_manager.get_session.return_value = session

        response = MagicMock()
        response.content = b'{"indexes":[{"name":"fallback-json"}]}'
        response.json.return_value = {"indexes": [{"name": "fallback-json"}]}

        http_session = MagicMock()
        http_session.get.return_value = response

        with (
            patch("semantic_search.backends.endee.Endee", return_value=client),
            patch("semantic_search.backends.endee.requests.Session", return_value=http_session),
        ):
            backend = EndeeSearchBackend(_settings())
            indexes = backend.list_indexes()

        self.assertEqual([{"name": "fallback-json"}], indexes)
        http_session.get.assert_called_once()

    def test_safe_list_indexes_falls_back_to_http_msgpack(self) -> None:
        """Decode msgpack response when HTTP json decoding fails."""
        client = MagicMock()
        client.list_indexes.side_effect = RuntimeError("sdk failure")
        client.base_url = "http://127.0.0.1:8080/api/v1"
        client.token = ""
        session = SimpleNamespace(trust_env=True)
        client.session_manager.get_session.return_value = session

        response = MagicMock()
        response.content = b"msgpack-bytes"
        response.json.side_effect = ValueError("not json")

        http_session = MagicMock()
        http_session.get.return_value = response

        with (
            patch("semantic_search.backends.endee.Endee", return_value=client),
            patch("semantic_search.backends.endee.requests.Session", return_value=http_session),
            patch(
                "semantic_search.backends.endee.msgpack.unpackb",
                return_value={"indexes": [{"name": "fallback-msgpack"}]},
            ),
        ):
            backend = EndeeSearchBackend(_settings())
            indexes = backend.list_indexes()

        self.assertEqual([{"name": "fallback-msgpack"}], indexes)

    def test_safe_list_indexes_requires_base_url_on_sdk_failure(self) -> None:
        """Raise a clear error when fallback URL is unavailable."""
        client = MagicMock()
        client.list_indexes.side_effect = RuntimeError("sdk failure")
        client.base_url = None
        client.token = ""
        session = SimpleNamespace(trust_env=True)
        client.session_manager.get_session.return_value = session

        with patch("semantic_search.backends.endee.Endee", return_value=client):
            backend = EndeeSearchBackend(_settings())
            with self.assertRaises(RuntimeError):
                backend.list_indexes()


if __name__ == "__main__":
    unittest.main()
