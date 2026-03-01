from __future__ import annotations

import unittest

from semantic_search.backends.factory import BackendRegistry, create_backend
from semantic_search.config import Settings


class BackendFactoryTests(unittest.TestCase):
    def test_registry_register_and_supported_backends(self) -> None:
        registry = BackendRegistry()
        registry.register("dummy", lambda settings: object())
        self.assertEqual(["dummy"], registry.supported_backends())

    def test_registry_rejects_empty_name(self) -> None:
        registry = BackendRegistry()
        with self.assertRaises(ValueError):
            registry.register("", lambda settings: object())

    def test_unsupported_backend_raises(self) -> None:
        settings = Settings(
            search_backend="unknown",
            endee_base_url=None,
            endee_token=None,
            endee_index="internship_docs",
            embedding_model="dummy-model",
        )

        with self.assertRaisesRegex(ValueError, "Unsupported SEARCH_BACKEND"):
            create_backend(settings)


if __name__ == "__main__":
    unittest.main()
