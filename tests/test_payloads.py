from __future__ import annotations

import unittest

from semantic_search.dataset import Document
from semantic_search.payloads import DocumentPayloadBuilder


class PayloadBuilderTests(unittest.TestCase):
    """Tests for reusable document-to-vector payload construction."""

    def test_build_single_payload(self) -> None:
        doc = Document(
            id="doc-1",
            title="Remote Work",
            text="Policy details",
            tags=["hr"],
            category="HR",
        )
        payload = DocumentPayloadBuilder().build(doc, [0.1, 0.2, 0.3])
        self.assertEqual("doc-1", payload["id"])
        self.assertEqual("Remote Work", payload["meta"]["title"])
        self.assertEqual("HR", payload["filter"]["category"])

    def test_build_batch_payloads(self) -> None:
        docs = [
            Document(id="1", title="A", text="Text A", tags=["x"], category="General"),
            Document(id="2", title="B", text="Text B", tags=["y"], category="Security"),
        ]
        vectors = [[0.1, 0.2], [0.3, 0.4]]
        payloads = DocumentPayloadBuilder().build_batch(docs, vectors)
        self.assertEqual(2, len(payloads))
        self.assertEqual("1", payloads[0]["id"])
        self.assertEqual("2", payloads[1]["id"])


if __name__ == "__main__":
    unittest.main()
