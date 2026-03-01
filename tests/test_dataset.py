from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from semantic_search.dataset import Document, iter_batches, load_documents


class DatasetTests(unittest.TestCase):
    def test_load_documents_and_defaults(self) -> None:
        content = "\n".join(
            [
                '{"id":"1","title":"Remote Work","text":"Policy text","tags":["policy"],"category":"HR"}',
                '{"id":"2","title":"Security","text":"Rotate keys"}',
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "docs.jsonl"
            path.write_text(content, encoding="utf-8")

            docs = load_documents(path)

        self.assertEqual(2, len(docs))
        self.assertEqual("HR", docs[0].category)
        self.assertEqual(["policy"], docs[0].tags)
        self.assertEqual("General", docs[1].category)
        self.assertEqual([], docs[1].tags)
        self.assertEqual("Remote Work\n\nPolicy text", docs[0].payload)

    def test_iter_batches(self) -> None:
        docs = [
            Document(id="1", title="a", text="x", tags=[], category="General"),
            Document(id="2", title="b", text="y", tags=[], category="General"),
            Document(id="3", title="c", text="z", tags=[], category="General"),
        ]

        batches = list(iter_batches(docs, 2))

        self.assertEqual(2, len(batches))
        self.assertEqual(["1", "2"], [doc.id for doc in batches[0]])
        self.assertEqual(["3"], [doc.id for doc in batches[1]])


if __name__ == "__main__":
    unittest.main()
