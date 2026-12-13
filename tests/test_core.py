import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from startsense.ingestion import ingest, chunk_text
from startsense.retrieval import Searcher, dense_rank, reciprocal_rank_fusion
from startsense.index import build, load
from startsense.evaluation import evaluate

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.chunks = chunk_text("database transaction rollback", "database.md") + chunk_text("image resize inference", "vision.md")

    def test_offsets(self):
        text = "  " + "hello world " * 100
        for c in chunk_text(text, "x.md"):
            self.assertEqual(text[c.start:c.end], c.text)
            self.assertLessEqual(len(c.text), 640)

    def test_unique_and_stable_ids(self):
        a = chunk_text("one two " * 200, "x.md")
        self.assertEqual(a, chunk_text("one two " * 200, "x.md"))
        self.assertEqual(len({c.id for c in a}), len(a))

    def test_bm25(self):
        s = Searcher(self.chunks)
        self.assertEqual(s.search("transaction")[0][0].source, "database.md")
        self.assertEqual(s.search("unseenword"), [])

    def test_dense(self):
        self.assertEqual(dense_rank(np.eye(2), [0, 1])[0][0], 1)

    def test_rrf(self):
        self.assertEqual(reciprocal_rank_fusion([[(0, 1), (1, .5)], [(1, 1)]])[0][0], 1)

    def test_hybrid(self):
        s = Searcher(self.chunks, np.eye(2), lambda _: np.array([[1., 0.]]))
        self.assertEqual(s.search("transaction", "hybrid")[0][0].source, "database.md")

    def test_index_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            corpus = Path(d)/"corpus"; corpus.mkdir()
            (corpus/"a.md").write_text("hello database", encoding="utf-8")
            (corpus/".env").write_text("secret", encoding="utf-8")
            index = Path(d)/"index"
            m = build(corpus, index)
            self.assertEqual(len(m["chunks"]), 1)
            self.assertEqual(load(index).search("database")[0][0].source, "a.md")

    def test_evaluation(self):
        result = evaluate(Searcher(self.chunks), [{"id":"q","question":"transaction","relevant_sources":["database.md"]}], ["bm25"], 1)
        self.assertEqual(result["modes"]["bm25"]["recall_at_k"], 1)

    def test_no_semantic_index(self):
        with self.assertRaises(ValueError):
            Searcher(self.chunks).search("database", "dense")

if __name__ == "__main__":
    unittest.main()
