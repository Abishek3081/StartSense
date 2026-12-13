"""BM25, normalized dense retrieval and reciprocal rank fusion."""
from collections import Counter
import math
import re
import numpy as np

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

class BM25:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = np.array([sum(c.values()) for c in self.counts], dtype=float)
        self.avg = max(float(self.lengths.mean()), 1.0)
        self.df = Counter()
        for count in self.counts:
            self.df.update(count.keys())

    def rank(self, query):
        n = len(self.chunks)
        scores = np.zeros(n)
        for term in set(tokenize(query)):
            df = self.df[term]
            if not df:
                continue
            idf = math.log(1 + (n - df + .5) / (df + .5))
            tf = np.array([c.get(term, 0) for c in self.counts], dtype=float)
            scores += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lengths / self.avg))
        return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]

def normalize(vectors):
    v = np.asarray(vectors, dtype=np.float32)
    if v.ndim != 2 or not np.isfinite(v).all():
        raise ValueError("Expected finite matrix of embedding vectors")
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero embedding vector")
    return v / norms

def dense_rank(vectors, query):
    q = normalize(np.asarray(query).reshape(1, -1))[0]
    v = normalize(vectors)
    if v.shape[1] != q.shape[0]:
        raise ValueError("Embedding dimensions do not match")
    scores = v @ q
    return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")]

def reciprocal_rank_fusion(rankings, k=60, depth=30):
    scores = {}
    for ranking in rankings:
        for rank, (i, _) in enumerate(ranking[:depth], 1):
            scores[i] = scores.get(i, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))

class Searcher:
    def __init__(self, chunks, vectors=None, embed=None):
        self.chunks = chunks
        self.lexical = BM25(chunks)
        self.vectors = vectors
        self.embed = embed

    def search(self, query, mode="bm25", limit=5):
        if not query.strip() or limit < 1:
            raise ValueError("Provide a nonempty query and positive limit")
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError("Unknown retrieval mode")
        lexical = self.lexical.rank(query) if mode != "dense" else []
        dense = []
        if mode != "bm25":
            if self.vectors is None or self.embed is None:
                raise ValueError("Build a semantic index before using dense or hybrid")
            dense = dense_rank(self.vectors, self.embed([query])[0])
        ranked = lexical if mode == "bm25" else dense if mode == "dense" else reciprocal_rank_fusion([lexical, dense], depth=max(30, limit))
        return [(self.chunks[i], s) for i, s in ranked[:limit]]
