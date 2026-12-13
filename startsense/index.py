"""Persist source chunks and optional embeddings locally."""
from pathlib import Path
import json
import numpy as np
from .ingestion import Chunk, ingest
from .retrieval import Searcher, normalize

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def load_embedder(model_name):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device="cpu")
    def embed(texts):
        return model.encode(texts, batch_size=16, show_progress_bar=len(texts) > 16, convert_to_numpy=True, normalize_embeddings=True)
    return embed

def build(corpus, destination, semantic=False, model_name=DEFAULT_MODEL):
    chunks, skipped = ingest(corpus)
    path = Path(destination)
    path.mkdir(parents=True, exist_ok=True)
    vectors = None
    if semantic:
        embed = load_embedder(model_name)
        vectors = normalize(embed([c.text for c in chunks]))
        np.save(path / "vectors.npy", vectors, allow_pickle=False)
    else:
        (path / "vectors.npy").unlink(missing_ok=True)
    manifest = {"schema": 1, "model": model_name if semantic else None,
                "chunks": [c.as_dict() for c in chunks], "skipped": skipped}
    (path / "index.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest

def load(index_dir, semantic=False):
    path = Path(index_dir)
    manifest = json.loads((path / "index.json").read_text(encoding="utf-8"))
    if manifest["schema"] != 1:
        raise ValueError("Unsupported index version")
    chunks = [Chunk(**c) for c in manifest["chunks"]]
    if not semantic:
        return Searcher(chunks)
    if not manifest.get("model"):
        raise ValueError("Rebuild with --semantic first")
    vectors = np.load(path / "vectors.npy", allow_pickle=False)
    if len(vectors) != len(chunks):
        raise ValueError("Index is inconsistent; rebuild it")
    return Searcher(chunks, vectors, load_embedder(manifest["model"]))
