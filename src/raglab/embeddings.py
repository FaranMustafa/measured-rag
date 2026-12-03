"""Text embedders. All return L2-normalised float32 matrices, so dot product == cosine.

Retrieval models are trained with different prefixes for queries and passages; using the
wrong one (or none) silently costs several nDCG points. Each known model's prefixes live in
``MODEL_PROMPTS`` so that experiment configs only name the model.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

import numpy as np

CACHE_DIR = Path("data/cache/embeddings")

# model name -> (query prefix, document prefix)
MODEL_PROMPTS: dict[str, tuple[str, str]] = {
    "BAAI/bge-small-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "BAAI/bge-base-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "intfloat/e5-small-v2": ("query: ", "passage: "),
    "intfloat/e5-base-v2": ("query: ", "passage: "),
    "sentence-transformers/all-MiniLM-L6-v2": ("", ""),
}


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_queries(self, texts: list[str]) -> np.ndarray: ...


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class SentenceTransformerEmbedder:
    def __init__(self, name: str, batch_size: int = 64, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        if name not in MODEL_PROMPTS:
            raise ValueError(f"unknown model {name!r}; add its prefixes to MODEL_PROMPTS")
        self.name = name
        self.batch_size = batch_size
        self._query_prefix, self._doc_prefix = MODEL_PROMPTS[name]
        self._model = SentenceTransformer(name, device=device)
        get_dim = getattr(self._model, "get_embedding_dimension", None) or (
            self._model.get_sentence_embedding_dimension
        )
        self.dim = get_dim()

    def _encode(self, texts: list[str], prefix: str, progress: bool) -> np.ndarray:
        vecs = self._model.encode(
            [prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=progress,
        )
        return _normalise(vecs)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self._doc_prefix, progress=len(texts) > 1000)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self._query_prefix, progress=False)


class HashingEmbedder:
    """Bag-of-words feature hashing. No model download: used by tests and as a floor."""

    _token = re.compile(r"\w\w+")

    def __init__(self, dim: int = 512):
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in self._token.findall(text.lower()):
                h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
                out[row, h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
        return _normalise(out)

    embed_documents = _embed
    embed_queries = _embed


def build_embedder(name: str) -> Embedder:
    if name.startswith("hashing"):
        dim = int(name.split("-", 1)[1]) if "-" in name else 512
        return HashingEmbedder(dim)
    return SentenceTransformerEmbedder(name)


def cached_document_embeddings(
    embedder: Embedder, ids: list[str], texts: list[str], cache_dir: Path = CACHE_DIR
) -> np.ndarray:
    """Embed documents once per (model, exact chunk set); later runs load from disk."""
    digest = hashlib.sha256()
    digest.update(embedder.name.encode())
    for i, t in zip(ids, texts, strict=True):
        digest.update(i.encode() + b"\0" + t.encode() + b"\1")
    path = cache_dir / f"{embedder.name.replace('/', '__')}-{digest.hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path)
    vecs = embedder.embed_documents(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vecs)
    return vecs
