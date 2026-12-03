from __future__ import annotations

from raglab.embeddings import Embedder
from raglab.stores import VectorStore
from raglab.types import Hit


class DenseRetriever:
    def __init__(self, embedder: Embedder, store: VectorStore, name: str | None = None):
        self.name = name or f"dense:{embedder.name}"
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, k: int) -> list[Hit]:
        qvec = self.embedder.embed_queries([query])[0]
        return [Hit(cid, did, score) for cid, did, score in self.store.search(qvec, k)]
