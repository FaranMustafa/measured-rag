"""Vector stores: exact in-memory search and pgvector (HNSW approximate search)."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class VectorStore(Protocol):
    def add(self, ids: list[str], doc_ids: list[str], texts: list[str], vecs: np.ndarray): ...

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, str, float]]:
        """Return (chunk_id, doc_id, cosine similarity), best first."""
        ...
