from __future__ import annotations

import numpy as np


class MemoryVectorStore:
    """Exact (brute-force) cosine search. The ground truth that ANN indexes are measured against."""

    def __init__(self) -> None:
        self._ids: list[str] = []
        self._doc_ids: list[str] = []
        self._vecs = np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, ids: list[str], doc_ids: list[str], texts: list[str], vecs: np.ndarray) -> None:
        del texts  # not needed for search
        vecs = np.asarray(vecs, dtype=np.float32)
        self._vecs = vecs if not self._ids else np.vstack([self._vecs, vecs])
        self._ids.extend(ids)
        self._doc_ids.extend(doc_ids)

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, str, float]]:
        if not self._ids:
            return []
        scores = self._vecs @ np.asarray(query, dtype=np.float32).ravel()
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self._ids[i], self._doc_ids[i], float(scores[i])) for i in top]
