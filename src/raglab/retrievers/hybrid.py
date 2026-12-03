"""Hybrid retrieval with Reciprocal Rank Fusion (Cormack et al., SIGIR 2009).

RRF scores each chunk by sum(1 / (k + rank)) over the input rankings. It uses ranks, not
raw scores, so BM25 scores (unbounded) and cosine similarities (-1..1) never need to be
calibrated against each other. k=60 is the value from the paper.
"""

from __future__ import annotations

from raglab.retrievers import Retriever
from raglab.types import Hit


def reciprocal_rank_fusion(
    rankings: list[list[Hit]], k: int = 60, weights: list[float] | None = None
) -> list[Hit]:
    weights = weights or [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    scores: dict[str, float] = {}
    doc_of: dict[str, str] = {}
    for ranking, w in zip(rankings, weights, strict=True):
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + w / (k + rank)
            doc_of[hit.chunk_id] = hit.doc_id
    # Ties are broken by chunk id so results are deterministic.
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [Hit(chunk_id=cid, doc_id=doc_of[cid], score=s) for cid, s in ordered]


class HybridRetriever:
    def __init__(
        self,
        retrievers: list[Retriever],
        rrf_k: int = 60,
        candidates: int = 100,
        weights: list[float] | None = None,
    ):
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.weights = weights

    def retrieve(self, query: str, k: int) -> list[Hit]:
        depth = max(k, self.candidates)
        rankings = [r.retrieve(query, depth) for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, k=self.rrf_k, weights=self.weights)[:k]
