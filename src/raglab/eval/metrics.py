"""Ranking metrics, written out so each definition is explicit.

All functions take one query's ranked document ids (best first, no duplicates) and its
relevance judgements ``{doc_id: grade}``. A grade > 0 means relevant. Definitions follow
trec_eval / pytrec_eval as used by BEIR, and tests cross-check them against ``ranx``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

Judgements = dict[str, int]


def _relevant(qrels: Judgements) -> set[str]:
    return {d for d, g in qrels.items() if g > 0}


def recall_at_k(ranked: Sequence[str], qrels: Judgements, k: int) -> float:
    """Share of the relevant documents that appear in the top k."""
    rel = _relevant(qrels)
    if not rel:
        return 0.0
    return len(rel.intersection(ranked[:k])) / len(rel)


def precision_at_k(ranked: Sequence[str], qrels: Judgements, k: int) -> float:
    """Share of the top k that is relevant. Divides by k even if fewer were returned."""
    rel = _relevant(qrels)
    return sum(1 for d in ranked[:k] if d in rel) / k


def mrr_at_k(ranked: Sequence[str], qrels: Judgements, k: int) -> float:
    """1 / rank of the first relevant document, 0 if none is in the top k."""
    rel = _relevant(qrels)
    for rank, d in enumerate(ranked[:k], start=1):
        if d in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], qrels: Judgements, k: int) -> float:
    """Normalised discounted cumulative gain with linear gains (grade / log2(rank + 1)).

    The ideal ranking is built from *all* judged documents, so missing a relevant document
    that the retriever never returned is penalised.
    """
    dcg = sum(
        max(qrels.get(d, 0), 0) / math.log2(rank + 1) for rank, d in enumerate(ranked[:k], start=1)
    )
    ideal = sorted((g for g in qrels.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


METRICS: dict[str, Callable[[Sequence[str], Judgements, int], float]] = {
    "recall": recall_at_k,
    "precision": precision_at_k,
    "mrr": mrr_at_k,
    "ndcg": ndcg_at_k,
}


def parse_metric(spec: str) -> tuple[str, int]:
    """'ndcg@10' -> ('ndcg', 10)."""
    name, _, k = spec.partition("@")
    if name not in METRICS or not k.isdigit() or int(k) < 1:
        raise ValueError(f"bad metric {spec!r}; expected one of {sorted(METRICS)} plus @k")
    return name, int(k)


def evaluate(
    run: dict[str, list[str]], qrels: dict[str, Judgements], metrics: list[str]
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Score every judged query. Returns (mean per metric, per-query scores).

    A judged query missing from ``run`` scores 0 everywhere: failing to answer is a miss.
    """
    parsed = [(m, *parse_metric(m)) for m in metrics]
    per_query = {
        qid: {spec: METRICS[name](run.get(qid, []), judged, k) for spec, name, k in parsed}
        for qid, judged in qrels.items()
    }
    n = len(per_query) or 1
    means = {spec: sum(s[spec] for s in per_query.values()) / n for spec, _, _ in parsed}
    return means, per_query
