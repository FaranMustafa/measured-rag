import math
import random

import pytest
from ranx import Qrels, Run
from ranx import evaluate as ranx_evaluate

from raglab.eval.metrics import (
    evaluate,
    mrr_at_k,
    ndcg_at_k,
    parse_metric,
    precision_at_k,
    recall_at_k,
)


def test_recall_counts_relevant_found_over_all_relevant():
    assert recall_at_k(["a", "x", "b"], {"a": 1, "b": 1, "c": 1}, k=2) == pytest.approx(1 / 3)
    assert recall_at_k(["a", "x", "b"], {"a": 1, "b": 1, "c": 1}, k=3) == pytest.approx(2 / 3)


def test_zero_grade_is_not_relevant():
    assert recall_at_k(["a"], {"a": 0, "b": 1}, k=1) == 0.0
    assert mrr_at_k(["a", "b"], {"a": 0, "b": 1}, k=10) == 0.5


def test_precision_divides_by_k_even_when_fewer_returned():
    assert precision_at_k(["a"], {"a": 1}, k=10) == pytest.approx(0.1)


def test_mrr_is_reciprocal_of_first_relevant_rank():
    assert mrr_at_k(["x", "y", "a"], {"a": 1}, k=10) == pytest.approx(1 / 3)
    assert mrr_at_k(["x", "y", "a"], {"a": 1}, k=2) == 0.0


def test_ndcg_hand_computed_graded_example():
    # Retrieved: grade 1 at rank 1, grade 2 at rank 3. Ideal: 2 then 1.
    ranked = ["b", "x", "a"]
    qrels = {"a": 2, "b": 1}
    dcg = 1 / math.log2(2) + 2 / math.log2(4)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(ranked, qrels, k=10) == pytest.approx(dcg / idcg)


def test_ndcg_penalises_relevant_documents_never_retrieved():
    assert ndcg_at_k(["a"], {"a": 1, "b": 1}, k=10) < 1.0
    assert ndcg_at_k(["a", "b"], {"a": 1, "b": 1}, k=10) == pytest.approx(1.0)


def test_unanswered_query_scores_zero():
    means, per_query = evaluate({}, {"q1": {"a": 1}}, ["ndcg@10", "recall@10"])
    assert means == {"ndcg@10": 0.0, "recall@10": 0.0}
    assert per_query["q1"]["ndcg@10"] == 0.0


@pytest.mark.parametrize("bad", ["ndcg", "ndcg@0", "map@10", "recall@x"])
def test_parse_metric_rejects_bad_specs(bad):
    with pytest.raises(ValueError):
        parse_metric(bad)


def test_matches_ranx_on_random_runs():
    """Cross-check every metric against an independent implementation."""
    rng = random.Random(7)
    docs = [f"d{i}" for i in range(40)]
    qrels, run = {}, {}
    for q in range(60):
        qid = f"q{q}"
        judged = rng.sample(docs, rng.randint(1, 6))
        qrels[qid] = {d: rng.choice([1, 1, 2, 3]) for d in judged}
        ranked = rng.sample(docs, rng.randint(0, 30))
        run[qid] = ranked

    specs = ["ndcg@10", "ndcg@5", "recall@10", "recall@20", "precision@10", "mrr@10"]
    ours, _ = evaluate(run, qrels, specs)

    ranx_run = Run(
        {
            q: {d: float(len(r) - i) for i, d in enumerate(r)} or {"__none__": 0.0}
            for q, r in run.items()
        }
    )
    theirs = ranx_evaluate(Qrels(qrels), ranx_run, specs)
    for spec in specs:
        assert ours[spec] == pytest.approx(theirs[spec], abs=1e-9), spec
