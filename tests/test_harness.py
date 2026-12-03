import json

import numpy as np
import pytest

from raglab.config import ExperimentConfig
from raglab.eval.compare import paired_randomization_test
from raglab.eval.harness import collapse_to_documents, run_experiment, save_result
from raglab.eval.report import END, START, render, update_readme
from raglab.types import Hit


def _cfg(**retriever) -> ExperimentConfig:
    return ExperimentConfig(
        name="toy-" + retriever["type"],
        dataset="toy",
        retriever=retriever,
        depth=10,
        metrics=["ndcg@10", "recall@10", "mrr@10"],
    )


def test_collapse_keeps_best_chunk_rank_per_document():
    hits = [Hit("a#1", "a", 3), Hit("b#0", "b", 2), Hit("a#0", "a", 1), Hit("c#0", "c", 0.5)]
    assert collapse_to_documents(hits) == ["a", "b", "c"]


@pytest.mark.parametrize(
    "retriever",
    [
        {"type": "bm25"},
        {"type": "dense", "embedder": "hashing-256"},
        {"type": "hybrid", "embedder": "hashing-256"},
    ],
)
def test_run_experiment_end_to_end(toy_dataset, retriever, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # embedding cache goes under tmp
    result = run_experiment(_cfg(**retriever), dataset=toy_dataset)
    assert result["n_queries"] == 4
    assert set(result["metrics"]) == {"ndcg@10", "recall@10", "mrr@10"}
    assert 0.0 <= result["metrics"]["ndcg@10"] <= 1.0
    assert set(result["per_query"]) == {"q1", "q2", "q3", "q4"}
    assert result["latency_ms"]["p95"] >= result["latency_ms"]["p50"] >= 0
    path = save_result(result, tmp_path / "results")
    assert json.loads(path.read_text())["name"] == result["name"]


def test_bm25_solves_the_toy_set(toy_dataset):
    result = run_experiment(_cfg(type="bm25"), dataset=toy_dataset)
    assert result["per_query"]["q2"]["mrr@10"] == 1.0
    assert result["gate"]["passed"]


def test_gate_fails_below_threshold(toy_dataset):
    cfg = _cfg(type="bm25")
    cfg.gate = {"ndcg@10": 1.01}
    result = run_experiment(cfg, dataset=toy_dataset)
    assert not result["gate"]["passed"]
    assert "ndcg@10" in result["gate"]["failures"]


def test_query_limit(toy_dataset):
    cfg = _cfg(type="bm25")
    cfg.query_limit = 2
    assert run_experiment(cfg, dataset=toy_dataset)["n_queries"] == 2


def test_randomization_test_detects_real_difference_and_not_noise():
    rng = np.random.default_rng(1)
    base = {f"q{i}": {"m": float(rng.uniform(0.2, 0.6))} for i in range(200)}
    better = {q: {"m": s["m"] + 0.1} for q, s in base.items()}
    noisy = {q: {"m": s["m"] + float(rng.normal(0, 0.05))} for q, s in base.items()}

    real = paired_randomization_test(base, better, "m", trials=2000)
    assert real.p_value < 0.01 and real.wins == 200 and real.delta == pytest.approx(0.1)
    assert paired_randomization_test(base, noisy, "m", trials=2000).p_value > 0.05


def test_report_renders_and_splices_into_readme(toy_dataset, tmp_path):
    results = [
        run_experiment(_cfg(type="bm25"), dataset=toy_dataset),
        run_experiment(_cfg(type="dense", embedder="hashing-256"), dataset=toy_dataset),
    ]
    table = render(results)
    assert "| `toy-bm25` |" in table and "p95 ms" in table
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{START}\nold\n{END}\noutro\n")
    update_readme(readme, table)
    text = readme.read_text()
    assert "old" not in text and "`toy-dense`" in text and text.endswith("outro\n")
