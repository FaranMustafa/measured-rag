"""Run one experiment end to end and write a results JSON.

Retrieval happens at chunk level, but BEIR judges documents, so the ranked chunk list is
collapsed to documents: each document takes the rank of its best chunk (MaxP).
Latency is wall-clock per query, one query at a time, including query embedding. It is
what a user of the service would wait for retrieval, not batch throughput.
"""

from __future__ import annotations

import json
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from raglab.chunking import chunk_documents
from raglab.config import ExperimentConfig
from raglab.datasets import DATA_DIR, dataset_dir, download_beir, load_beir
from raglab.eval.metrics import evaluate
from raglab.pipeline import build_retriever
from raglab.types import Dataset, Hit

RESULTS_DIR = Path("results")


def collapse_to_documents(hits: list[Hit]) -> list[str]:
    seen: set[str] = set()
    ranked = []
    for h in hits:
        if h.doc_id not in seen:
            seen.add(h.doc_id)
            ranked.append(h.doc_id)
    return ranked


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


def run_experiment(
    cfg: ExperimentConfig, dataset: Dataset | None = None, data_root: Path = DATA_DIR
) -> dict:
    if dataset is None:
        path = dataset_dir(cfg.dataset, data_root)
        if not (path / "corpus.jsonl").exists():
            download_beir(cfg.dataset, data_root)
        dataset = load_beir(path, split=cfg.split, name=cfg.dataset)

    chunks = chunk_documents(dataset.corpus, cfg.chunking)
    built = build_retriever(cfg, chunks)
    retriever = built.retriever

    qids = sorted(dataset.queries)[: cfg.query_limit]
    retriever.retrieve(dataset.queries[qids[0]], cfg.depth)  # warm-up, not timed

    run: dict[str, list[str]] = {}
    latencies_ms: list[float] = []
    for qid in qids:
        t0 = time.perf_counter()
        hits = retriever.retrieve(dataset.queries[qid], cfg.depth)
        latencies_ms.append((time.perf_counter() - t0) * 1000)
        run[qid] = collapse_to_documents(hits)

    qrels = {q: dataset.qrels[q] for q in qids}
    means, per_query = evaluate(run, qrels, cfg.metrics)

    failures = {
        m: {"threshold": t, "actual": means.get(m)}
        for m, t in cfg.gate.items()
        if means.get(m) is None or means[m] < t
    }
    return {
        "name": cfg.name,
        "description": cfg.description,
        "dataset": cfg.dataset,
        "retriever": retriever.name,
        "config": cfg.model_dump(),
        "n_queries": len(qids),
        "n_documents": len(dataset.corpus),
        "n_chunks": len(chunks),
        "metrics": means,
        "latency_ms": {
            "p50": statistics.median(latencies_ms),
            "p95": _percentile(latencies_ms, 95),
            "mean": statistics.fmean(latencies_ms),
        },
        "build_seconds": {"embed": built.embed_seconds, "index": built.index_seconds},
        "gate": {"passed": not failures, "failures": failures},
        "per_query": per_query,
        "run": {q: docs[:10] for q, docs in run.items()},
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "system": platform.system(),
        },
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def save_result(result: dict, out_dir: Path = RESULTS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['name']}.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=False) + "\n")
    return path
