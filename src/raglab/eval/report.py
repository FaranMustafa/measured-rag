"""Render results/*.json as markdown tables and splice them into the README."""

from __future__ import annotations

import json
import re
from pathlib import Path

START, END = "<!-- results:start -->", "<!-- results:end -->"
COLUMNS = ["ndcg@10", "recall@10", "recall@100", "mrr@10"]


def load_results(results_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(results_dir.glob("*.json"))]


def render(results: list[dict]) -> str:
    by_dataset: dict[str, list[dict]] = {}
    for r in results:
        by_dataset.setdefault(r["dataset"], []).append(r)
    parts = []
    for dataset, rows in sorted(by_dataset.items()):
        rows.sort(key=lambda r: r["metrics"].get("ndcg@10", 0.0))
        n_q = rows[0]["n_queries"]
        parts.append(f"**{dataset}** ({rows[0]['n_documents']:,} documents, {n_q} test queries)\n")
        header = ["Experiment", "Retriever", *COLUMNS, "p50 ms", "p95 ms"]
        parts.append("| " + " | ".join(header) + " |")
        parts.append("|" + "|".join(["---"] * 2 + ["---:"] * (len(header) - 2)) + "|")
        best = {c: max(r["metrics"].get(c, 0.0) for r in rows) for c in COLUMNS}
        for r in rows:
            cells = [f"`{r['name']}`", r["retriever"]]
            for c in COLUMNS:
                v = r["metrics"].get(c)
                text = "–" if v is None else f"{v:.3f}"
                cells.append(f"**{text}**" if v is not None and v == best[c] else text)
            cells += [f"{r['latency_ms']['p50']:.1f}", f"{r['latency_ms']['p95']:.1f}"]
            parts.append("| " + " | ".join(cells) + " |")
        parts.append("")
    return "\n".join(parts).strip() + "\n"


def update_readme(readme: Path, table: str) -> None:
    text = readme.read_text()
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.S)
    if not pattern.search(text):
        raise ValueError(f"{readme} has no {START} ... {END} block")
    readme.write_text(pattern.sub(lambda _: f"{START}\n{table}{END}", text))
