from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from raglab.config import ExperimentConfig


def _cmd_download(args: argparse.Namespace) -> int:
    from raglab.datasets import download_beir

    for name in args.datasets:
        print(f"{name}: {download_beir(name)}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from raglab.eval.harness import run_experiment, save_result

    failed = False
    for path in args.configs:
        cfg = ExperimentConfig.from_yaml(path)
        if args.query_limit:
            cfg.query_limit = args.query_limit
        result = run_experiment(cfg)
        out = save_result(result, Path(args.out))
        m, lat = result["metrics"], result["latency_ms"]
        summary = "  ".join(f"{k}={v:.4f}" for k, v in m.items())
        print(f"{cfg.name:<28} {summary}  p50={lat['p50']:.1f}ms  -> {out}")
        if not result["gate"]["passed"]:
            failed = True
            for metric, f in result["gate"]["failures"].items():
                print(f"  GATE FAILED {metric}: {f['actual']} < {f['threshold']}", file=sys.stderr)
    return 1 if failed else 0


def _cmd_report(args: argparse.Namespace) -> int:
    from raglab.eval.report import load_results, render, update_readme

    table = render(load_results(Path(args.results)))
    if args.readme:
        update_readme(Path(args.readme), table)
        print(f"updated {args.readme}")
    else:
        print(table)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from raglab.eval.compare import paired_randomization_test

    a, b = (json.loads(Path(p).read_text()) for p in (args.a, args.b))
    for metric in args.metrics:
        c = paired_randomization_test(a["per_query"], b["per_query"], metric)
        verdict = "significant" if c.p_value < args.alpha else "not significant"
        print(
            f"{metric}: {a['name']} {c.mean_a:.4f} -> {b['name']} {c.mean_b:.4f} "
            f"(delta {c.delta:+.4f}, p={c.p_value:.4f}, {verdict} at alpha={args.alpha}); "
            f"B better on {c.wins}, worse on {c.losses}, tied on {c.ties} of {c.n} queries"
        )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    from raglab.service import SearchService

    service = SearchService.from_config(ExperimentConfig.from_yaml(args.config))
    for i, r in enumerate(service.search(args.query, args.k), start=1):
        print(f"{i:>2}. [{r['doc_id']}] {r['score']:.4f}  {r['text'][:140]!r}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="raglab", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("download", help="download BEIR datasets into data/beir/")
    p.add_argument("datasets", nargs="+")
    p.set_defaults(func=_cmd_download)

    p = sub.add_parser("eval", help="run experiment configs and write results/<name>.json")
    p.add_argument("configs", nargs="+")
    p.add_argument("--out", default="results")
    p.add_argument("--query-limit", type=int, default=None)
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser("report", help="render results as a markdown table")
    p.add_argument("--results", default="results")
    p.add_argument("--readme", help="splice the table into this README")
    p.set_defaults(func=_cmd_report)

    p = sub.add_parser("compare", help="paired significance test between two result files")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--metrics", nargs="+", default=["ndcg@10", "recall@100"])
    p.add_argument("--alpha", type=float, default=0.05)
    p.set_defaults(func=_cmd_compare)

    p = sub.add_parser("search", help="run one query against a config's retriever")
    p.add_argument("config")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)
    p.set_defaults(func=_cmd_search)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
