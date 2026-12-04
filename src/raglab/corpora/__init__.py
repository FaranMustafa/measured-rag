"""Domain corpora built locally into the BEIR layout, so the same harness can score them.

BEIR datasets are downloaded ready-made. These are built from source: the documents are
parsed from upstream files, and the queries and relevance labels come from a committed eval
set under ``evalsets/<name>/``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path


def _django_docs(target: Path) -> None:
    from raglab.corpora.django_docs import build

    build(target)


# dataset name -> builder writing corpus.jsonl, queries.jsonl and qrels/*.tsv into a directory
LOCAL_DATASETS: dict[str, Callable[[Path], None]] = {"django-docs": _django_docs}
