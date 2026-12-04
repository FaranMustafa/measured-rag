"""Load BEIR-format datasets (corpus.jsonl, queries.jsonl, qrels/<split>.tsv).

BEIR (Thakur et al., 2021) is the standard zero-shot retrieval benchmark. Its datasets come
with human relevance labels, so the numbers this project reports can be checked against
published baselines.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import httpx

from raglab.types import Dataset, Document, Qrels

HF_BASE = "https://huggingface.co/datasets/BeIR"
HF_FILE = HF_BASE + "/{repo}/resolve/main/{path}"
BEIR_ZIP_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
DATA_DIR = Path("data")


def dataset_dir(name: str, root: Path = DATA_DIR) -> Path:
    return root / "beir" / name


def _get(url: str) -> bytes:
    resp = httpx.get(url, follow_redirects=True, timeout=120)
    resp.raise_for_status()
    return resp.content


def _from_huggingface(name: str, target: Path) -> None:
    """BEIR's official Hugging Face mirror: BeIR/<name> (parquet) + BeIR/<name>-qrels (tsv)."""
    import pyarrow.parquet as pq

    target.mkdir(parents=True, exist_ok=True)
    for part in ("corpus", "queries"):
        path = f"{part}/{part}-00000-of-00001.parquet"
        table = pq.read_table(io.BytesIO(_get(HF_FILE.format(repo=name, path=path))))
        with (target / f"{part}.jsonl").open("w") as f:
            for row in table.to_pylist():
                f.write(json.dumps(row) + "\n")
    (target / "qrels").mkdir(exist_ok=True)
    for split in ("test", "train", "dev"):
        try:
            data = _get(HF_FILE.format(repo=f"{name}-qrels", path=f"{split}.tsv"))
        except httpx.HTTPStatusError:
            continue  # not every dataset has every split
        (target / "qrels" / f"{split}.tsv").write_bytes(data)


def _from_zip(name: str, target: Path) -> None:
    """The original BEIR archive hosted by UKP (TU Darmstadt)."""
    payload = _get(BEIR_ZIP_URL.format(name=name))
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for member in zf.namelist():
            # Archives contain "<name>/..." entries; refuse anything that escapes the target.
            rel = Path(member).relative_to(name) if member.startswith(f"{name}/") else None
            if rel is None or ".." in rel.parts or member.endswith("/"):
                continue
            out = target / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(zf.read(member))


def download_beir(name: str, root: Path = DATA_DIR) -> Path:
    """Fetch a BEIR dataset into data/beir/<name>/. No-op if already present.

    Tries the Hugging Face mirror first, then the original zip. Local corpora such as
    ``django-docs`` are built from source instead (see ``raglab.corpora``).
    """
    target = dataset_dir(name, root)
    if (target / "corpus.jsonl").exists():
        return target
    from raglab.corpora import LOCAL_DATASETS

    if name in LOCAL_DATASETS:  # built from source, not downloaded (e.g. django-docs)
        LOCAL_DATASETS[name](target)
        return target
    errors = []
    for source in (_from_huggingface, _from_zip):
        try:
            source(name, target)
            return target
        except (httpx.HTTPError, OSError) as exc:
            errors.append(f"{source.__name__}: {exc}")
            (target / "corpus.jsonl").unlink(missing_ok=True)
    raise RuntimeError(f"could not download BEIR dataset {name!r}: " + "; ".join(errors))


def load_beir(path: Path, split: str = "test", name: str | None = None) -> Dataset:
    corpus = []
    with (path / "corpus.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            corpus.append(
                Document(id=str(row["_id"]), text=row["text"], title=row.get("title", ""))
            )

    qrels: Qrels = {}
    with (path / "qrels" / f"{split}.tsv").open() as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header: query-id, corpus-id, score
        for qid, did, score in reader:
            qrels.setdefault(qid, {})[did] = int(score)

    queries = {}
    with (path / "queries.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            qid = str(row["_id"])
            if qid in qrels:
                queries[qid] = row["text"]

    qrels = {qid: rels for qid, rels in qrels.items() if qid in queries}
    return Dataset(name=name or path.name, corpus=corpus, queries=queries, qrels=qrels)
