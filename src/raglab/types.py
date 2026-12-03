from __future__ import annotations

from dataclasses import dataclass

# query_id -> {doc_id: relevance grade}; grade > 0 means relevant.
Qrels = dict[str, dict[str, int]]


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    text: str
    title: str = ""


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    doc_id: str
    text: str


@dataclass(frozen=True, slots=True)
class Hit:
    """One retrieved chunk. Retrievers return hits best-first."""

    chunk_id: str
    doc_id: str
    score: float


@dataclass(frozen=True, slots=True)
class Dataset:
    name: str
    corpus: list[Document]
    queries: dict[str, str]  # query_id -> text (only queries that have qrels)
    qrels: Qrels
