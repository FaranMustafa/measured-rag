"""Build a retriever from an experiment config. Shared by the eval harness and the API."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cache

from raglab.config import ExperimentConfig, RetrieverConfig
from raglab.embeddings import Embedder, build_embedder, cached_document_embeddings
from raglab.retrievers import Retriever
from raglab.retrievers.bm25 import BM25Retriever
from raglab.retrievers.dense import DenseRetriever
from raglab.retrievers.hybrid import HybridRetriever
from raglab.stores.memory import MemoryVectorStore
from raglab.types import Chunk


@cache
def get_embedder(name: str) -> Embedder:
    return build_embedder(name)


@dataclass
class BuiltRetriever:
    retriever: Retriever
    embed_seconds: float  # 0 when embeddings came from the cache
    index_seconds: float


def _dense(rc: RetrieverConfig, chunks: list[Chunk], collection: str) -> tuple[Retriever, float]:
    if not rc.embedder:
        raise ValueError(f"retriever type {rc.type!r} needs an embedder")
    embedder = get_embedder(rc.embedder)
    t0 = time.perf_counter()
    vecs = cached_document_embeddings(embedder, [c.id for c in chunks], [c.text for c in chunks])
    embed_s = time.perf_counter() - t0

    ids, doc_ids, texts = (
        [c.id for c in chunks],
        [c.doc_id for c in chunks],
        [c.text for c in chunks],
    )
    if rc.store == "pgvector":
        from raglab.stores.pgvector import PgVectorStore

        store = PgVectorStore(collection, embedder.dim, ef_search=rc.hnsw_ef_search)
        if store.count() != len(chunks):
            store.reset()
            store.add(ids, doc_ids, texts, vecs)
    else:
        store = MemoryVectorStore()
        store.add(ids, doc_ids, texts, vecs)
    name = f"dense:{embedder.name}" + (":hnsw" if rc.store == "pgvector" else "")
    return DenseRetriever(embedder, store, name=name), embed_s


def build_retriever(cfg: ExperimentConfig, chunks: list[Chunk]) -> BuiltRetriever:
    rc = cfg.retriever
    collection = f"{cfg.dataset}_{cfg.chunking.slug()}_{rc.embedder or ''}"
    t0 = time.perf_counter()
    embed_s = 0.0
    if rc.type == "bm25":
        retriever: Retriever = BM25Retriever(chunks)
    elif rc.type == "dense":
        retriever, embed_s = _dense(rc, chunks, collection)
    else:
        dense, embed_s = _dense(rc, chunks, collection)
        retriever = HybridRetriever(
            [BM25Retriever(chunks), dense],
            rrf_k=rc.rrf_k,
            candidates=rc.candidates,
            weights=rc.weights,
        )
    total = time.perf_counter() - t0
    return BuiltRetriever(retriever, embed_seconds=embed_s, index_seconds=total - embed_s)
