"""Search service: the retrieval pipeline from an experiment config, behind a FastAPI app.

RAGLAB_CONFIG=configs/scifact/hybrid-bge-small.yaml uv run uvicorn raglab.service:app
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query, Request
from pydantic import BaseModel

from raglab.chunking import chunk_documents
from raglab.config import ExperimentConfig
from raglab.datasets import dataset_dir, download_beir, load_beir
from raglab.pipeline import build_retriever
from raglab.retrievers import Retriever
from raglab.types import Chunk

DEFAULT_CONFIG = "configs/scifact/hybrid-bge-small.yaml"


class SearchService:
    def __init__(self, name: str, retriever: Retriever, chunks: list[Chunk], depth: int = 100):
        self.name = name
        self.retriever = retriever
        self.depth = depth
        self._chunks = {c.id: c for c in chunks}

    @classmethod
    def from_config(cls, cfg: ExperimentConfig) -> SearchService:
        path = dataset_dir(cfg.dataset)
        if not (path / "corpus.jsonl").exists():
            download_beir(cfg.dataset)
        ds = load_beir(path, split=cfg.split, name=cfg.dataset)
        chunks = chunk_documents(ds.corpus, cfg.chunking)
        return cls(cfg.name, build_retriever(cfg, chunks).retriever, chunks, cfg.depth)

    def search(self, query: str, k: int = 10) -> list[dict]:
        # Retrieve deep, then keep each document's best chunk, as the evaluation does.
        out, seen = [], set()
        for h in self.retriever.retrieve(query, max(k, self.depth)):
            if h.doc_id in seen:
                continue
            seen.add(h.doc_id)
            out.append(
                {
                    "chunk_id": h.chunk_id,
                    "doc_id": h.doc_id,
                    "score": h.score,
                    "text": self._chunks[h.chunk_id].text,
                }
            )
            if len(out) == k:
                break
        return out


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    score: float
    text: str


class SearchResponse(BaseModel):
    pipeline: str
    retriever: str
    query: str
    hits: list[SearchHit]


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = ExperimentConfig.from_yaml(os.environ.get("RAGLAB_CONFIG", DEFAULT_CONFIG))
    app.state.service = SearchService.from_config(cfg)
    yield


app = FastAPI(title="raglab", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/search", response_model=SearchResponse)
def search(
    request: Request, q: str = Query(min_length=1), k: int = Query(10, ge=1, le=100)
) -> SearchResponse:
    svc: SearchService = request.app.state.service
    return SearchResponse(
        pipeline=svc.name, retriever=svc.retriever.name, query=q, hits=svc.search(q, k)
    )
