"""Search and answer service: the retrieval pipeline from an experiment config, behind a
FastAPI app. ``/search`` returns ranked passages; ``/query`` has Claude answer from them, with
citations (see ``raglab.generation``).

RAGLAB_CONFIG=configs/scifact/hybrid-bge-small.yaml uv run uvicorn raglab.service:app
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from raglab.chunking import chunk_documents
from raglab.config import ExperimentConfig
from raglab.datasets import dataset_dir, download_beir, load_beir
from raglab.generation import Answer, Answerer, GenerationUnavailable, Passage
from raglab.pipeline import build_retriever
from raglab.retrievers import Retriever
from raglab.types import Chunk

DEFAULT_CONFIG = "configs/scifact/hybrid-bge-small.yaml"


class SearchService:
    def __init__(
        self,
        name: str,
        retriever: Retriever,
        chunks: list[Chunk],
        depth: int = 100,
        titles: dict[str, str] | None = None,
        answerer: Answerer | None = None,
    ):
        self.name = name
        self.retriever = retriever
        self.depth = depth
        self._chunks = {c.id: c for c in chunks}
        self._titles = titles or {}
        self._answerer = answerer  # created on first /query, so /search needs no API key

    @classmethod
    def from_config(cls, cfg: ExperimentConfig) -> SearchService:
        path = dataset_dir(cfg.dataset)
        if not (path / "corpus.jsonl").exists():
            download_beir(cfg.dataset)
        ds = load_beir(path, split=cfg.split, name=cfg.dataset)
        chunks = chunk_documents(ds.corpus, cfg.chunking)
        titles = {d.id: d.title for d in ds.corpus if d.title}
        return cls(cfg.name, build_retriever(cfg, chunks).retriever, chunks, cfg.depth, titles)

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
                    "title": self._titles.get(h.doc_id, ""),
                    "text": self._chunks[h.chunk_id].text,
                }
            )
            if len(out) == k:
                break
        return out

    @property
    def answerer(self) -> Answerer:
        if self._answerer is None:
            self._answerer = Answerer()
        return self._answerer

    def answer(self, query: str, k: int = 8) -> Answer:
        passages = [
            Passage(h["chunk_id"], h["doc_id"], h["text"], h["title"], h["score"])
            for h in self.search(query, k)
        ]
        return self.answerer.answer(query, passages)


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    score: float
    title: str = ""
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


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(8, ge=1, le=50, description="passages retrieved and given to the model")


class CitationOut(BaseModel):
    source: int  # 1-based number of the cited source in `sources`
    chunk_id: str
    doc_id: str
    cited_text: str


class SegmentOut(BaseModel):
    text: str
    citations: list[CitationOut]


class SourceOut(BaseModel):
    number: int
    chunk_id: str
    doc_id: str
    title: str
    score: float | None
    text: str
    cited: bool


class QueryResponse(BaseModel):
    pipeline: str
    retriever: str
    model: str
    query: str
    answer: str
    segments: list[SegmentOut]
    sources: list[SourceOut]
    stop_reason: str | None
    fell_back: bool
    usage: dict[str, int]
    generation_ms: float


@app.post("/query", response_model=QueryResponse)
def query(request: Request, body: QueryRequest) -> QueryResponse:
    svc: SearchService = request.app.state.service
    import anthropic

    try:
        ans = svc.answer(body.query, body.k)
    except GenerationUnavailable as exc:
        raise HTTPException(503, f"answer generation unavailable: {exc}") from exc
    except anthropic.APIStatusError as exc:
        raise HTTPException(502, f"Claude API error: {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise HTTPException(502, "could not reach the Claude API") from exc
    cited = set(ans.cited_passages)
    return QueryResponse(
        pipeline=svc.name,
        retriever=svc.retriever.name,
        model=ans.model,
        query=ans.query,
        answer=ans.text,
        segments=[
            SegmentOut(
                text=s.text,
                citations=[
                    CitationOut(
                        source=c.passage + 1,
                        chunk_id=c.chunk_id,
                        doc_id=c.doc_id,
                        cited_text=c.cited_text,
                    )
                    for c in s.citations
                ],
            )
            for s in ans.segments
        ],
        sources=[
            SourceOut(
                number=i + 1,
                chunk_id=p.chunk_id,
                doc_id=p.doc_id,
                title=p.title,
                score=p.score,
                text=p.text,
                cited=i in cited,
            )
            for i, p in enumerate(ans.passages)
        ],
        stop_reason=ans.stop_reason,
        fell_back=ans.fell_back,
        usage=ans.usage,
        generation_ms=round(ans.latency_ms, 1),
    )
