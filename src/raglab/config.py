"""Experiment configuration, loaded from YAML. One file = one row in the results table."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from raglab.chunking import ChunkingConfig


class RetrieverConfig(BaseModel):
    type: Literal["bm25", "dense", "hybrid"]
    embedder: str | None = None  # required for dense / hybrid
    store: Literal["memory", "pgvector"] = "memory"
    rrf_k: int = 60
    candidates: int = 100  # depth each retriever contributes to fusion
    weights: list[float] | None = None  # hybrid: [bm25, dense]
    hnsw_ef_search: int = 100


class ExperimentConfig(BaseModel):
    name: str
    description: str = ""
    dataset: str
    split: str = "test"
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retriever: RetrieverConfig
    depth: int = 100  # chunks retrieved per query before collapsing to documents
    metrics: list[str] = ["ndcg@10", "recall@10", "recall@100", "mrr@10", "precision@10"]
    query_limit: int | None = None  # evaluate only the first N judged queries
    gate: dict[str, float] = {}  # e.g. {"ndcg@10": 0.60}: fail the run below these

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))
