"""Split documents into retrievable chunks.

Strategies:
- ``none``: one chunk per document (BEIR abstracts are short enough for this).
- ``fixed``: sliding window of ``size`` words with ``overlap`` words shared between neighbours.

Words are whitespace tokens, a cheap stand-in for model tokens (~1.3 tokens per English
word). Retrieval runs on chunks; evaluation maps chunks back to their document.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, model_validator

from raglab.types import Chunk, Document


class ChunkingConfig(BaseModel):
    strategy: Literal["none", "fixed"] = "none"
    size: int = 200
    overlap: int = 40
    prepend_title: bool = True

    @model_validator(mode="after")
    def _check(self) -> ChunkingConfig:
        if self.strategy == "fixed" and not 0 <= self.overlap < self.size:
            raise ValueError("fixed chunking needs 0 <= overlap < size")
        return self

    def slug(self) -> str:
        if self.strategy == "none":
            return "doc"
        return f"w{self.size}o{self.overlap}"


def chunk_documents(docs: list[Document], cfg: ChunkingConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        prefix = f"{doc.title}\n" if cfg.prepend_title and doc.title else ""
        if cfg.strategy == "none":
            chunks.append(Chunk(id=f"{doc.id}#0", doc_id=doc.id, text=prefix + doc.text))
            continue
        words = doc.text.split()
        step = cfg.size - cfg.overlap
        starts = range(0, max(len(words) - cfg.overlap, 1), step)
        for i, start in enumerate(starts):
            window = " ".join(words[start : start + cfg.size])
            chunks.append(Chunk(id=f"{doc.id}#{i}", doc_id=doc.id, text=prefix + window))
    return chunks
