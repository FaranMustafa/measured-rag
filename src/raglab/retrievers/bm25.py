from __future__ import annotations

import bm25s
import Stemmer

from raglab.types import Chunk, Hit


class BM25Retriever:
    """Okapi BM25 (k1=1.5, b=0.75) with English stopwords and Snowball stemming.

    The lexical baseline. On BEIR it is famously hard to beat out of domain, so every dense
    or hybrid number in this project is reported next to it.
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.name = "bm25"
        self._chunks = chunks
        self._stemmer = Stemmer.Stemmer("english")
        tokens = bm25s.tokenize(
            [c.text for c in chunks], stopwords="en", stemmer=self._stemmer, show_progress=False
        )
        self._index = bm25s.BM25(k1=k1, b=b)
        self._index.index(tokens, show_progress=False)

    def retrieve(self, query: str, k: int) -> list[Hit]:
        tokens = bm25s.tokenize([query], stopwords="en", stemmer=self._stemmer, show_progress=False)
        if not tokens.vocab:  # query is all stopwords / punctuation
            return []
        k = min(k, len(self._chunks))
        idx, scores = self._index.retrieve(tokens, k=k, show_progress=False)
        hits = []
        for i, s in zip(idx[0], scores[0], strict=True):
            if s <= 0:
                break  # no query term matched; remaining results are arbitrary
            c = self._chunks[int(i)]
            hits.append(Hit(chunk_id=c.id, doc_id=c.doc_id, score=float(s)))
        return hits
