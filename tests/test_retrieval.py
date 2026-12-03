import numpy as np
import pytest

from raglab.chunking import ChunkingConfig, chunk_documents
from raglab.embeddings import HashingEmbedder, cached_document_embeddings
from raglab.retrievers.bm25 import BM25Retriever
from raglab.retrievers.dense import DenseRetriever
from raglab.retrievers.hybrid import HybridRetriever, reciprocal_rank_fusion
from raglab.stores.memory import MemoryVectorStore
from raglab.types import Document, Hit


def test_no_chunking_gives_one_chunk_per_doc_with_title(toy_dataset):
    chunks = chunk_documents(toy_dataset.corpus, ChunkingConfig())
    assert len(chunks) == len(toy_dataset.corpus)
    assert chunks[0].text.startswith("Aspirin and heart\n")
    assert chunks[0].doc_id == "d1"


def test_fixed_chunking_windows_overlap_and_cover_every_word():
    words = [f"w{i}" for i in range(250)]
    doc = Document("d", " ".join(words))
    cfg = ChunkingConfig(strategy="fixed", size=100, overlap=20, prepend_title=False)
    chunks = chunk_documents([doc], cfg)
    windows = [c.text.split() for c in chunks]
    assert [w[0] for w in windows] == ["w0", "w80", "w160"]
    assert windows[0][-20:] == windows[1][:20]  # neighbours share `overlap` words
    assert set().union(*windows) == set(words)
    assert all(len(w) <= 100 for w in windows)


def test_fixed_chunking_rejects_overlap_not_smaller_than_size():
    with pytest.raises(ValueError):
        ChunkingConfig(strategy="fixed", size=50, overlap=50)


def test_memory_store_returns_exact_top_k_best_first():
    store = MemoryVectorStore()
    vecs = np.eye(4, dtype=np.float32)
    store.add(["a", "b", "c", "d"], ["A", "B", "C", "D"], [""] * 4, vecs)
    q = np.array([0.1, 0.9, 0.5, 0.0], dtype=np.float32)
    assert [r[0] for r in store.search(q, 3)] == ["b", "c", "a"]
    assert len(store.search(q, 99)) == 4


def test_bm25_finds_lexical_match(toy_dataset):
    chunks = chunk_documents(toy_dataset.corpus, ChunkingConfig())
    bm25 = BM25Retriever(chunks)
    assert bm25.retrieve("lung cancer smoking", 3)[0].doc_id == "d4"
    # Stemming: "attacks" matches "attack".
    assert bm25.retrieve("attacks", 3)[0].doc_id == "d1"


def test_bm25_returns_nothing_for_unmatched_or_stopword_queries(toy_dataset):
    bm25 = BM25Retriever(chunk_documents(toy_dataset.corpus, ChunkingConfig()))
    assert bm25.retrieve("the and of", 5) == []
    assert bm25.retrieve("zzzqqq", 5) == []


def test_dense_retriever_with_hashing_embedder(toy_dataset):
    chunks = chunk_documents(toy_dataset.corpus, ChunkingConfig())
    emb = HashingEmbedder(256)
    store = MemoryVectorStore()
    store.add(
        [c.id for c in chunks],
        [c.doc_id for c in chunks],
        [c.text for c in chunks],
        emb.embed_documents([c.text for c in chunks]),
    )
    hits = DenseRetriever(emb, store).retrieve("sleep memory", 2)
    assert hits[0].doc_id == "d6"
    assert hits[0].score >= hits[1].score


def test_rrf_rewards_agreement_between_rankings():
    a = [Hit("x", "X", 9.0), Hit("y", "Y", 5.0), Hit("z", "Z", 1.0)]
    b = [Hit("y", "Y", 0.9), Hit("z", "Z", 0.8), Hit("w", "W", 0.1)]
    fused = reciprocal_rank_fusion([a, b], k=60)
    assert fused[0].chunk_id == "y"  # rank 2 + rank 1 beats rank 1 alone
    assert {h.chunk_id for h in fused} == {"x", "y", "z", "w"}
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_weights_shift_the_fusion():
    a = [Hit("x", "X", 1.0)]
    b = [Hit("y", "Y", 1.0)]
    assert reciprocal_rank_fusion([a, b], weights=[1.0, 2.0])[0].chunk_id == "y"
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([a, b], weights=[1.0])


def test_hybrid_combines_bm25_and_dense(toy_dataset):
    chunks = chunk_documents(toy_dataset.corpus, ChunkingConfig())
    emb = HashingEmbedder(256)
    store = MemoryVectorStore()
    store.add(
        [c.id for c in chunks],
        [c.doc_id for c in chunks],
        [c.text for c in chunks],
        emb.embed_documents([c.text for c in chunks]),
    )
    hybrid = HybridRetriever([BM25Retriever(chunks), DenseRetriever(emb, store)], candidates=10)
    hits = hybrid.retrieve("smoking lung cancer", 3)
    assert hits[0].doc_id == "d4"
    assert len(hits) == 3


def test_embedding_cache_reuses_and_invalidates(tmp_path):
    calls = []

    class Counting(HashingEmbedder):
        def embed_documents(self, texts):
            calls.append(len(texts))
            return super().embed_documents(texts)

    emb = Counting(64)
    v1 = cached_document_embeddings(emb, ["a", "b"], ["x y", "z w"], tmp_path)
    v2 = cached_document_embeddings(emb, ["a", "b"], ["x y", "z w"], tmp_path)
    cached_document_embeddings(emb, ["a", "b"], ["x y", "CHANGED"], tmp_path)
    assert calls == [2, 2]  # second call hit the cache, third had new text
    np.testing.assert_array_equal(v1, v2)
