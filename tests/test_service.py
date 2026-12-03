from raglab.chunking import ChunkingConfig, chunk_documents
from raglab.retrievers.bm25 import BM25Retriever
from raglab.service import SearchService
from raglab.types import Document


def test_search_returns_one_hit_per_document_with_text():
    words = " ".join(f"filler{i}" for i in range(60))
    docs = [
        Document("a", f"heart attack aspirin {words} heart attack aspirin again"),
        Document("b", "aspirin dosing for heart patients"),
        Document("c", "unrelated text about sleep"),
    ]
    cfg = ChunkingConfig(strategy="fixed", size=30, overlap=5, prepend_title=False)
    chunks = chunk_documents(docs, cfg)
    assert sum(c.doc_id == "a" for c in chunks) > 1
    svc = SearchService("t", BM25Retriever(chunks), chunks, depth=50)
    hits = svc.search("heart attack aspirin", k=5)
    assert [h["doc_id"] for h in hits] == ["a", "b"]  # "a" once despite several chunks
    assert "aspirin" in hits[0]["text"]
