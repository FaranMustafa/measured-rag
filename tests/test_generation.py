from fastapi.testclient import TestClient

from raglab.chunking import ChunkingConfig, chunk_documents
from raglab.generation import (
    FALLBACK_BETA,
    Answerer,
    Passage,
    build_request,
    parse_response,
    render,
)
from raglab.retrievers.bm25 import BM25Retriever
from raglab.service import SearchService, app
from raglab.types import Document

PASSAGES = [
    Passage("d1#0", "d1", "Aspirin reduces the risk of heart attack in adults.", "Aspirin"),
    Passage("d2#0", "d2", "Vitamin D deficiency is linked to bone fractures.", "Vitamin D"),
]


def cite(idx: int, text: str) -> dict:
    return {
        "type": "search_result_location",
        "search_result_index": idx,
        "start_block_index": 0,
        "end_block_index": 1,
        "source": PASSAGES[idx].doc_id,
        "title": PASSAGES[idx].title,
        "cited_text": text,
    }


RESPONSE = {
    "model": "claude-opus-5-5",
    "stop_reason": "end_turn",
    "content": [
        {"type": "thinking", "thinking": "", "signature": "x"},
        {"type": "text", "text": "Yes, ", "citations": None},
        {
            "type": "text",
            "text": "aspirin lowers heart attack risk in adults.",
            "citations": [cite(0, PASSAGES[0].text)],
        },
        {
            "type": "text",
            "text": " (Not a real citation.)",
            "citations": [{**cite(0, "x"), "search_result_index": 7}],
        },
    ],
    "usage": {"input_tokens": 120, "output_tokens": 30, "iterations": [{"type": "message"}]},
}


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.response


def test_request_sends_passages_as_citable_search_results():
    req = build_request("does aspirin help?", PASSAGES, model="m", effort="low")
    blocks = req["messages"][0]["content"]
    assert [b["type"] for b in blocks] == ["search_result", "search_result", "text"]
    assert blocks[0]["source"] == "d1" and blocks[0]["title"] == "Aspirin"
    assert blocks[0]["content"] == [{"type": "text", "text": PASSAGES[0].text}]
    assert all(b["citations"] == {"enabled": True} for b in blocks[:2])
    assert blocks[-1]["text"] == "does aspirin help?"
    assert req["model"] == "m" and req["output_config"] == {"effort": "low"}
    assert req["betas"] == [FALLBACK_BETA] and req["fallbacks"] == "default"
    assert "fallbacks" not in build_request("q", PASSAGES, fallbacks=False)


def test_parse_maps_citations_to_passages_and_drops_invalid_ones():
    ans = parse_response(RESPONSE, "does aspirin help?", PASSAGES)
    assert ans.text == "Yes, aspirin lowers heart attack risk in adults. (Not a real citation.)"
    assert [len(s.citations) for s in ans.segments] == [0, 1, 0]  # thinking block skipped
    c = ans.segments[1].citations[0]
    assert (c.passage, c.chunk_id, c.doc_id) == (0, "d1#0", "d1")
    assert ans.cited_passages == [0]
    assert ans.usage == {"input_tokens": 120, "output_tokens": 30}
    assert not ans.fell_back
    assert render(ans).splitlines()[0].endswith("adults.[1] (Not a real citation.)")


def test_fallback_is_reported():
    resp = {**RESPONSE, "usage": {"iterations": [{"type": "fallback_message"}]}}
    assert parse_response(resp, "q", PASSAGES).fell_back


def test_answerer_sends_one_request():
    fake = FakeMessages(RESPONSE)
    ans = Answerer(model="claude-opus-5-5", client=fake).answer("q", PASSAGES)
    assert len(fake.requests) == 1 and ans.cited_passages == [0]


def _service(fake: FakeMessages) -> SearchService:
    corpus = [Document(p.doc_id, p.text, p.title) for p in PASSAGES]
    chunks = chunk_documents(corpus, ChunkingConfig(prepend_title=False))
    titles = {d.id: d.title for d in corpus}
    return SearchService(
        "toy", BM25Retriever(chunks), chunks, titles=titles, answerer=Answerer(client=fake)
    )


def test_query_endpoint_returns_answer_with_numbered_sources():
    fake = FakeMessages(RESPONSE)
    app.state.service = _service(fake)
    resp = TestClient(app).post("/query", json={"query": "aspirin heart attack", "k": 2})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    # BM25 puts the aspirin document first, so it is source 1 and passage index 0.
    assert body["sources"][0]["doc_id"] == "d1" and body["sources"][0]["cited"]
    assert body["segments"][1]["citations"][0]["source"] == 1
    assert body["model"] == "claude-opus-5-5"
    sent = fake.requests[0]["messages"][0]["content"]
    assert sent[0]["source"] == "d1" and sent[-1]["text"] == "aspirin heart attack"


def test_query_endpoint_reports_missing_credentials():
    class NoKey:  # what the SDK raises when it finds no credentials
        def create(self, **kwargs):
            raise TypeError("Could not resolve authentication method. Expected one of api_key")

    app.state.service = _service(NoKey())  # type: ignore[arg-type]
    resp = TestClient(app).post("/query", json={"query": "aspirin"})
    assert resp.status_code == 503
    assert "unavailable" in resp.json()["detail"]
