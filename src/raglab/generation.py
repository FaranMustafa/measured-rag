"""Answers with citations: Claude answers a question from retrieved passages only.

Each retrieved passage goes to the Messages API as a ``search_result`` content block with
citations enabled. Claude then cites the passages it used natively: every cited span in the
response carries a ``search_result_location`` pointing at the passage (by index) and the exact
text it relied on. Citations are therefore produced by the API, not parsed out of free text,
so a citation can only point at a passage that was actually in the context.

    uv run python -m raglab.generation configs/scifact/hybrid-bge-small.yaml "question"

Needs ANTHROPIC_API_KEY (or another credential the Anthropic SDK picks up).
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"
# Opt-in: if a safety classifier declines the request, the API re-runs it on a fallback
# model inside the same call instead of returning an empty refusal.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = """\
You answer questions using only the search results provided with the question.

- Base every factual statement on the search results and cite them. Do not add facts from \
memory, even if you know them.
- If the search results do not contain the answer, say so plainly in one or two sentences \
and do not guess. If they only partly answer it, answer that part and say what is missing.
- If the search results disagree, say so and cite both sides.
- Be concise: answer the question directly, in a few short paragraphs at most. Use code \
formatting for code, settings and identifiers."""


@dataclass
class Passage:
    """One retrieved chunk handed to the model."""

    chunk_id: str
    doc_id: str
    text: str
    title: str = ""
    score: float | None = None


@dataclass
class Citation:
    passage: int  # index into Answer.passages
    chunk_id: str
    doc_id: str
    cited_text: str


@dataclass
class Segment:
    """A run of answer text, with the passages it cites (empty for connective text)."""

    text: str
    citations: list[Citation] = field(default_factory=list)


@dataclass
class Answer:
    query: str
    model: str
    text: str
    segments: list[Segment]
    passages: list[Passage]
    stop_reason: str | None
    usage: dict[str, int]
    latency_ms: float
    fell_back: bool = False  # True if the fallback model produced the answer

    @property
    def cited_passages(self) -> list[int]:
        """Indices of passages cited at least once, in order of first citation."""
        seen: dict[int, None] = {}
        for seg in self.segments:
            for c in seg.citations:
                seen.setdefault(c.passage, None)
        return list(seen)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cited_passages"] = self.cited_passages
        return d


class GenerationUnavailable(RuntimeError):
    """No Anthropic credentials are configured, so answers cannot be generated."""


class MessagesClient(Protocol):
    """The slice of ``anthropic.Anthropic().beta.messages`` this module uses."""

    def create(self, **kwargs: Any) -> Any: ...


def search_result_blocks(passages: list[Passage]) -> list[dict]:
    return [
        {
            "type": "search_result",
            "source": p.doc_id,
            "title": p.title or p.doc_id,
            "content": [{"type": "text", "text": p.text}],
            "citations": {"enabled": True},
        }
        for p in passages
    ]


def build_request(
    query: str,
    passages: list[Passage],
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    max_tokens: int = 4096,
    fallbacks: bool = True,
) -> dict:
    """Keyword arguments for ``client.beta.messages.create``."""
    content = [*search_result_blocks(passages), {"type": "text", "text": query}]
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": content}],
        "output_config": {"effort": effort},
    }
    if fallbacks:
        request["betas"] = [FALLBACK_BETA]
        request["fallbacks"] = "default"
    return request


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def parse_response(
    response: Any, query: str, passages: list[Passage], latency_ms: float = 0.0
) -> Answer:
    """Turn a Messages API response into an Answer. Only text blocks are kept; thinking and
    fallback marker blocks are skipped. Citations that do not point at a search result are
    ignored, so every Citation maps to a passage that was in the request."""
    segments: list[Segment] = []
    for block in _get(response, "content", []) or []:
        if _get(block, "type") != "text":
            continue
        cites = []
        for c in _get(block, "citations") or []:
            idx = _get(c, "search_result_index")
            if _get(c, "type") != "search_result_location" or idx is None:
                continue
            if not 0 <= idx < len(passages):
                continue
            p = passages[idx]
            cites.append(Citation(idx, p.chunk_id, p.doc_id, _get(c, "cited_text", "")))
        segments.append(Segment(_get(block, "text", ""), cites))

    usage_obj = _get(response, "usage")
    usage = {}
    for key in ("input_tokens", "output_tokens", "cache_read_input_tokens"):
        val = _get(usage_obj, key) if usage_obj is not None else None
        if isinstance(val, int):
            usage[key] = val
    iterations = (_get(usage_obj, "iterations") if usage_obj is not None else None) or []
    fell_back = any(_get(it, "type") == "fallback_message" for it in iterations)

    return Answer(
        query=query,
        model=_get(response, "model", ""),
        text="".join(s.text for s in segments),
        segments=segments,
        passages=passages,
        stop_reason=_get(response, "stop_reason"),
        usage=usage,
        latency_ms=latency_ms,
        fell_back=fell_back,
    )


class Answerer:
    """Calls Claude over retrieved passages. Pass ``client`` to inject a fake in tests."""

    def __init__(
        self,
        model: str | None = None,
        effort: str | None = None,
        max_tokens: int = 4096,
        fallbacks: bool = True,
        client: MessagesClient | None = None,
    ):
        self.model = model or os.environ.get("RAGLAB_ANSWER_MODEL", DEFAULT_MODEL)
        self.effort = effort or os.environ.get("RAGLAB_ANSWER_EFFORT", DEFAULT_EFFORT)
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks
        if client is None:
            import anthropic

            client = anthropic.Anthropic().beta.messages
        self._client = client

    def answer(self, query: str, passages: list[Passage]) -> Answer:
        request = build_request(
            query, passages, self.model, self.effort, self.max_tokens, self.fallbacks
        )
        t0 = time.perf_counter()
        try:
            response = self._client.create(**request)
        except TypeError as exc:
            # The SDK raises TypeError when it finds no API key, token or login profile.
            if "authentication" in str(exc):
                raise GenerationUnavailable(
                    "no Anthropic credentials: set ANTHROPIC_API_KEY (or run `ant auth login`)"
                ) from exc
            raise
        latency_ms = (time.perf_counter() - t0) * 1000
        return parse_response(response, query, passages, latency_ms)


def render(answer: Answer) -> str:
    """Plain-text rendering: the answer with [n] markers, then the numbered sources."""
    out = []
    for seg in answer.segments:
        out.append(seg.text)
        marks = sorted({c.passage + 1 for c in seg.citations})
        if marks:
            out.append("".join(f"[{m}]" for m in marks))
    lines = ["".join(out).strip(), ""]
    for i in answer.cited_passages:
        p = answer.passages[i]
        lines.append(f"[{i + 1}] {p.title or p.doc_id} ({p.doc_id})")
    if answer.stop_reason == "refusal":
        lines.append("(the model declined to answer)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    from raglab.config import ExperimentConfig
    from raglab.service import SearchService

    parser = argparse.ArgumentParser(description="Answer a question with citations")
    parser.add_argument("config")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=8, help="passages given to the model")
    parser.add_argument("--json", action="store_true", help="print the full Answer as JSON")
    args = parser.parse_args(argv)

    service = SearchService.from_config(ExperimentConfig.from_yaml(args.config))
    answer = service.answer(args.question, k=args.k)
    if args.json:
        import json

        print(json.dumps(answer.to_dict(), indent=2))
    else:
        print(render(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
