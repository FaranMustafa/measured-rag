# measured-rag

**RAG where every component has to prove it helps.**

[![CI](https://github.com/FaranMustafa/measured-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/FaranMustafa/measured-rag/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![pgvector](https://img.shields.io/badge/vector%20store-pgvector%20HNSW-336791)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Most RAG demos stack an embedding model, a vector database and a reranker, then eyeball a
few answers. This repo does the opposite: each piece is an experiment, scored against human
relevance labels, and a gain only counts if it survives a significance test. The headline so
far: **hybrid BM25 + dense search is the only change that significantly beats BM25 on
SciFact (+0.054 nDCG@10, p = 0.0001), while a 3x larger embedding model buys nothing
measurable.**

Useful if you are choosing an embedding model, deciding whether hybrid search or a vector
index is worth it, or want a small, readable harness to benchmark your own retrieval
pipeline.

## What's inside

- **Retrieval:** BM25 (bm25s, stemmed), dense embeddings (sentence-transformers), hybrid with
  reciprocal rank fusion
- **Vector store:** Postgres + pgvector with an HNSW index, or exact in-memory search as the
  reference
- **Evaluation:** nDCG@k, Recall@k, MRR@k, Precision@k, written out by hand and cross-checked
  against `ranx`; per-query latency; a paired randomization test between any two runs
- **CI:** unit and pgvector integration tests, plus a retrieval regression gate that fails the
  build if nDCG@10 on SciFact drops
- **API:** FastAPI `/search` over any experiment config, and `/query`, where Claude answers
  from the retrieved passages with citations to them
- **Domain corpus:** the Django 6.1 documentation, split into 3,177 sections, with an
  LLM-generated eval set that is being hand-verified

Reranking and answer generation are the next phases (see [Roadmap](#roadmap)).

## Results: BEIR SciFact

SciFact: 5,183 scientific abstracts and 300 expert-written test claims, each labelled with the
abstracts that support or refute it. All numbers come from `results/*.json`, produced by
`raglab eval`. Latency is wall-clock per query on an Apple M4 Pro, including query
embedding. The best value in each column is in bold.

<!-- results:start -->
**scifact** (5,183 documents, 300 test queries)

| Experiment | Retriever | ndcg@10 | recall@10 | recall@100 | mrr@10 | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| `scifact-bm25` | bm25 | 0.686 | 0.819 | 0.913 | 0.649 | 0.2 | 0.2 |
| `scifact-dense-bge-small` | dense:BAAI/bge-small-en-v1.5 | 0.713 | 0.836 | 0.942 | 0.682 | 7.4 | 8.3 |
| `scifact-dense-bge-small-hnsw` | dense:BAAI/bge-small-en-v1.5:hnsw | 0.713 | 0.836 | 0.945 | 0.682 | 17.1 | 20.8 |
| `scifact-dense-e5-base` | dense:intfloat/e5-base-v2 | 0.719 | 0.846 | 0.963 | 0.684 | 9.7 | 21.5 |
| `scifact-dense-bge-small-w100` | dense:BAAI/bge-small-en-v1.5 | 0.723 | 0.828 | 0.938 | 0.694 | 8.0 | 12.9 |
| `scifact-hybrid-bge-small` | hybrid(bm25+dense:BAAI/bge-small-en-v1.5) | 0.724 | 0.855 | **0.965** | 0.688 | 8.0 | 8.8 |
| `scifact-hybrid-e5-base` | hybrid(bm25+dense:intfloat/e5-base-v2) | **0.740** | **0.870** | 0.963 | **0.708** | 10.0 | 11.6 |
<!-- results:end -->

### What the numbers say

Paired randomization test, 10,000 permutations, α = 0.05 (`raglab compare a.json b.json`):

| Comparison | Δ nDCG@10 | p | Better / worse / tied queries |
|---|---:|---:|---|
| BM25 → hybrid (e5-base) | +0.054 | 0.0001 | 76 / 20 / 204 |
| BM25 → hybrid (bge-small) | +0.037 | 0.0003 | 70 / 23 / 207 |
| BM25 → dense (bge-small) | +0.026 | 0.094 | 70 / 49 / 181 |
| dense → hybrid (e5-base) | +0.021 | 0.079 | 63 / 39 / 198 |
| dense → hybrid (bge-small) | +0.011 | 0.294 | 55 / 36 / 209 |
| bge-small → e5-base (dense) | +0.007 | 0.595 | 53 / 48 / 199 |
| whole abstracts → 100-word chunks (bge-small) | +0.011 | 0.226 | 41 / 34 / 225 |

1. **Hybrid search is the only change that clearly beats BM25.** Both hybrid configs are
   significantly better on nDCG@10 and Recall@100. Dense retrieval alone wins more queries
   than it loses against BM25 (70 to 49), but with 300 queries the +0.026 gap is not
   significant. The two retrievers fail on different queries, and fusion keeps the best of
   each: BM25 → hybrid improves 70 queries and hurts only 23.
2. **A 3× larger embedding model is not a significant win.** e5-base (110M parameters,
   768-d) against bge-small (33M, 384-d): +0.007 nDCG@10, p = 0.6. The larger model costs
   more latency and twice the index memory for a gain this test cannot distinguish from noise.
3. **Chunking barely matters here**, because SciFact abstracts (~200 words) already fit in
   one embedding. It should matter on long documents; that is what the domain-corpus phase
   tests.
4. **HNSW loses nothing measurable at this size.** pgvector's HNSW index (m=16,
   ef_construction=64, ef_search=100) returns the same top-10 as brute-force search for 295 of
   300 queries (99.8% overlap) and the same nDCG@10. On 5k vectors, brute force in process is
   faster than a database round trip (7.4 vs 17.1 ms p50, including ~7 ms of query
   embedding). The index starts to pay off at much larger collections.
5. **BM25 is a strong baseline.** 0.686 here, against 0.665 for the Elasticsearch BM25 in the
   BEIR paper (differences come from tokenisation, stemming and parameters).

### A bug the evaluation caught

The first HNSW run matched brute force *exactly*, and its latency looked wrong. `EXPLAIN`
showed Postgres was running a sequential scan and sort: on small tables its cost model
prefers that to the HNSW index, so "approximate search" was silently exact. The store now
runs `ANALYZE` after bulk loads, disables seq scans for its own session (`force_index`), and
an integration test asserts the query plan goes through the index. A second test pins down
the default planner behaviour that caused it.

## How it works

```
corpus ──chunk──► chunks ──embed (cached on disk)──► pgvector HNSW / in-memory matrix
                     └─────────tokenize + stem────► BM25 index

query ──► BM25 top-100 ─┐
      └─► dense top-100 ┴─► reciprocal rank fusion ─► chunks ─► best chunk per document ─► top-k
```

- **Query and passage prefixes.** Retrieval models are trained with prefixes (`query: ` /
  `passage: ` for e5, an instruction for bge queries). Leaving them out silently costs
  accuracy, so each model's prefixes live in one table in `embeddings.py`.
- **Reciprocal rank fusion** (Cormack et al., 2009) combines rankings by `Σ 1/(60 + rank)`,
  so BM25 scores (unbounded) and cosine similarities never need calibrating against each
  other.
- **Chunks to documents.** Retrieval runs on chunks; BEIR judges documents, so each document
  takes the rank of its best chunk (MaxP).
- **Metrics** follow trec_eval definitions (linear-gain nDCG with the ideal ranking built from
  *all* judged documents; unanswered queries score 0). `tests/test_metrics.py` checks every
  metric against `ranx` on random runs.
- **Significance.** `raglab compare` runs a paired randomization test (Smucker et al., 2007)
  and reports how many queries got better, worse or stayed the same. An average gain can hide
  a regression on a large set of queries.

## Run it

```bash
uv sync
cp .env.example .env                                  # optional: every setting has a default
docker compose up -d                                  # Postgres + pgvector on localhost:5442
uv run pytest -q                                      # pgvector tests skip if no database
uv run raglab eval configs/scifact/*.yaml             # downloads SciFact + models on first run
uv run raglab report --readme README.md               # regenerate the table above
uv run raglab compare results/scifact-bm25.json results/scifact-hybrid-e5-base.json
uv run raglab search configs/scifact/hybrid-e5-base.yaml "vitamin D and bone fractures"
uv run --env-file .env uvicorn raglab.service:app     # serves RAGLAB_CONFIG from .env
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"query": "does vitamin D prevent fractures?", "k": 8}'   # needs ANTHROPIC_API_KEY
uv run python -m raglab.generation configs/scifact/hybrid-bge-small.yaml "your question"
uv run raglab eval configs/django-docs/*.yaml --out results/django-docs   # builds the corpus
```

An experiment is a YAML file:

```yaml
name: scifact-hybrid-e5-base
dataset: scifact            # any BEIR dataset name
chunking: {strategy: none}  # or {strategy: fixed, size: 100, overlap: 20}
retriever:
  type: hybrid              # bm25 | dense | hybrid
  embedder: intfloat/e5-base-v2
  store: memory             # memory (exact) | pgvector (HNSW)
  rrf_k: 60
gate: {ndcg@10: 0.73}       # optional: exit non-zero below this
```

## Answers with citations

`POST /query` retrieves the top *k* passages with the configured pipeline and asks Claude
(`claude-opus-5-5` by default; `RAGLAB_ANSWER_MODEL` and `RAGLAB_ANSWER_EFFORT` override it)
to answer from those passages only. The passages go to the Messages API as `search_result`
content blocks with citations enabled, so the citations are produced by the API rather than
parsed out of the answer text: each cited span names the passage it came from and the exact
text it relied on, and a citation cannot point at a passage that was not in the context.

```json
{
  "answer": "Yes. Aspirin lowers the risk of a first heart attack in adults ...",
  "segments": [
    {"text": "Aspirin lowers the risk of a first heart attack in adults", "citations": [
      {"source": 1, "doc_id": "4983", "chunk_id": "4983#0", "cited_text": "..."}]}
  ],
  "sources": [{"number": 1, "doc_id": "4983", "title": "...", "score": 0.032, "cited": true}],
  "model": "claude-opus-5-5", "stop_reason": "end_turn", "fell_back": false
}
```

(The example shows the response shape; it is not a recorded answer.) The system prompt tells
the model to say so when the passages do not contain the answer instead of filling the gap
from memory. Requests opt in to the API's server-side refusal fallback, and `fell_back` reports
when it was used. Without credentials, `/search` still works and `/query` returns 503. Whether
the answers are faithful to their citations is not measured yet: that is the generation-eval
item on the roadmap.

## Domain corpus: the Django documentation

SciFact abstracts are short and uniform, so chunking hardly matters there. The Django docs are
the opposite: long reference pages, how-to guides and a tutorial, with sections from a few
dozen words to several thousand. `raglab.corpora.django_docs` builds the corpus from the docs tree
inside the Django 6.1.4 sdist on PyPI (pinned by SHA-256), splits every page at every
heading, reduces reStructuredText to plain text (roles keep their visible text, `:ref:` labels
resolve to section titles, directives become short labels) and keeps the section anchor in the
id, so `ref/models/querysets#filter` maps to the page on docs.djangoproject.com. Release notes
and internals are left out. The result: 3,177 sections, median 101 words, 90th percentile 330.
It is built on first use, like a BEIR download (`raglab eval configs/django-docs/*.yaml`).

The eval set lives in [`evalsets/django-docs/questions.jsonl`](evalsets/django-docs/questions.jsonl):
one question per sampled section, the section as the single relevant document, plus the
expected answer and the supporting sentence. `python -m raglab.corpora.evalset generate`
samples sections (seeded, round-robin across `intro/`, `topics/`, `howto/`, `ref/` and `faq/`)
and has Claude write a question a developer would ask, told not to copy the section's wording
so the set does not favour BM25. The first 56 questions were written by Claude with the same
instructions while building this phase.

**Status: not yet hand-verified.** Every question starts with `verified: false`.
`python -m raglab.corpora.evalset review` walks through them in the terminal (accept, reject,
edit), and only accepted questions go into the `verified` qrels split. Until that review is
done, Django numbers are provisional and stay out of the results table above. Known
limitations: each question has one relevant section, so a different section that also answers
it counts as a miss; and questions written by a model that has just read the section may still
share more vocabulary with it than a real user's question would.

## Layout

```
src/raglab/
  datasets.py         BEIR download (Hugging Face mirror, original zip as fallback) and loading
  chunking.py         whole-document and sliding-window chunking
  embeddings.py       sentence-transformers wrapper, model prefixes, disk cache, hashing embedder
  stores/             exact in-memory search, pgvector HNSW
  retrievers/         BM25, dense, hybrid (RRF)
  eval/metrics.py     nDCG / Recall / MRR / Precision
  eval/harness.py     run a config, time each query, write results JSON, apply the gate
  eval/compare.py     paired randomization test
  eval/report.py      results table, spliced into this README
  service.py          FastAPI /search and /query
  generation.py       answers with citations from Claude (search_result blocks)
  corpora/            Django docs corpus builder, eval set generation and review
configs/scifact/      the experiments in the table
configs/ci/           the regression gate CI runs
```

## Roadmap

- [x] Embeddings, pgvector HNSW, BM25, hybrid fusion
- [x] Evaluation harness, significance testing, CI regression gate
- [ ] Cross-encoder reranking (top 50 → top 5), with quality against latency per rerank depth
- [x] `/query`: answers with citations from Claude over the retrieved context
- [x] Domain corpus (Django docs) with an LLM-generated eval set
- [ ] Hand-verify the Django eval set, then run the full retriever comparison on it
- [ ] Generation eval: citation accuracy and faithfulness

## License

MIT. See [LICENSE](LICENSE).
