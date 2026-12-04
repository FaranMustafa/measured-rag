"""LLM-generated eval set for the Django docs corpus, and the hand-review loop for it.

Generation: sample sections from the corpus (seeded, spread across the docs tree) and ask
Claude for one question per section that a Django developer might actually ask, answerable
from that section alone. The question is told not to reuse the section's distinctive
wording: a question that copies the passage's terms is easy for BM25 and would flatter
lexical retrieval. The source section is the one relevant document (qrels grade 1).

Review: every generated question starts as ``verified: false``. ``review`` walks through
them in the terminal, showing the question, the expected answer and the section, and records
accept / reject / edit. Only accepted questions go into the ``verified`` qrels split, so
reported numbers can be restricted to questions a person has checked.

    uv run python -m raglab.corpora.evalset generate -n 150   # needs ANTHROPIC_API_KEY
    uv run python -m raglab.corpora.evalset review            # hand-verify, resumable
    uv run python -m raglab.corpora.evalset stats
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, Field

from raglab.corpora.django_docs import DJANGO_VERSION, EVALSET_DIR

DEFAULT_MODEL = "claude-opus-5-5"
MIN_WORDS, MAX_WORDS = 60, 700  # sections in this range make answerable, specific questions

GENERATION_PROMPT = """\
You are helping build a retrieval benchmark over the Django {version} documentation.

Below is one section of the docs. Write one question that a Django developer could
realistically ask (in a search box, on a forum, or to a colleague) whose answer is in this
section.

Rules:
- The section alone must be enough to answer the question fully.
- Ask about something specific to this section, not something answered equally well by many
  other parts of the docs.
- Phrase it the way a developer with the problem would, not the way the docs are written.
  Do not copy the section's distinctive phrases; it is fine to name the Django API, setting
  or command the question is about if a developer would know its name.
- One sentence, no preamble.

If the section has nothing a developer would plausibly ask about (for example it is only a
list of links, a changelog stub, or boilerplate), set usable to false.

Section title: {title}
Section id: {doc_id}

<section>
{text}
</section>"""


class GeneratedQuestion(BaseModel):
    usable: bool = Field(description="false if no realistic question fits this section")
    question: str = Field(description="the developer's question, one sentence")
    answer: str = Field(description="a short correct answer, using only the section")
    evidence: str = Field(description="the sentence(s) of the section that answer it")


def load_corpus(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def sample_sections(rows: list[dict], n: int, seed: int = 13) -> list[dict]:
    """Seeded sample, round-robin over top-level docs directories so ref/ (the largest)
    does not crowd out topics/, howto/ and the tutorial."""
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if MIN_WORDS <= len(r["text"].split()) <= MAX_WORDS:
            groups[r["_id"].split("/")[0]].append(r)
    for g in groups.values():
        rng.shuffle(g)
    picked: list[dict] = []
    order = sorted(groups)
    while len(picked) < n and any(groups.values()):
        for name in order:
            if groups[name] and len(picked) < n:
                picked.append(groups[name].pop())
    return picked


def generate(rows: list[dict], n: int, model: str, out: Path, seed: int = 13) -> None:
    import anthropic

    client = anthropic.Anthropic()
    previous = read_questions(out) if out.exists() else []
    existing = {q["relevant"][0] for q in previous}
    next_id = len(previous) + 1
    with out.open("a") as f:
        for row in sample_sections(rows, n, seed):
            if row["_id"] in existing:
                continue
            response = client.messages.parse(
                model=model,
                max_tokens=4096,
                output_config={"effort": "medium"},
                messages=[
                    {
                        "role": "user",
                        "content": GENERATION_PROMPT.format(
                            version=DJANGO_VERSION,
                            title=row["title"],
                            doc_id=row["_id"],
                            text=row["text"],
                        ),
                    }
                ],
                output_format=GeneratedQuestion,
            )
            g = response.parsed_output
            if response.stop_reason == "refusal" or g is None or not g.usable:
                print(f"skip {row['_id']}")
                continue
            record = {
                "id": f"dj-{next_id:04d}",
                "question": g.question.strip(),
                "answer": g.answer.strip(),
                "evidence": g.evidence.strip(),
                "relevant": [row["_id"]],
                "source_title": row["title"],
                "generator": model,
                "verified": False,
                "review_note": "",
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            next_id += 1
            print(f"{record['id']} {record['question']}")


def read_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def write_questions(path: Path, questions: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    tmp.replace(path)


def review(questions_path: Path, corpus: list[dict]) -> None:
    """Interactive: a = accept, r = reject (removed from both splits), e = edit the question,
    s = skip for now, q = quit. Progress is saved after every answer."""
    by_id = {r["_id"]: r for r in corpus}
    questions = read_questions(questions_path)
    todo = [q for q in questions if not q["verified"] and not q.get("rejected")]
    print(f"{len(todo)} questions to review\n")
    for q in todo:
        section = by_id.get(q["relevant"][0])
        print("=" * 80)
        print(f"{q['id']}  Q: {q['question']}")
        print(f"expected: {q['answer']}")
        print(f"source:   {q['relevant'][0]}  ({q['source_title']})")
        print("-" * 80)
        print(section["text"] if section else "(section missing from corpus)")
        print("-" * 80)
        choice = input("[a]ccept  [r]eject  [e]dit  [s]kip  [q]uit > ").strip().lower()
        if choice == "q":
            break
        if choice == "e":
            new = input("question: ").strip()
            if new:
                q["question"] = new
            choice = "a"
        if choice == "a":
            q["verified"] = True
        elif choice == "r":
            q["rejected"] = True
        if choice in ("a", "r"):
            note = input("note (optional): ").strip()
            if note:
                q["review_note"] = note
            write_questions(questions_path, questions)


def main(argv: list[str] | None = None) -> int:
    from raglab.datasets import dataset_dir, download_beir

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("-n", type=int, default=150, help="sections to sample")
    g.add_argument("--model", default=DEFAULT_MODEL)
    g.add_argument("--seed", type=int, default=13)
    sub.add_parser("review")
    sub.add_parser("stats")
    args = parser.parse_args(argv)

    path = EVALSET_DIR / "questions.jsonl"
    if args.cmd == "stats":
        qs = read_questions(path)
        verified = sum(q["verified"] for q in qs)
        rejected = sum(bool(q.get("rejected")) for q in qs)
        print(
            f"{len(qs)} questions: {verified} verified, {rejected} rejected, "
            f"{len(qs) - verified - rejected} not yet reviewed"
        )
        return 0
    corpus_path = download_beir("django-docs") / "corpus.jsonl"
    corpus = load_corpus(corpus_path)
    if args.cmd == "generate":
        path.parent.mkdir(parents=True, exist_ok=True)
        generate(corpus, args.n, args.model, path, args.seed)
    else:
        review(path, corpus)
    # refresh queries/qrels in the data directory from the updated question file
    from raglab.corpora.django_docs import write_evalset

    write_evalset(dataset_dir("django-docs"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
