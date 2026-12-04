"""The Django documentation as a retrieval corpus: one document per section.

Source: the ``docs/`` tree of the Django release on PyPI (the sdist ships the docs as
reStructuredText), pinned by version and SHA-256 so every build parses the same text.
Release notes, internals and the documentation's own meta pages are left out: they are about
Django's history and development process, not about using Django.

Each page is split at every heading, so a document is one section ("QuerySet API reference ›
Methods that return new QuerySets › filter()"). Sections are much longer and more uneven than
SciFact abstracts, which is what makes chunking matter here. reST markup is reduced to
plain text: roles keep their visible text, directives become short labels, and
cross-reference targets are dropped.

Document ids are the page path plus the section anchor, e.g. ``topics/http/sessions#using-
cached-sessions``, which maps to https://docs.djangoproject.com/en/<version>/<path>/#<anchor>.

    uv run python -m raglab.corpora.django_docs          # build data/beir/django-docs/
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

import httpx

DJANGO_VERSION = "6.1.4"
SDIST_URL = (
    "https://files.pythonhosted.org/packages/24/ee/"
    "343918ea09635e6971a2ade48e3d5faf44a2fc26d5b2afc83aa818b66ecd/django-6.1.4.tar.gz"
)
SDIST_SHA256 = "15426d60693e8d1cdeb73cbbb776a2222a6953cf9e16de32e303bd9581e3cbef"
DOCS_URL = "https://docs.djangoproject.com/en/{minor}/{path}/#{anchor}"

INCLUDE_DIRS = ("intro", "topics", "howto", "ref", "faq")
EVALSET_DIR = Path("evalsets/django-docs")
MIN_WORDS = 25  # sections shorter than this (headings with a sentence) are merged upward

HEADING_CHARS = set("=-~^\"'`#*+.:_")


@dataclass
class Section:
    path: str  # page path without .txt, e.g. "topics/http/sessions"
    anchor: str
    titles: list[str]  # page title first, this section's title last
    lines: list[str]

    @property
    def doc_id(self) -> str:
        return f"{self.path}#{self.anchor}" if self.anchor else self.path

    @property
    def title(self) -> str:
        return " › ".join(self.titles)


def slugify(title: str) -> str:
    """Sphinx-style anchor: lowercase words joined by hyphens."""
    s = re.sub(r"[^\w\s-]", "", title.lower().replace("_", "-"))
    return re.sub(r"[\s-]+", "-", s).strip("-")


# --- reST to plain text ------------------------------------------------------------------

_REF_LABEL = re.compile(r":ref:`([\w-]+)`")
# reference label -> section title, so ":ref:`q-objects`" reads as the title it renders to
_LABELS: dict[str, str] = {}

_ROLE_WITH_TARGET = re.compile(r":[\w:.-]+:`([^`<]*?)\s*<[^`>]*>`")
_ROLE = re.compile(r":[\w:.-]+:`!?~?([^`]*)`")
_LITERAL = re.compile(r"``([^`]+)``")
_LINK = re.compile(r"`([^`<]+?)\s*<[^`>]+>`_{1,2}")
_REF = re.compile(r"`([^`]+)`_{1,2}")
_DIRECTIVE = re.compile(r"^(\s*)\.\.\s+([\w:-]+)::\s*(.*)$")

# directive -> label put in front of its content; None drops the directive line only
_DIRECTIVE_LABELS = {
    "note": "Note:",
    "warning": "Warning:",
    "admonition": "",
    "seealso": "See also:",
    "versionadded": "New in Django {arg}.",
    "versionchanged": "Changed in Django {arg}:",
    "deprecated": "Deprecated since Django {arg}:",
}
_SIGNATURE_DIRECTIVES = {
    "class",
    "method",
    "function",
    "attribute",
    "data",
    "exception",
    "setting",
    "templatetag",
    "templatefilter",
    "django-admin",
    "django-admin-option",
    "option",
    "decorator",
    "lookup",
    "fieldlookup",
}
# directives whose indented body is navigation or markup noise, not prose
_SKIP_BODY = {"toctree", "raw", "only", "highlight", "currentmodule", "module", "image", "figure"}


def _strip_custom_role_prefix(text: str) -> str:
    # "~django.db.models.QuerySet.filter" shows as "filter"; "!foo" shows as "foo"
    def repl(m: re.Match) -> str:
        inner = m.group(0)
        body = m.group(1)
        if "`~" in inner:
            return body.rsplit(".", 1)[-1]
        return body

    return _ROLE.sub(repl, text)


def inline(text: str) -> str:
    text = _REF_LABEL.sub(lambda m: _LABELS.get(m.group(1), m.group(1)), text)
    text = _ROLE_WITH_TARGET.sub(lambda m: m.group(1), text)
    text = _strip_custom_role_prefix(text)
    text = _LITERAL.sub(r"\1", text)
    text = _LINK.sub(r"\1", text)
    text = _REF.sub(r"\1", text)
    return text.replace("\\", "")


def clean_lines(lines: list[str]) -> list[str]:
    """Plain text for one section's body lines."""
    out: list[str] = []
    skip_indent: int | None = None
    option_indent: int | None = None
    for raw in lines:
        line = raw.rstrip()
        indent = len(line) - len(line.lstrip())
        if skip_indent is not None:
            if not line or indent > skip_indent:
                continue
            skip_indent = None
        if option_indent is not None:
            if line and indent > option_indent and re.match(r"^\s*:[\w-]+:", line):
                continue  # directive options such as ":synopsis:" or ":maxdepth:"
            option_indent = None
        if re.match(r"^\s*(\.\. _.*:|__)(\s+\S+)?\s*$", line) or re.match(r"^\s*\.\. \|", line):
            continue  # link targets ("".. _label:", ".. _name: url", "__ url"), substitutions
        if line.strip() == ":":
            continue  # left over from a "::" literal-block marker on its own line
        m = _DIRECTIVE.match(line)
        footnote = re.match(r"^(\s*)\.\. \[[^\]]*\]\s*(.*)$", line)
        if footnote:
            out.append(footnote.group(1) + footnote.group(2))
            continue
        if not m and re.match(r"^\s*\.\.(\s|$)", line):
            skip_indent = indent  # comment block
            continue
        if m:
            name, arg = m.group(2).split(":")[-1], inline(m.group(3).strip())
            option_indent = indent
            if name in _SKIP_BODY:
                skip_indent = indent
            elif name in _DIRECTIVE_LABELS:
                label = _DIRECTIVE_LABELS[name].format(arg=arg)
                if name == "admonition":
                    label = arg
                if label:
                    out.append(" " * indent + label)
            elif name in _SIGNATURE_DIRECTIVES and arg:
                out.append(" " * indent + arg)
            continue  # code-block, console, etc.: drop the line, keep the indented code
        out.append(line)
    text = inline("\n".join(out))
    text = re.sub(r"::$", ":", text, flags=re.M)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip().splitlines()


def collect_labels(text: str) -> dict[str, str]:
    """Map ".. _label:" targets to the title of the heading that follows them."""
    labels: dict[str, str] = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^\.\. _([\w-]+):\s*$", line)
        if not m:
            continue
        j = i + 1
        while j < len(lines) and (not lines[j].strip() or lines[j].startswith(".. _")):
            j += 1
        if j + 1 < len(lines) and _is_underline(lines[j], lines[j]) and j + 2 < len(lines):
            j += 1  # overlined heading
        if j + 1 < len(lines) and lines[j].strip() and _is_underline(lines[j + 1], lines[j]):
            labels[m.group(1)] = lines[j].strip()
    return labels


# --- sectioning ---------------------------------------------------------------------------


def _is_underline(line: str, title: str) -> bool:
    s = line.rstrip()
    return (
        len(s) >= 3
        and len(set(s)) == 1
        and s[0] in HEADING_CHARS
        and len(s) >= len(title.rstrip()) - 1
    )


def split_sections(path: str, text: str) -> list[Section]:
    lines = text.splitlines()
    styles: list[tuple[str, bool]] = []  # heading styles in order of first use = levels
    stack: list[str] = []
    sections: list[Section] = []
    current: Section | None = None
    pending: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        over = False
        title = None
        # overline + title + underline
        if (
            i + 2 < len(lines)
            and line.strip()
            and _is_underline(line, lines[i + 1].strip())
            and lines[i + 2].rstrip() == line.rstrip()
            and lines[i + 1].strip()
        ):
            title, over, char, step = lines[i + 1].strip(), True, line.strip()[0], 3
        elif (
            i + 1 < len(lines)
            and line.strip()
            and not line.startswith(" ")
            and _is_underline(lines[i + 1], line)
            and not _is_underline(line, line)
        ):
            title, char, step = line.strip(), lines[i + 1].strip()[0], 2
        if title is None:
            (current.lines if current else pending).append(line)
            i += 1
            continue
        style = (char, over)
        if style not in styles:
            styles.append(style)
        level = styles.index(style)
        stack[:] = stack[:level] + [inline(title)]
        anchor = "" if level == 0 else slugify(inline(title))
        current = Section(path, anchor, list(stack), [])
        sections.append(current)
        i += step
    if sections and pending:
        sections[0].lines[:0] = pending
    return sections


def page_documents(path: str, text: str, minor: str) -> list[dict]:
    """BEIR corpus rows for one page. Short sections are folded into the previous one."""
    rows: list[dict] = []
    seen: dict[str, int] = {}
    for sec in split_sections(path, text):
        body = "\n".join(clean_lines(sec.lines)).strip()
        if rows and len(body.split()) < MIN_WORDS:
            if body:
                rows[-1]["text"] += f"\n\n{sec.titles[-1]}\n{body}"
            continue
        if not body:
            continue
        doc_id = sec.doc_id
        if doc_id in seen:  # repeated heading text on one page: Sphinx appends -1, -2, ...
            seen[doc_id] += 1
            doc_id = f"{doc_id}-{seen[doc_id]}"
        else:
            seen[doc_id] = 0
        anchor = doc_id.split("#", 1)[1] if "#" in doc_id else ""
        rows.append(
            {
                "_id": doc_id,
                "title": sec.title,
                "text": body,
                "metadata": {
                    "url": DOCS_URL.format(minor=minor, path=path, anchor=anchor).rstrip("#"),
                },
            }
        )
    return rows


def fetch_sdist(cache: Path) -> bytes:
    if cache.exists():
        payload = cache.read_bytes()
    else:
        resp = httpx.get(SDIST_URL, follow_redirects=True, timeout=300)
        resp.raise_for_status()
        payload = resp.content
    digest = hashlib.sha256(payload).hexdigest()
    if digest != SDIST_SHA256:
        raise RuntimeError(f"Django sdist checksum mismatch: {digest} != {SDIST_SHA256}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(payload)
    return payload


def iter_doc_pages(payload: bytes):
    """(path, text) for every included .txt page in the sdist, sorted by path."""
    prefix = f"django-{DJANGO_VERSION}/docs/"
    pages = []
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
        for member in tar.getmembers():
            name = member.name
            if not (member.isfile() and name.startswith(prefix) and name.endswith(".txt")):
                continue
            rel = name[len(prefix) : -len(".txt")]
            if rel.split("/")[0] not in INCLUDE_DIRS:
                continue
            f = tar.extractfile(member)
            if f is not None:
                pages.append((rel, f.read().decode("utf-8")))
    return sorted(pages)


def build_corpus(payload: bytes) -> list[dict]:
    minor = ".".join(DJANGO_VERSION.split(".")[:2])
    pages = iter_doc_pages(payload)
    _LABELS.clear()
    for _, text in pages:
        _LABELS.update(collect_labels(text))
    _LABELS.update({k: inline(v) for k, v in _LABELS.items()})
    rows: list[dict] = []
    for path, text in pages:
        rows.extend(page_documents(path, text, minor))
    return rows


def write_evalset(target: Path, evalset: Path = EVALSET_DIR) -> dict[str, int]:
    """queries.jsonl plus qrels/test.tsv (every question) and qrels/verified.tsv (only the
    questions a person has checked) from the committed eval set."""
    qfile = evalset / "questions.jsonl"
    questions = (
        [json.loads(line) for line in qfile.open() if line.strip()] if qfile.exists() else []
    )
    questions = [q for q in questions if not q.get("rejected")]
    (target / "qrels").mkdir(parents=True, exist_ok=True)
    with (target / "queries.jsonl").open("w") as f:
        for q in questions:
            f.write(json.dumps({"_id": q["id"], "text": q["question"]}) + "\n")
    counts = {}
    for split, keep in (("test", lambda q: True), ("verified", lambda q: q["verified"])):
        rows = [q for q in questions if keep(q)]
        with (target / "qrels" / f"{split}.tsv").open("w") as f:
            f.write("query-id\tcorpus-id\tscore\n")
            for q in rows:
                for doc_id in q["relevant"]:
                    f.write(f"{q['id']}\t{doc_id}\t1\n")
        counts[split] = len(rows)
    return counts


def build(target: Path, cache: Path = Path("data/cache") / f"django-{DJANGO_VERSION}.tar.gz"):
    rows = build_corpus(fetch_sdist(cache))
    target.mkdir(parents=True, exist_ok=True)
    with (target / "corpus.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = write_evalset(target)
    words = sorted(len(r["text"].split()) for r in rows)
    print(
        f"django-docs {DJANGO_VERSION}: {len(rows)} sections, median {words[len(words) // 2]} "
        f"words, p90 {words[int(len(words) * 0.9)]}; {counts['test']} questions "
        f"({counts['verified']} hand-verified) -> {target}"
    )


if __name__ == "__main__":
    from raglab.datasets import dataset_dir

    build(dataset_dir("django-docs"))
