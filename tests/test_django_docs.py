import json

from raglab.corpora import django_docs
from raglab.corpora.django_docs import clean_lines, page_documents, slugify, write_evalset
from raglab.corpora.evalset import sample_sections
from raglab.datasets import load_beir

PAGE = """\
===================
How to use sessions
===================

.. module:: django.contrib.sessions
   :synopsis: Provides session management for Django projects.

Django provides full support for anonymous sessions. Cookies contain a session
ID, not the data itself (unless you're using the :ref:`cookie based backend
<cookie-session-backend>`).

.. _configuring-sessions:

Configuring the session engine
==============================

By default, Django stores sessions in your database (using the model
``django.contrib.sessions.models.Session``). Set :setting:`SESSION_ENGINE` to
change it, or see :class:`~django.contrib.sessions.backends.db.SessionStore`.

.. warning::

    Only use cache-based sessions with Memcached or Redis.

.. code-block:: python

    SESSION_ENGINE = "django.contrib.sessions.backends.cache"

Tiny
----

Too short.

.. versionadded:: 6.1

    A new option.

Using database-backed sessions
------------------------------

Add ``'django.contrib.sessions'`` to :setting:`INSTALLED_APPS`, then run
``manage.py migrate`` to install the single database table that stores session
data. This is the default backend and needs no other configuration at all.

.. _Django docs: https://docs.djangoproject.com/
"""


def test_slugify_matches_sphinx_anchors():
    assert slugify("Using database-backed sessions") == "using-database-backed-sessions"
    assert slugify("filter()") == "filter"
    assert slugify("How Django knows to UPDATE vs. INSERT") == (
        "how-django-knows-to-update-vs-insert"
    )


def test_inline_markup_becomes_plain_text():
    text = "\n".join(
        clean_lines(
            [
                "Use :class:`~django.db.models.Q` or ``F()``, see :doc:`the docs",
                "</topics/db>` and :setting:`DEBUG`.",
                ".. note::",
                "    Careful.",
                ".. toctree::",
                "   :maxdepth: 1",
                "",
                "   intro/index",
                "After.",
            ]
        )
    )
    assert text.startswith("Use Q or F(), see the docs and DEBUG.")
    assert "Note:" in text and "Careful." in text
    assert "toctree" not in text and "intro/index" not in text and "maxdepth" not in text
    assert text.endswith("After.")


def test_page_split_into_sections_with_anchors_titles_and_urls():
    rows = page_documents("topics/http/sessions", PAGE, "6.1")
    ids = [r["_id"] for r in rows]
    assert ids == [
        "topics/http/sessions",
        "topics/http/sessions#configuring-the-session-engine",
        "topics/http/sessions#using-database-backed-sessions",
    ]  # "Tiny" is shorter than MIN_WORDS, so it is folded into the section before it
    engine = rows[1]
    assert engine["title"] == "How to use sessions › Configuring the session engine"
    assert "Tiny\nToo short." in engine["text"]
    assert "New in Django 6.1." in engine["text"]
    assert "SESSION_ENGINE" in engine["text"] and "SessionStore" in engine["text"]
    assert ".. " not in engine["text"] and ":setting:" not in engine["text"]
    assert engine["metadata"]["url"] == (
        "https://docs.djangoproject.com/en/6.1/topics/http/sessions/#configuring-the-session-engine"
    )
    assert "Django docs" not in rows[2]["text"]  # link target line dropped
    assert "synopsis" not in rows[0]["text"]


def test_evalset_writes_beir_files_and_a_verified_split(tmp_path):
    evalset = tmp_path / "evalset"
    evalset.mkdir()
    questions = [
        {"id": "q1", "question": "how do sessions work", "relevant": ["a"], "verified": True},
        {"id": "q2", "question": "where is data stored", "relevant": ["b"], "verified": False},
        {"id": "q3", "question": "bad", "relevant": ["a"], "verified": False, "rejected": True},
    ]
    (evalset / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in questions))
    target = tmp_path / "django-docs"
    target.mkdir()
    corpus = [{"_id": "a", "title": "A", "text": "sessions"}, {"_id": "b", "text": "data"}]
    (target / "corpus.jsonl").write_text("".join(json.dumps(r) + "\n" for r in corpus))

    assert write_evalset(target, evalset) == {"test": 2, "verified": 1}
    ds = load_beir(target, split="test")
    assert ds.qrels == {"q1": {"a": 1}, "q2": {"b": 1}}  # rejected question left out
    assert load_beir(target, split="verified").qrels == {"q1": {"a": 1}}


def test_sample_is_seeded_and_spread_across_directories():
    rows = [
        {"_id": f"{d}/page#s{i}", "title": "t", "text": "word " * 100}
        for d in ("ref", "topics", "howto")
        for i in range(20)
    ]
    a, b = sample_sections(rows, 9), sample_sections(rows, 9)
    assert [r["_id"] for r in a] == [r["_id"] for r in b]
    assert sorted({r["_id"].split("/")[0] for r in a}) == ["howto", "ref", "topics"]
    assert len({r["_id"] for r in a}) == 9


def test_pinned_sdist_is_checked(tmp_path):
    bad = tmp_path / "django.tar.gz"
    bad.write_bytes(b"not django")
    try:
        django_docs.fetch_sdist(bad)
    except RuntimeError as exc:
        assert "checksum" in str(exc)
    else:
        raise AssertionError("a tampered archive must be rejected")
