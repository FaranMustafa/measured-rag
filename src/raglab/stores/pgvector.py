"""Postgres + pgvector store with an HNSW index on cosine distance."""

from __future__ import annotations

import os
import re

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

DEFAULT_URL = "postgresql://raglab:raglab@localhost:5442/raglab"


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_URL)


class PgVectorStore:
    """One table per collection (dataset x chunking x model), so experiments never mix.

    ``ef_search`` trades recall for speed at query time (pgvector default: 40).

    ``force_index``: on small tables Postgres' cost model often prefers a sequential scan
    plus sort over the HNSW index, which silently turns "approximate search" into exact
    search. This store exists to measure the index, so by default it disables seq scans for
    its own session. ``uses_index()`` reports the plan actually chosen.
    """

    def __init__(
        self,
        collection: str,
        dim: int,
        url: str | None = None,
        m: int = 16,
        ef_construction: int = 64,
        ef_search: int = 100,
        force_index: bool = True,
    ):
        slug = re.sub(r"[^a-z0-9]+", "_", collection.lower()).strip("_")[:50]
        self.table = f"chunks_{slug}"
        self.dim = dim
        self.m, self.ef_construction, self.ef_search = m, ef_construction, ef_search
        self.conn = psycopg.connect(url or database_url(), autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(
            sql.SQL(
                "CREATE TABLE IF NOT EXISTS {} ("
                " id text PRIMARY KEY, doc_id text NOT NULL, text text NOT NULL,"
                " embedding vector({}) NOT NULL)"
            ).format(sql.Identifier(self.table), sql.Literal(dim))
        )
        self.conn.execute(sql.SQL("SET hnsw.ef_search = {}").format(sql.Literal(ef_search)))
        if force_index:
            self.conn.execute("SET enable_seqscan = off")

    def count(self) -> int:
        q = sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(self.table))
        return self.conn.execute(q).fetchone()[0]

    def reset(self) -> None:
        self.conn.execute(sql.SQL("TRUNCATE {}").format(sql.Identifier(self.table)))

    def add(self, ids: list[str], doc_ids: list[str], texts: list[str], vecs: np.ndarray) -> None:
        # COPY is the fast path for bulk loads; build the index afterwards, not during.
        copy = sql.SQL("COPY {} (id, doc_id, text, embedding) FROM STDIN WITH (FORMAT BINARY)")
        with self.conn.cursor() as cur, cur.copy(copy.format(sql.Identifier(self.table))) as cp:
            cp.set_types(["text", "text", "text", "vector"])
            for row in zip(ids, doc_ids, texts, np.asarray(vecs, dtype=np.float32), strict=True):
                cp.write_row(row)
        self.build_index()
        self.conn.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(self.table)))

    def build_index(self) -> None:
        self.conn.execute(
            sql.SQL(
                "CREATE INDEX IF NOT EXISTS {} ON {} USING hnsw (embedding vector_cosine_ops)"
                " WITH (m = {}, ef_construction = {})"
            ).format(
                sql.Identifier(f"{self.table}_hnsw"),
                sql.Identifier(self.table),
                sql.Literal(self.m),
                sql.Literal(self.ef_construction),
            )
        )

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, str, float]]:
        if k > self.ef_search:
            # HNSW returns at most ef_search rows; raise it for deep candidate lists.
            self.ef_search = k
            self.conn.execute(sql.SQL("SET hnsw.ef_search = {}").format(sql.Literal(k)))
        q = sql.SQL(
            "SELECT id, doc_id, 1 - (embedding <=> %s) AS score FROM {}"
            " ORDER BY embedding <=> %s LIMIT %s"
        ).format(sql.Identifier(self.table))
        vec = np.asarray(query, dtype=np.float32).ravel()
        rows = self.conn.execute(q, (vec, vec, k)).fetchall()
        return [(r[0], r[1], float(r[2])) for r in rows]

    def uses_index(self) -> bool:
        """True if the search query plan goes through the HNSW index."""
        q = sql.SQL("EXPLAIN SELECT id FROM {} ORDER BY embedding <=> %s LIMIT 10").format(
            sql.Identifier(self.table)
        )
        plan = " ".join(r[0] for r in self.conn.execute(q, (np.zeros(self.dim, np.float32),)))
        return f"{self.table}_hnsw" in plan

    def close(self) -> None:
        self.conn.close()
