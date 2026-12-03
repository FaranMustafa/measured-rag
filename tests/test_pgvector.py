"""Integration tests against a real Postgres + pgvector (docker compose up -d).

Skipped when no database is reachable, so the unit suite runs anywhere.
"""

import numpy as np
import psycopg
import pytest

from raglab.stores.memory import MemoryVectorStore
from raglab.stores.pgvector import PgVectorStore, database_url


def _db_available() -> bool:
    try:
        psycopg.connect(database_url(), connect_timeout=2).close()
        return True
    except psycopg.OperationalError:
        return False


pytestmark = pytest.mark.skipif(not _db_available(), reason="pgvector database not reachable")


@pytest.fixture
def store():
    s = PgVectorStore("pytest_collection", dim=32)
    s.reset()
    yield s
    s.conn.execute(f"DROP TABLE IF EXISTS {s.table}")
    s.close()


def test_hnsw_matches_exact_search_on_small_collection(store):
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(500, 32)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ids = [f"c{i}" for i in range(500)]
    doc_ids = [f"d{i // 2}" for i in range(500)]
    store.add(ids, doc_ids, ["text"] * 500, vecs)
    exact = MemoryVectorStore()
    exact.add(ids, doc_ids, ["text"] * 500, vecs)

    assert store.count() == 500
    assert store.uses_index()  # otherwise this would be comparing exact search to itself
    overlap = []
    for q in rng.normal(size=(20, 32)).astype(np.float32):
        q /= np.linalg.norm(q)
        got = store.search(q, 10)
        want = exact.search(q, 10)
        assert got[0][2] == pytest.approx(want[0][2], abs=1e-4)  # cosine, not distance
        overlap.append(len({g[0] for g in got} & {w[0] for w in want}) / 10)
    assert np.mean(overlap) >= 0.95  # HNSW recall@10 vs brute force


def test_deep_search_raises_ef_search(store):
    vecs = np.eye(32, dtype=np.float32)
    store.add([f"c{i}" for i in range(32)], ["d"] * 32, ["t"] * 32, vecs)
    store.ef_search = 10
    assert len(store.search(vecs[0], 30)) == 30


def test_planner_prefers_seq_scan_without_force_index():
    """Documents why force_index exists: small tables are seq-scanned by default."""
    s = PgVectorStore("pytest_noforce", dim=32, force_index=False)
    try:
        s.reset()
        vecs = np.random.default_rng(1).normal(size=(300, 32)).astype(np.float32)
        s.add([f"c{i}" for i in range(300)], ["d"] * 300, ["t"] * 300, vecs)
        assert not s.uses_index()
    finally:
        s.conn.execute(f"DROP TABLE IF EXISTS {s.table}")
        s.close()
