"""The pgvector store must behave exactly like the local store.

Runs only with ``-m pg`` and a reachable Postgres+pgvector (``RAGLINE_PG_DSN``);
CI starts one as a service container. Each test uses its own schema.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest

from ragline.config import Component
from tests.conftest import offline_config

pytestmark = pytest.mark.pg


@pytest.fixture
def pg_pipeline(tmp_path: Path, docs_dir: Path):
    if not os.environ.get("RAGLINE_PG_DSN"):
        pytest.skip("RAGLINE_PG_DSN not set")
    from ragline.runtime.pipeline import Pipeline

    schema = "t_" + uuid.uuid4().hex[:8]
    cfg = offline_config(tmp_path, docs_dir, store=Component(type="pgvector", schema=schema))
    p = Pipeline(cfg)
    yield p
    p.store._x(f"DROP SCHEMA {schema} CASCADE")
    p.close()


def test_pg_incremental_and_swap(pg_pipeline, docs_dir: Path) -> None:
    p = pg_pipeline
    first = p.ingest()
    assert first.counts["added"] == 3
    second = p.ingest()
    assert second.counts["unchanged"] == 3 and second.counts["chunks_embedded"] == 0
    (docs_dir / "coffee.txt").unlink()
    third = p.ingest(activate=False)
    assert "coffee.txt" in {d["doc_id"] for d in p.store.documents()}  # old version still live
    p.store.activate(third.version)
    assert "coffee.txt" not in {d["doc_id"] for d in p.store.documents()}


def test_pg_search_and_filters(pg_pipeline) -> None:
    p = pg_pipeline
    p.ingest()
    hits = p.retrieve("wind turbines electricity", k=3, mode="dense", rerank=False)
    assert hits[0].chunk.doc_id == "wind.md"
    only = p.retrieve("electricity", k=5, mode="dense", rerank=False, filters={"ext": "txt"})
    assert only and all(h.chunk.doc_id == "coffee.txt" for h in only)
    ranged = p.retrieve("electricity", k=5, mode="dense", rerank=False, filters={"size": {"$gte": 0}})
    assert ranged
