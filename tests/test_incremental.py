"""Incremental indexing: hashing, re-embed only changes, deletes, versions, atomic swap, resume."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragline.runtime.pipeline import Pipeline
from tests.conftest import offline_config


def test_first_ingest_indexes_everything(pipeline: Pipeline) -> None:
    rep = pipeline.ingest()
    assert rep.status == "done" and rep.activated
    assert rep.counts["added"] == 3 and rep.counts["unchanged"] == 0
    assert rep.counts["chunks_embedded"] == rep.counts["chunks_total"] > 0
    assert pipeline.store.active_version() == rep.version
    assert {"load", "parse", "chunk", "embed", "index", "activate"} <= set(rep.stages)


def test_reingest_unchanged_copies_without_embedding(pipeline: Pipeline) -> None:
    first = pipeline.ingest()
    second = pipeline.ingest()
    assert second.version != first.version
    assert second.counts["unchanged"] == 3
    assert second.counts["added"] == second.counts["updated"] == 0
    assert second.counts["chunks_embedded"] == 0
    assert second.cost["embed_texts"] == 0  # not a single embedding call
    assert second.counts["chunks_total"] == first.counts["chunks_total"]


def test_changed_doc_only_reembeds_changed_chunks(pipeline: Pipeline, docs_dir: Path) -> None:
    pipeline.ingest()
    p = docs_dir / "solar.md"
    p.write_text(p.read_text(encoding="utf-8") + "\n\nNew paragraph about perovskite solar cells.", encoding="utf-8")
    rep = pipeline.ingest()
    assert rep.counts["updated"] == 1 and rep.counts["unchanged"] == 2
    # the old chunks of solar.md come from the embedding cache; only new text is embedded
    assert rep.counts["chunks_reused"] >= 1
    assert 1 <= rep.counts["chunks_embedded"] <= 2
    texts = " ".join(c.text for c in pipeline.store.chunks(doc_id="solar.md"))
    assert "perovskite" in texts


def test_deletes_propagate(pipeline: Pipeline, docs_dir: Path) -> None:
    pipeline.ingest()
    (docs_dir / "coffee.txt").unlink()
    rep = pipeline.ingest()
    assert rep.counts["deleted"] == 1
    assert "coffee.txt" not in {d["doc_id"] for d in pipeline.store.documents()}
    assert all(r.chunk.doc_id != "coffee.txt" for r in pipeline.retrieve("espresso coffee", k=5, mode="bm25"))


def test_atomic_swap_readers_see_old_version_until_activate(pipeline: Pipeline, docs_dir: Path) -> None:
    first = pipeline.ingest()
    (docs_dir / "new.md").write_text("# Hydro\n\nHydroelectric dams use falling water.", encoding="utf-8")
    staged = pipeline.ingest(activate=False)
    assert pipeline.store.active_version() == first.version
    assert "new.md" not in {d["doc_id"] for d in pipeline.store.documents()}
    assert "new.md" in {d["doc_id"] for d in pipeline.store.documents(staged.version)}
    pipeline.store.activate(staged.version)
    assert "new.md" in {d["doc_id"] for d in pipeline.store.documents()}


def test_rollback_to_retained_version(pipeline: Pipeline, docs_dir: Path) -> None:
    first = pipeline.ingest()
    (docs_dir / "wind.md").unlink()
    pipeline.ingest()
    pipeline.store.activate(first.version)
    assert "wind.md" in {d["doc_id"] for d in pipeline.store.documents()}


def test_old_versions_are_garbage_collected(pipeline: Pipeline) -> None:
    for _ in range(5):
        pipeline.ingest()
    assert len(pipeline.store.list_versions()) <= 3  # keep_versions default


def test_config_change_forces_reprocessing(tmp_path: Path, docs_dir: Path) -> None:
    p1 = Pipeline(offline_config(tmp_path, docs_dir))
    p1.ingest()
    p1.close()
    cfg = offline_config(tmp_path, docs_dir, chunker={"type": "fixed", "chunk_size": 120, "chunk_overlap": 0})
    with Pipeline(cfg) as p2:
        rep = p2.ingest()
    assert rep.counts["unchanged"] == 0 and rep.counts["updated"] == 3


def test_parse_failure_is_recorded_and_run_continues(pipeline: Pipeline, docs_dir: Path) -> None:
    (docs_dir / "broken.pdf").write_bytes(b"%PDF-1.4 this is not really a pdf")
    pipeline.cfg.runtime.max_retries = 0
    rep = pipeline.ingest()
    assert rep.status == "done"
    assert rep.counts["failed"] == 1
    assert any(e["doc_id"] == "broken.pdf" for e in rep.errors)
    assert len(pipeline.store.documents()) == 3


def test_resume_after_crash(tmp_path: Path, docs_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = offline_config(tmp_path, docs_dir)
    p = Pipeline(cfg)
    calls = {"n": 0}
    real = p.store.upsert_document

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 3:  # crash on the third document
            raise RuntimeError("simulated crash")
        return real(*a, **kw)

    monkeypatch.setattr(p.store, "upsert_document", flaky)
    with pytest.raises(RuntimeError):
        p.ingest()
    assert p.store.active_version() is None  # nothing half-built went live
    monkeypatch.setattr(p.store, "upsert_document", real)
    rep = p.ingest(resume=True)
    assert rep.resumed and rep.status == "done"
    assert len(p.store.documents()) == 3
    # the first batch (2 docs) was checkpointed, so only the remaining doc is reprocessed
    assert rep.counts["added"] == 1
    p.close()


# --- safety: config typos, mass deletes, stale caches, unfinished versions, duplicates ---


def test_embedder_param_change_never_reuses_old_vectors(tmp_path: Path, docs_dir: Path) -> None:
    from ragline.config import Component

    a = Pipeline(offline_config(tmp_path, docs_dir, embedder=Component(type="fake", dim=128, trigrams=True)))
    a.ingest()
    a.close()
    b = Pipeline(offline_config(tmp_path, docs_dir, embedder=Component(type="fake", dim=128, trigrams=False)))
    rep = b.ingest()
    assert rep.counts["chunks_reused"] == 0 and rep.counts["chunks_embedded"] == rep.counts["chunks_total"]
    b.close()


def test_config_typos_are_rejected(tmp_path: Path, docs_dir: Path) -> None:
    from pydantic import ValidationError

    from ragline.config import PipelineConfig

    with pytest.raises(ValidationError, match="source"):
        PipelineConfig.model_validate({"source": [{"type": "local", "path": "x"}]})
    with pytest.raises(ValidationError, match="batchsize"):
        PipelineConfig.model_validate({"runtime": {"batchsize": 5}})


def test_empty_listing_does_not_wipe_the_live_index(pipeline: Pipeline, docs_dir: Path) -> None:
    from ragline.errors import ConflictError

    first = pipeline.ingest()
    for f in docs_dir.iterdir():
        f.unlink()
    with pytest.raises(ConflictError, match="would delete 3 of 3"):
        pipeline.ingest()
    assert pipeline.store.active_version() == first.version
    assert len(pipeline.store.documents()) == 3
    rep = pipeline.ingest(allow_mass_delete=True)
    assert rep.activated and pipeline.store.documents() == []


def test_unfinished_version_cannot_be_activated(pipeline: Pipeline, docs_dir: Path) -> None:
    from ragline.errors import ConflictError, NotFoundError

    first = pipeline.ingest()
    staging = pipeline.store.create_version(pipeline.embedder.dim, "fp", note="half built")
    with pytest.raises(ConflictError):
        pipeline.activate(staging)
    with pytest.raises(NotFoundError):
        pipeline.activate("v-nope")
    unpublished = pipeline.ingest(activate=False)
    pipeline.activate(unpublished.version)  # a finished --no-activate run is fine
    pipeline.activate(first.version)  # and so is rolling back
    assert pipeline.store.active_version() == first.version


def test_failed_staging_versions_are_cleaned_up(tmp_path: Path, docs_dir: Path, monkeypatch) -> None:
    rt = {"batch_size": 2, "concurrency": 2, "trace": "file", "max_retries": 0}
    p = Pipeline(offline_config(tmp_path, docs_dir, runtime=rt))
    p.ingest()

    def boom(*a, **k):
        raise RuntimeError("embedder down")

    (docs_dir / "new.md").write_text("# New\n\nA brand new document about tidal power.", encoding="utf-8")
    monkeypatch.setattr(p.embedder, "embed_documents", boom)
    with pytest.raises(RuntimeError):
        p.ingest()
    assert any(v["status"] == "staging" for v in p.store.list_versions())
    monkeypatch.undo()
    p.ingest()
    assert not any(v["status"] == "staging" for v in p.store.list_versions())
    p.close()


def test_duplicate_stays_dropped_on_the_next_run(tmp_path: Path) -> None:
    from tests.conftest import write_docs

    text = "Solar panels convert sunlight into electricity using photovoltaic cells in every season."
    docs = write_docs(tmp_path / "dups", {"a.txt": text, "b.txt": text})
    p = Pipeline(offline_config(tmp_path, docs))
    first = p.ingest()
    assert first.counts["dropped"] == 1
    second = p.ingest()
    ids = [d["doc_id"] for d in p.store.documents()]
    assert len(ids) == 1, ids
    assert second.counts["dropped"] == 1 and second.counts["added"] == 0
    # once the kept twin changes, the old duplicate is unique again and gets indexed
    kept = Path(ids[0]).name if Path(ids[0]).name in ("a.txt", "b.txt") else "a.txt"
    (docs / kept).write_text("Wind turbines turn moving air into electricity offshore.", encoding="utf-8")
    p.ingest()
    assert len(p.store.documents()) == 2
    p.close()


def test_ingesting_one_source_keeps_the_others(tmp_path: Path) -> None:
    from ragline.config import Component
    from tests.conftest import write_docs

    d1 = write_docs(tmp_path / "one", {"x.md": "# X\n\nAlpha document about glaciers and ice sheets."})
    d2 = write_docs(tmp_path / "two", {"y.md": "# Y\n\nBeta document about coral reefs and atolls."})
    cfg = offline_config(
        tmp_path, d1, sources=[Component(type="local", path=str(d1)), Component(type="local", path=str(d2))]
    )
    p = Pipeline(cfg)
    p.ingest()
    assert len(p.store.documents()) == 2
    p.ingest(connectors=p.connectors()[:1])
    assert len(p.store.documents()) == 2
    p.close()


def test_query_refuses_an_index_built_by_another_embedder(tmp_path: Path, docs_dir: Path) -> None:
    from ragline.config import Component
    from ragline.errors import ConflictError

    a = Pipeline(offline_config(tmp_path, docs_dir))
    a.ingest()
    a.close()
    b = Pipeline(offline_config(tmp_path, docs_dir, embedder=Component(type="fake", dim=64)))
    with pytest.raises(ConflictError, match="64-d"):
        b.retrieve("solar", mode="dense")
    assert b.retrieve("solar", mode="bm25")  # keyword search still works
    b.ingest()
    assert b.retrieve("solar", mode="dense")
    b.close()


def test_answer_cost_is_per_request(pipeline: Pipeline) -> None:
    from concurrent.futures import ThreadPoolExecutor

    pipeline.ingest()
    pipeline.cost.add_llm("claude-sonnet-5-6", 1_000_000, 0)  # someone else's spend, before and during
    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(lambda q: pipeline.answer(q), ["solar panels", "wind turbines"] * 4))
    assert all(a.usage["usd"] >= 0 for a in answers)
    assert all(a.usage["usd"] < 1 for a in answers)  # the 1M-token charge is not attributed to any answer
