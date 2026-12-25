"""End-to-end grid run on a tiny synthetic BEIR-layout corpus with fake components."""

import json

import pytest
import yaml

pytest.importorskip("ragline.runtime.pipeline", reason="ragline.runtime.pipeline not importable yet")

from ragline.bench.report import check_gate, gate_main, render_report
from ragline.bench.runner import bench_main

TOPICS = {
    "volcano": "Volcanoes erupt molten lava and ash when magma pressure builds under the crust.",
    "photosynthesis": "Plants convert sunlight, water and carbon dioxide into glucose through photosynthesis.",
    "insulin": "Insulin is a hormone made by the pancreas that regulates blood glucose levels.",
    "glacier": "Glaciers are slow rivers of ice that carve valleys as they move downhill.",
    "neutron": "Neutron stars are collapsed stellar cores made almost entirely of neutrons.",
    "vaccine": "Vaccines train the immune system to recognise a pathogen without causing disease.",
}
QUESTIONS = {
    "volcano": "why do volcanoes erupt lava",
    "photosynthesis": "how do plants make glucose from sunlight",
    "insulin": "which hormone regulates blood glucose",
    "glacier": "how do glaciers carve valleys",
    "neutron": "what are neutron stars made of",
    "vaccine": "how do vaccines train the immune system",
}


def _write_corpus(root):
    root.mkdir()
    (root / "qrels").mkdir()
    with (root / "corpus.jsonl").open("w", encoding="utf-8") as fh:
        for t, text in TOPICS.items():
            fh.write(json.dumps({"_id": f"doc-{t}", "title": t.title(), "text": text}) + "\n")
        for i in range(20):  # filler distractors
            fh.write(
                json.dumps(
                    {
                        "_id": f"filler-{i}",
                        "title": f"Note {i}",
                        "text": f"Miscellaneous archive note number {i} about office supplies.",
                    }
                )
                + "\n"
            )
    with (root / "queries.jsonl").open("w", encoding="utf-8") as fh:
        for t, q in QUESTIONS.items():
            fh.write(json.dumps({"_id": f"q-{t}", "text": q}) + "\n")
    with (root / "qrels" / "test.tsv").open("w", encoding="utf-8") as fh:
        fh.write("query-id\tcorpus-id\tscore\n")
        for t in TOPICS:
            fh.write(f"q-{t}\tdoc-{t}\t1\n")


def test_grid_end_to_end(tmp_path, capsys):
    _write_corpus(tmp_path / "synthetic")
    cfg = {
        "name": "unit",
        "seed": 1,
        "data_dir": str(tmp_path / "data"),
        "cache_dir": str(tmp_path / "cache"),
        "results_dir": str(tmp_path / "results"),
        "report_path": str(tmp_path / "RESULTS.md"),
        "datasets": [{"name": "synthetic", "path": str(tmp_path / "synthetic"), "max_corpus_docs": 16}],
        "chunkers": {
            "fixed-120": {"type": "fixed", "chunk_size": 120, "chunk_overlap": 0},
            "recursive-200": {"type": "recursive", "chunk_size": 200, "chunk_overlap": 20},
        },
        "modes": ["dense", "bm25", "hybrid"],
        "rerank": [False, True],
        "embedder": {"type": "fake"},
        "reranker": {"type": "fake"},
        "llm": {"type": "fake"},
        "judge_llm": {"type": "fake"},
        "depth": 10,
        "candidates": 20,
        "rerank_top_n": 10,
        "warmup": 1,
        "answers": {"enabled": True, "n_queries": 3},
    }
    cfg_path = tmp_path / "bench.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    out = bench_main(str(cfg_path))
    res = json.loads(out.read_text(encoding="utf-8"))

    assert res["datasets"]["synthetic"]["corpus_used"] == 16
    assert res["datasets"]["synthetic"]["corpus_relevant"] == 6
    assert len(res["rows"]) == 2 * 3 * 2
    for r in res["rows"]:
        assert 0.0 <= r["ndcg@10"] <= 1.0 and r["n_queries"] == 6
        assert r["p95_ms"] >= r["p50_ms"] >= 0
    bm25 = [r for r in res["rows"] if r["mode"] == "bm25" and not r["rerank"]]
    assert max(r["recall@10"] for r in bm25) >= 0.8  # the lexical signal in the toy corpus is strong

    # answers: best cell + dense baseline, judged offline and labelled as such
    assert 1 <= len(res["answers"]) <= 2
    assert res["judge"] == "fake (offline heuristic)"
    assert res["env"]["components"]["llm"]["type"] == "fake"
    for a in res["answers"]:
        assert a["n"] == 3 and len(a["items"]) == 3

    md = (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    assert "## Findings" in md and "fake (offline heuristic)" in md and "★" in md

    # second run reuses the cached index (nothing re-embedded)
    out2 = bench_main(str(cfg_path), report=False)
    res2 = json.loads(out2.read_text(encoding="utf-8"))
    assert all(i["counts"].get("chunks_embedded", 0) == 0 for i in res2["ingest"])

    # gate
    th = {
        "datasets": {
            "synthetic": {
                "best_min": {"recall@10": 0.5},
                "cells": [{"chunker": "fixed-120", "mode": "bm25", "rerank": False, "min": {"recall@10": 0.1}}],
            }
        }
    }
    assert check_gate(res, th) == []
    bad = {"datasets": {"synthetic": {"best_min": {"ndcg@10": 1.01}}, "missing": {"best_min": {"ndcg@10": 0.1}}}}
    fails = check_gate(res, bad)
    assert len(fails) == 2 and any("missing: no results" in f for f in fails)
    th_path = tmp_path / "th.yaml"
    th_path.write_text(yaml.safe_dump(th), encoding="utf-8")
    assert gate_main(out, th_path) == 0
    assert "Ragline benchmark results" in render_report(res)


def test_corpus_key_ignores_data_folder_location():
    """Moving data/ (e.g. to another drive behind a junction) must keep the bench cache."""
    from types import SimpleNamespace

    from ragline.bench.runner import _corpus_key

    cfg = SimpleNamespace(parser={}, cleaners=[], embedder={"type": "fake"})
    a = SimpleNamespace(source={"type": "jsonl", "path": r"C:\work\ragline\data\beir\scifact\corpus.jsonl"})
    b = SimpleNamespace(source={"type": "jsonl", "path": "/mnt/d/cache/data/beir/scifact/corpus.jsonl"})
    c = SimpleNamespace(source={"type": "jsonl", "path": "/mnt/d/cache/data/beir/fiqa/corpus.jsonl"})
    assert _corpus_key(a, cfg) == _corpus_key(b, cfg)
    assert _corpus_key(a, cfg) != _corpus_key(c, cfg)
