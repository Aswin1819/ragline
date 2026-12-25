"""Retrieval modes, RRF fusion, filters, reranking, answer generation, and the HTTP API."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ragline.api.app import create_app
from ragline.generation.answer import generate_answer
from ragline.generation.llm import FakeLLM, llm_cost_usd
from ragline.interfaces import match_filters
from ragline.retrieval.bm25 import BM25Index
from ragline.retrieval.retriever import rrf_fuse
from ragline.runtime.pipeline import Pipeline
from ragline.types import Chunk, ScoredChunk


def sc(cid: str, score: float = 1.0, text: str = "") -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(chunk_id=cid, doc_id=cid.split("#")[0], text=text or cid), score=score)


def test_rrf_rewards_agreement() -> None:
    fused = rrf_fuse({"dense": [sc("a"), sc("b"), sc("c")], "bm25": [sc("b"), sc("d"), sc("a")]}, rrf_k=60)
    assert [f.chunk.chunk_id for f in fused][:2] == ["b", "a"]
    b = fused[0]
    assert b.ranks == {"dense": 2, "bm25": 1, "rrf": 1}
    assert b.score == pytest.approx(1 / 62 + 1 / 61)


def test_bm25_ranks_exact_term_match_first() -> None:
    chunks = [
        Chunk("a#0", "a", "the cat sat on the mat"),
        Chunk("b#0", "b", "quantum chromodynamics lattice"),
        Chunk("c#0", "c", "cats and dogs"),
    ]
    res = BM25Index(chunks).search("lattice quantum", k=3)
    assert res[0].chunk.doc_id == "b" and len(res) == 1  # only docs containing query terms are returned


@pytest.mark.parametrize(
    "filters,expected",
    [
        ({"lang": "en"}, True),
        ({"lang": "de"}, False),
        ({"year": {"$gte": 2020}}, True),
        ({"year": {"$lt": 2020}}, False),
        ({"tag": {"$in": ["x", "y"]}}, True),
        ({"missing": 1}, False),
        ({"tags": "b"}, True),
    ],
)
def test_match_filters(filters, expected) -> None:
    meta = {"lang": "en", "year": 2021, "tag": "x", "tags": ["a", "b"]}
    assert match_filters(meta, filters) is expected


def test_modes_and_filters_end_to_end(pipeline: Pipeline) -> None:
    pipeline.ingest()
    for mode in ("dense", "bm25", "hybrid"):
        hits = pipeline.retrieve("how do wind turbines make electricity", k=3, mode=mode, rerank=False)
        assert hits and hits[0].chunk.doc_id == "wind.md", mode
    hybrid = pipeline.retrieve("wind turbines", k=3, mode="hybrid", rerank=False)
    assert {"dense", "bm25", "rrf"} <= set(hybrid[0].scores)
    only_txt = pipeline.retrieve("electricity", k=5, mode="hybrid", rerank=False, filters={"ext": "txt"})
    assert only_txt and all(h.chunk.doc_id == "coffee.txt" for h in only_txt)


def test_rerank_sets_scores(pipeline: Pipeline) -> None:
    pipeline.ingest()
    hits = pipeline.retrieve("espresso coffee pressure", k=3, mode="hybrid", rerank=True)
    assert hits[0].chunk.doc_id == "coffee.txt"
    assert "rerank" in hits[0].scores and hits[0].ranks["rerank"] == 1


def test_answer_cites_and_abstains(pipeline: Pipeline) -> None:
    pipeline.ingest()
    a = pipeline.answer("How long does a typical espresso shot take?", rerank=False)
    assert not a.abstained
    assert a.citations and a.citations[0].doc_id == "coffee.txt"
    no = pipeline.answer("Who won the 1998 football world cup final?", rerank=False)
    assert no.abstained


def test_retrieval_gate_abstains_without_llm_call() -> None:
    llm = FakeLLM()
    a = generate_answer(llm, "q", [sc("a#0", score=0.01, text="x")], min_score=0.5)
    assert a.abstained and "min_score" in a.abstain_reason and not llm.calls


def test_invalid_citations_are_dropped() -> None:
    llm = FakeLLM(responses={"Question": "Paris is the capital [1][7]."})
    a = generate_answer(llm, "capital?", [sc("a#0", text="Paris is the capital of France.")])
    assert [c.marker for c in a.citations] == [1] and a.usage["invalid_citations"] == 1


def test_cost_tracking() -> None:
    assert llm_cost_usd("claude-sonnet-5-6", 1_000_000, 100_000) == pytest.approx(2.0 + 1.0)


def test_api_endpoints(pipeline: Pipeline) -> None:
    pipeline.ingest()
    client = TestClient(create_app(pipeline), headers={"X-Ragline": "1"})
    assert client.get("/api/health").json()["status"] == "ok"
    stats = client.get("/api/stats").json()
    assert stats["n_docs"] == 3 and stats["runs"]
    docs = client.get("/api/documents", params={"q": "wind"}).json()
    assert docs["total"] == 1
    detail = client.get("/api/documents/wind.md").json()
    assert detail["chunks"] and detail["chunks"][0]["doc_id"] == "wind.md"
    r = client.post(
        "/api/retrieve", json={"query": "solar panels", "k": 2, "mode": "hybrid", "rerank": False, "filters": None}
    ).json()
    assert r["results"][0]["doc_id"] == "solar.md" and "total" in r["timings_ms"]
    cmp_ = client.post(
        "/api/compare",
        json={
            "query": "solar",
            "k": 3,
            "configs": [{"mode": "dense"}, {"mode": "bm25"}, {"mode": "hybrid", "rerank": True}],
        },
    ).json()
    assert [run["label"] for run in cmp_["runs"]] == ["dense", "bm25", "hybrid + rerank"]
    ans = client.post("/api/answer", json={"query": "What do batteries store?", "rerank": False}).json()
    assert "citations" in ans and "contexts" in ans
    assert client.get("/api/documents/nope").status_code == 404
    assert client.get("/config.js").status_code == 200


def test_hashing_embedder_is_normalised_and_deterministic() -> None:
    from ragline.embedding import HashingEmbedder

    e = HashingEmbedder(dim=64)
    a, b = e.embed_documents(["hello world", "hello world"])
    assert np.allclose(a, b) and np.isclose(np.linalg.norm(a), 1.0)
