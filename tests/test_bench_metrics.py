import math

import pytest

from ragline.bench import metrics as M


def test_recall_precision_mrr_basic():
    ranking = ["d3", "d1", "d9", "d2"]
    qrels = {"d1": 1, "d2": 1, "d7": 1}
    assert M.recall_at_k(ranking, qrels, 2) == pytest.approx(1 / 3)
    assert M.recall_at_k(ranking, qrels, 4) == pytest.approx(2 / 3)
    assert M.precision_at_k(ranking, qrels, 2) == pytest.approx(0.5)
    assert M.precision_at_k(ranking, qrels, 10) == pytest.approx(0.2)  # divides by k, like trec_eval
    assert M.mrr_at_k(ranking, qrels, 10) == pytest.approx(0.5)
    assert M.mrr_at_k(ranking, qrels, 1) == 0.0
    assert M.hit_at_k(ranking, qrels, 2) == 1.0


def test_zero_grade_is_not_relevant_and_empty_qrels():
    assert M.recall_at_k(["a"], {"a": 0}, 10) == 0.0
    assert M.ndcg_at_k(["a"], {}, 10) == 0.0


def test_ndcg_binary_matches_hand_computation():
    ranking = ["x", "a", "y", "b"]
    qrels = {"a": 1, "b": 1}
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert M.ndcg_at_k(ranking, qrels, 10) == pytest.approx(dcg / idcg)


def test_ndcg_graded_linear_gain_like_pytrec_eval():
    # grades 2 and 1, retrieved in the wrong order
    ranking = ["b", "a"]
    qrels = {"a": 2, "b": 1}
    dcg = 1 / math.log2(2) + 2 / math.log2(3)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert M.ndcg_at_k(ranking, qrels, 10) == pytest.approx(dcg / idcg)
    assert M.ndcg_at_k(["a", "b"], qrels, 10) == pytest.approx(1.0)


def test_ndcg_cutoff_and_perfect():
    qrels = {f"d{i}": 1 for i in range(20)}
    assert M.ndcg_at_k([f"d{i}" for i in range(10)], qrels, 10) == pytest.approx(1.0)
    assert M.ndcg_at_k(["z"] * 10 + ["d0"], qrels, 10) == 0.0


def test_multi_unit_items_credit_each_unit_once():
    # page-level: chunk 1 covers pages 3-4, chunk 2 repeats page 4
    ranking = [{"doc#p3", "doc#p4"}, {"doc#p4"}, {"doc#p9"}]
    qrels = {"doc#p4": 1, "doc#p9": 1}
    assert M.recall_at_k(ranking, qrels, 1) == pytest.approx(0.5)
    assert M.recall_at_k(ranking, qrels, 3) == pytest.approx(1.0)
    dcg = 1 / math.log2(2) + 0 + 1 / math.log2(4)  # repeat of p4 earns nothing
    idcg = 1 + 1 / math.log2(3)
    assert M.ndcg_at_k(ranking, qrels, 10) == pytest.approx(dcg / idcg)
    assert M.precision_at_k(ranking, qrels, 3) == pytest.approx(1.0)


def test_chunks_to_docs_maxp_dedupe():
    assert M.chunks_to_docs(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_chunk_units_and_page_range():
    assert M.chunk_units("f.pdf", {"page_start": 2, "page_end": 4}, "page") == {"f.pdf#p2", "f.pdf#p3", "f.pdf#p4"}
    assert M.chunk_units("f.pdf", {"page": 7}, "page") == {"f.pdf#p7"}
    assert M.chunk_units("f.pdf", {}, "page") == set()
    assert M.chunk_units("f.pdf", {"page": 7}, "doc") == {"f.pdf"}
    assert M.page_range({"page_start": 5, "page_end": 3}) == (3, 5)
    assert M.doc_level_qrels({"a.pdf#p1": 1, "a.pdf#p9": 2, "b.pdf#p2": 1}) == {"a.pdf": 2, "b.pdf": 1}


def test_evaluate_and_mean():
    q = M.evaluate_query(["a", "b"], {"b": 1}, ks=(5, 10))
    assert set(q) >= {"recall@5", "recall@10", "mrr@10", "precision@5", "ndcg@10", "hit@10"}
    avg = M.mean_metrics([q, M.evaluate_query(["b"], {"b": 1})])
    assert avg["mrr@10"] == pytest.approx((0.5 + 1.0) / 2)
    assert M.mean_metrics([]) == {}


def test_percentiles_match_numpy_linear():
    xs = [10, 20, 30, 40, 1000]
    assert M.percentile(xs, 50) == 30
    assert M.percentile(xs, 95) == pytest.approx(40 + 0.8 * 960)
    assert M.percentile([5], 95) == 5
    assert math.isnan(M.percentile([], 50))
    s = M.latency_summary([1.0, 3.0])
    assert s["p50_ms"] == 2.0 and s["mean_ms"] == 2.0
