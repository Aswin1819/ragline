"""Retrieval metrics and latency statistics (pure functions, no dependencies).

Terminology
-----------
*qrels* map a query to its relevant **units** with an integer grade
(``{unit_id: grade}``, grade > 0 = relevant). A unit is whatever the dataset
judges: a document id for BEIR, a ``"<doc>#p<page>"`` page for FinanceBench.

A **ranking** is a list of *items*, best first. Each item covers a set of
units: for document-level evaluation an item is one document (one unit); for
page-level evaluation an item is one retrieved chunk, which covers every page
it spans. Formulas below reduce to the textbook ones when every item covers
exactly one distinct unit.

Definitions (``k`` = cutoff, ``R`` = set of relevant units, ``rel(u)`` = grade):

* **recall@k** = |relevant units covered by the top-k items| / |R|.
  Same as BEIR/pytrec_eval ``recall_k``.
* **precision@k** = |top-k items that cover >= 1 relevant unit| / k.
* **MRR@k** = 1 / rank of the first item covering a relevant unit (0 if none
  in the top k).
* **nDCG@k** = DCG@k / IDCG@k with *linear* gains and ``log2(rank + 1)``
  discount - the formula pytrec_eval (and therefore BEIR) uses::

      DCG@k  = sum_{i=1..k} gain_i / log2(i + 1)
      IDCG@k = DCG of the ideal ranking: R sorted by grade, one unit per item

  ``gain_i`` is the highest grade among the units item *i* covers **that no
  earlier item already covered** - each relevant unit is credited once, so
  retrieving the same evidence page in five chunks does not inflate the score.

Chunk -> document aggregation
-----------------------------
Retrievers return *chunks*, while BEIR judges *documents*. :func:`chunks_to_docs`
ranks documents by their best-ranked chunk and drops later duplicates (MaxP
aggregation, standard for passage-level retrieval over document qrels). This
is why the runner retrieves more chunks than the metric cutoff: after
deduplication we still want >= k distinct documents.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

Ranking = Sequence[Iterable[str]]  # each item: the units it covers


def _as_sets(ranking: Ranking | Sequence[str]) -> list[set[str]]:
    out: list[set[str]] = []
    for item in ranking:
        out.append({item} if isinstance(item, str) else set(item))
    return out


def _relevant(qrels: Mapping[str, int]) -> dict[str, int]:
    return {u: int(g) for u, g in qrels.items() if g > 0}


def recall_at_k(ranking: Ranking | Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    """Fraction of relevant units covered by the top-``k`` items (0 if no relevant units)."""
    rel = _relevant(qrels)
    if not rel:
        return 0.0
    covered: set[str] = set()
    for item in _as_sets(ranking)[:k]:
        covered |= item & rel.keys()
    return len(covered) / len(rel)


def precision_at_k(ranking: Ranking | Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    """Fraction of the top-``k`` slots holding a relevant item (divides by ``k``, as trec_eval)."""
    if k <= 0:
        return 0.0
    rel = _relevant(qrels)
    hits = sum(1 for item in _as_sets(ranking)[:k] if item & rel.keys())
    return hits / k


def mrr_at_k(ranking: Ranking | Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    """Reciprocal rank of the first relevant item within the top ``k`` (0 if none)."""
    rel = _relevant(qrels)
    for i, item in enumerate(_as_sets(ranking)[:k], start=1):
        if item & rel.keys():
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranking: Ranking | Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    """Graded nDCG@k with linear gains (pytrec_eval/BEIR convention), crediting each unit once."""
    rel = _relevant(qrels)
    if not rel:
        return 0.0
    dcg = 0.0
    seen: set[str] = set()
    for i, item in enumerate(_as_sets(ranking)[:k], start=1):
        new = (item & rel.keys()) - seen
        if new:
            dcg += max(rel[u] for u in new) / math.log2(i + 1)
            seen |= new
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def hit_at_k(ranking: Ranking | Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    """1.0 if any of the top-``k`` items is relevant, else 0.0 (a.k.a. success@k)."""
    return 1.0 if mrr_at_k(ranking, qrels, k) > 0 else 0.0


def evaluate_query(
    ranking: Ranking | Sequence[str], qrels: Mapping[str, int], ks: Sequence[int] = (5, 10)
) -> dict[str, float]:
    """All metrics for one query: ``recall@k``, ``precision@k``, ``mrr@k``, ``hit@k``
    for each k in ``ks`` plus ``ndcg@10``."""
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(ranking, qrels, k)
        out[f"precision@{k}"] = precision_at_k(ranking, qrels, k)
        out[f"mrr@{k}"] = mrr_at_k(ranking, qrels, k)
        out[f"hit@{k}"] = hit_at_k(ranking, qrels, k)
    out["ndcg@10"] = ndcg_at_k(ranking, qrels, 10)
    return out


def mean_metrics(per_query: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Macro-average (every query weighs the same, as in BEIR)."""
    if not per_query:
        return {}
    keys = per_query[0].keys()
    return {k: sum(q[k] for q in per_query) / len(per_query) for k in keys}


# ------------------------------------------------------- aggregation --------


def chunks_to_docs(doc_ids: Sequence[str]) -> list[str]:
    """Rank documents by their best chunk (input = doc id of each chunk, best first), deduped."""
    seen: set[str] = set()
    out: list[str] = []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def page_range(metadata: Mapping[str, Any]) -> tuple[int, int] | None:
    """``(first, last)`` 1-based page of a chunk from ``page_start/page_end`` or ``page``."""
    start = metadata.get("page_start", metadata.get("page"))
    end = metadata.get("page_end", start)
    if start is None:
        return None
    try:
        s, e = int(start), int(end if end is not None else start)
    except (TypeError, ValueError):
        return None
    return (s, e) if s <= e else (e, s)


def chunk_units(doc_id: str, metadata: Mapping[str, Any], level: str) -> set[str]:
    """Units a chunk covers: ``{doc_id}`` (``level="doc"``) or ``{"doc#p<n>", ...}`` (``"page"``).

    Page level falls back to an empty set when the chunk carries no page info
    (the runner then reports that the dataset was scored at doc level instead).
    """
    if level == "doc":
        return {doc_id}
    pr = page_range(metadata)
    if pr is None:
        return set()
    return {f"{doc_id}#p{p}" for p in range(pr[0], pr[1] + 1)}


def doc_level_qrels(qrels: Mapping[str, int]) -> dict[str, int]:
    """Collapse page-level qrels (``doc#pN``) to document-level ones (max grade per doc)."""
    out: dict[str, int] = {}
    for u, g in qrels.items():
        d = u.split("#p", 1)[0]
        out[d] = max(out.get(d, 0), int(g))
    return out


# ----------------------------------------------------------- latency --------


def percentile(values: Sequence[float], p: float) -> float:
    """Percentile with linear interpolation between closest ranks (numpy's default).

    ``p`` in [0, 100]. Returns ``nan`` for an empty input.
    """
    if not values:
        return float("nan")
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * p / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def latency_summary(ms: Sequence[float]) -> dict[str, float]:
    """``{"p50_ms", "p95_ms", "mean_ms"}`` of per-query latencies in milliseconds."""
    if not ms:
        return {"p50_ms": float("nan"), "p95_ms": float("nan"), "mean_ms": float("nan")}
    return {"p50_ms": percentile(ms, 50), "p95_ms": percentile(ms, 95), "mean_ms": sum(ms) / len(ms)}
