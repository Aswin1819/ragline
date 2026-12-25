"""Retriever: dense, BM25, or hybrid with Reciprocal Rank Fusion, then optional rerank.

Why RRF for hybrid: dense cosine scores (~0.2-0.8) and BM25 scores (0-40+)
live on unrelated scales, so a weighted *score* sum needs per-corpus tuning.
RRF only uses ranks: ``score(d) = sum_r 1 / (rrf_k + rank_r(d))``. It is
parameter-light (``rrf_k=60`` from Cormack et al. 2009 works almost
everywhere) and robust when one retriever is much better than the other.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from ..interfaces import Embedder, Reranker, VectorStore
from ..types import ScoredChunk
from .bm25 import BM25Index


def rrf_fuse(result_lists: dict[str, list[ScoredChunk]], rrf_k: int = 60) -> list[ScoredChunk]:
    fused: dict[str, ScoredChunk] = {}
    for name, results in result_lists.items():
        for rank, sc in enumerate(results, start=1):
            cid = sc.chunk.chunk_id
            if cid not in fused:
                fused[cid] = ScoredChunk(chunk=sc.chunk, score=0.0)
            f = fused[cid]
            f.score += 1.0 / (rrf_k + rank)
            f.scores[name] = sc.scores.get(name, sc.score)
            f.ranks[name] = rank
    out = sorted(fused.values(), key=lambda s: s.score, reverse=True)
    for r, sc in enumerate(out, start=1):
        sc.scores["rrf"] = sc.score
        sc.ranks["rrf"] = r
    return out


@dataclass
class RetrievalResult:
    results: list[ScoredChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, reranker: Reranker | None = None) -> None:
        self.store, self.embedder, self.reranker = store, embedder, reranker
        self._bm25: tuple[str, BM25Index] | None = None
        self._bm25_lock = threading.Lock()

    def bm25(self) -> BM25Index:
        """BM25 index for the *active* version; rebuilt automatically after a swap."""
        version = self.store.active_version() or ""
        with self._bm25_lock:
            if self._bm25 is None or self._bm25[0] != version:
                self._bm25 = (version, BM25Index(self.store.chunks(version) if version else []))
            return self._bm25[1]

    def retrieve(
        self,
        query: str,
        *,
        k: int = 10,
        mode: str = "hybrid",
        candidates: int = 50,
        rrf_k: int = 60,
        filters: dict[str, Any] | None = None,
        rerank: bool = False,
        rerank_top_n: int = 30,
    ) -> RetrievalResult:
        t: dict[str, float] = {}
        start = time.perf_counter()
        lists: dict[str, list[ScoredChunk]] = {}
        if mode in ("dense", "hybrid"):
            t0 = time.perf_counter()
            qv = self.embedder.embed_query(query)
            t["embed"] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            lists["dense"] = self.store.search(qv, candidates, filters)
            t["dense"] = (time.perf_counter() - t0) * 1000
        if mode in ("bm25", "hybrid"):
            t0 = time.perf_counter()
            lists["bm25"] = self.bm25().search(query, candidates, filters)
            t["bm25"] = (time.perf_counter() - t0) * 1000
        if mode not in ("dense", "bm25", "hybrid"):
            raise ValueError(f"unknown retrieval mode {mode!r}")

        if mode == "hybrid":
            t0 = time.perf_counter()
            results = rrf_fuse(lists, rrf_k)
            t["fuse"] = (time.perf_counter() - t0) * 1000
        else:
            results = lists[mode]

        if rerank:
            if self.reranker is None:
                raise ValueError("rerank requested but no reranker is configured")
            t0 = time.perf_counter()
            # Rerank at least everything we return, so no result keeps a score on a
            # different scale (RRF or cosine) next to cross-encoder logits.
            depth = max(rerank_top_n, k)
            head = self.reranker.rerank(query, results[:depth])
            results = head + results[depth:]
            t["rerank"] = (time.perf_counter() - t0) * 1000
        t["total"] = (time.perf_counter() - start) * 1000
        return RetrievalResult(results=results[:k], timings_ms=t)
