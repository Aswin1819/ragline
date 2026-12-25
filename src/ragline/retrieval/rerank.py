"""Rerankers rescore a short candidate list with a slower, more accurate model.

Bi-encoders (the dense retriever) embed query and passage separately, so they
can't model word-level interactions; a cross-encoder reads the pair together.
It is ~100x slower per pair, hence "retrieve 50 cheaply, rerank the top 30".
"""

from __future__ import annotations

import re

from ..interfaces import Reranker
from ..registry import register
from ..types import ScoredChunk


def _apply(candidates: list[ScoredChunk], scores: list[float]) -> list[ScoredChunk]:
    for sc, s in zip(candidates, scores):
        sc.scores["rerank"] = float(s)
        sc.score = float(s)
    out = sorted(candidates, key=lambda c: c.score, reverse=True)
    for r, sc in enumerate(out, start=1):
        sc.ranks["rerank"] = r
    return out


@register("reranker", "cross-encoder")
class CrossEncoderReranker(Reranker):
    """Local cross-encoder (default ``ms-marco-MiniLM-L-6-v2``, ~22M params, CPU-friendly).

    Scores are raw logits (higher = more relevant); ``min_score`` abstention
    thresholds in configs are therefore on the logit scale (~0 is a coin flip).
    """

    def __init__(
        self,
        model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str | None = None,
        batch_size: int = 32,
        max_chars: int = 2000,
    ) -> None:
        from ..embedding import load_sentence_transformer

        self.model_name = model
        self._model = load_sentence_transformer(model, device, cross_encoder=True)
        self.batch_size, self.max_chars = batch_size, max_chars

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        if not candidates:
            return []
        pairs = [(query, c.chunk.text[: self.max_chars]) for c in candidates]
        scores = self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return _apply(candidates, [float(s) for s in scores])


_TOK = re.compile(r"[a-z0-9]+")


@register("reranker", "fake")
class OverlapReranker(Reranker):
    """Offline stand-in: fraction of query terms present in the chunk. Deterministic, instant."""

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        q = set(_TOK.findall(query.lower()))
        scores = [len(q & set(_TOK.findall(c.chunk.text.lower()))) / (len(q) or 1) for c in candidates]
        return _apply(candidates, scores)
