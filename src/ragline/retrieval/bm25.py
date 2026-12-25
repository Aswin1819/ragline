"""Okapi BM25 over the chunks of one index version.

Implemented here (rather than via ``rank_bm25``) because we need an inverted
index: ``rank_bm25`` scores *every* document for every query, which is
O(corpus) per query and too slow for a 100k-chunk benchmark grid. Scoring
only the postings of the query terms is O(sum of posting lengths).

The index is built lazily from the store and cached per version, so it is
always consistent with the dense index it is fused with.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from ..interfaces import match_filters
from ..types import Chunk, ScoredChunk

_TOKEN = re.compile(r"[a-z0-9]+")
# A small English stopword list; enough to keep postings for "the" out of every query.
STOPWORDS = frozenset(
    """a an and are as at be but by for from has have if in into is it its of on or such that the
their then there these they this to was were will with what which who whom how why when where do does did not no
can could should would i you he she we our your""".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.75) -> None:
        self.chunks, self.k1, self.b = chunks, k1, b
        self.doc_len = np.zeros(len(chunks), dtype=np.float32)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, c in enumerate(chunks):
            # chunkers prefix c.text with the title / heading path, so titles are searchable
            # (as in BEIR's BM25 baseline) without a separate field
            toks = tokenize(c.text)
            self.doc_len[i] = len(toks)
            for term, tf in Counter(toks).items():
                postings[term].append((i, tf))
        self.avgdl = float(self.doc_len.mean()) if len(chunks) else 0.0
        n = len(chunks)
        self.postings = {
            t: (np.array([p[0] for p in ps], dtype=np.int64), np.array([p[1] for p in ps], dtype=np.float32))
            for t, ps in postings.items()
        }
        self.idf = {t: math.log(1 + (n - len(ps[0]) + 0.5) / (len(ps[0]) + 0.5)) for t, ps in self.postings.items()}

    def search(self, query: str, k: int, filters: dict[str, Any] | None = None) -> list[ScoredChunk]:
        if not self.chunks:
            return []
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / (self.avgdl or 1.0))
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            ids, tf = self.postings[term]
            scores[ids] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[ids])
        cand = np.nonzero(scores)[0]
        if filters:
            cand = np.array([i for i in cand if match_filters(self.chunks[i].metadata, filters)], dtype=np.int64)
        if len(cand) == 0:
            return []
        k = min(k, len(cand))
        top = cand[np.argpartition(-scores[cand], k - 1)[:k]]
        top = top[np.argsort(-scores[top])]
        return [
            ScoredChunk(
                chunk=self.chunks[i], score=float(scores[i]), scores={"bm25": float(scores[i])}, ranks={"bm25": r + 1}
            )
            for r, i in enumerate(top)
        ]
