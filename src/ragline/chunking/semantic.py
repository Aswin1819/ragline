"""Embedding-driven ("semantic") chunking, after Greg Kamradt's 5 levels of text splitting."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..interfaces import Chunker, Embedder
from ..registry import register
from ..types import Chunk, ParsedDocument
from .base import build_chunks, span_pieces
from .text import Span, recursive_split, split_sentences


@register("chunker", "semantic")
class SemanticChunker(Chunker):
    """Cut where the topic shifts, as measured by sentence embeddings.

    Algorithm:

    1. Split the text into sentences.
    2. Embed a small window around each sentence (the sentence plus
       ``buffer_size`` neighbours on each side) - single sentences are too
       short to embed reliably, windows smooth out the noise.
    3. Compute the cosine distance between each pair of adjacent windows and
       cut wherever it exceeds the ``threshold_percentile``-th percentile of
       all distances in the document. The threshold is relative, so it adapts
       to how varied the document is instead of needing a tuned constant.
    4. Enforce ``max_chars`` by re-cutting an oversized group at its largest
       internal distance (recursively), and ``min_chars`` by merging groups
       that are too small into their neighbour.

    Why it exists: on prose without useful structure (transcripts, essays,
    long emails) it produces chunks that each cover one idea, which improves
    precision - a retrieved chunk is less likely to be half off-topic.

    Trade-offs: it is by far the most expensive chunker. It embeds every
    sentence window at *index* time (a 10k-sentence corpus means 10k extra
    embedding calls on top of the chunk embeddings themselves), and its output
    depends on the embedding model, so changing the embedder changes chunk
    boundaries and forces a full re-index. Gains over ``recursive`` are often
    small on well-structured docs - benchmark before adopting it.

    The embedder is injected by the runtime (``chunker.embedder = ...``)
    because chunkers are built from config before models are loaded;
    ``embedder_config`` lets the config name a different (e.g. cheaper) model
    for chunking than for indexing, and is only read by the runtime.
    """

    name = "semantic"

    def __init__(
        self,
        embedder: Embedder | None = None,
        threshold_percentile: float = 90,
        max_chars: int = 1500,
        min_chars: int = 200,
        embedder_config: dict[str, Any] | None = None,
        buffer_size: int = 1,
    ) -> None:
        if not 0 <= threshold_percentile <= 100:
            raise ValueError("threshold_percentile must be in [0, 100]")
        if max_chars <= 0 or not 0 <= min_chars <= max_chars:
            raise ValueError("need max_chars > 0 and 0 <= min_chars <= max_chars")
        if buffer_size < 0:
            raise ValueError("buffer_size must be >= 0")
        self.embedder = embedder
        self.threshold_percentile = threshold_percentile
        self.max_chars = max_chars
        self.min_chars = min_chars
        self.embedder_config = embedder_config
        self.buffer_size = buffer_size

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        if self.embedder is None:
            raise RuntimeError(
                "SemanticChunker needs an embedder: the runtime sets `chunker.embedder` "
                "before chunking; when using it directly pass SemanticChunker(embedder=...)."
            )
        text = doc.text
        sentences = split_sentences(text)
        if not sentences:
            return []
        distances = self._distances(self.embedder, text, sentences)
        groups = self._group(sentences, distances)
        spans: list[Span] = []
        for first, last in groups:
            start, end = sentences[first][0], sentences[last][1]
            if end - start <= self.max_chars:
                spans.append((start, end))
            else:  # a single sentence longer than max_chars
                spans.extend((start + s, start + e) for s, e in recursive_split(text[start:end], self.max_chars))
        return build_chunks(doc, self.name, span_pieces(doc, spans))

    def _distances(self, embedder: Embedder, text: str, sentences: list[Span]) -> np.ndarray:
        """Cosine distance between the windows around sentence i and i+1 (length n-1)."""
        n = len(sentences)
        if n < 2:
            return np.zeros(0, dtype=np.float32)
        b = self.buffer_size
        windows = [text[sentences[max(0, i - b)][0] : sentences[min(n - 1, i + b)][1]] for i in range(n)]
        vecs = np.asarray(embedder.embed_documents(windows), dtype=np.float32)
        # Embedders return L2-normalised rows, so the dot product is the cosine.
        sims = np.einsum("ij,ij->i", vecs[:-1], vecs[1:])
        return 1.0 - sims

    def _group(self, sentences: list[Span], distances: np.ndarray) -> list[tuple[int, int]]:
        """Return inclusive (first, last) sentence index ranges."""
        n = len(sentences)
        if n == 1:
            return [(0, 0)]
        threshold = float(np.percentile(distances, self.threshold_percentile))
        cuts = [i for i, d in enumerate(distances) if d > threshold]  # cut after sentence i
        groups: list[tuple[int, int]] = []
        start = 0
        for c in [*cuts, n - 1]:
            groups.extend(self._fit(start, c, sentences, distances))
            start = c + 1
        return self._merge_small(groups, sentences)

    def _length(self, first: int, last: int, sentences: list[Span]) -> int:
        return sentences[last][1] - sentences[first][0]

    def _fit(self, first: int, last: int, sentences: list[Span], distances: np.ndarray) -> list[tuple[int, int]]:
        """Recursively cut [first, last] at its largest internal distance until each part fits."""
        if first == last or self._length(first, last, sentences) <= self.max_chars:
            return [(first, last)]
        # distances[i] sits between sentence i and i+1; argmax picks the earliest on ties,
        # keeping the result deterministic.
        cut = first + int(np.argmax(distances[first:last]))
        return self._fit(first, cut, sentences, distances) + self._fit(cut + 1, last, sentences, distances)

    def _merge_small(self, groups: list[tuple[int, int]], sentences: list[Span]) -> list[tuple[int, int]]:
        """Merge groups under ``min_chars`` forward (the last one backward) while within ``max_chars``."""
        merged: list[tuple[int, int]] = []
        for first, last in groups:
            if merged:
                pf, _ = merged[-1]
                if (
                    self._length(*merged[-1], sentences) < self.min_chars
                    and self._length(pf, last, sentences) <= self.max_chars
                ):
                    merged[-1] = (pf, last)
                    continue
            merged.append((first, last))
        if len(merged) > 1 and self._length(*merged[-1], sentences) < self.min_chars:
            pf = merged[-2][0]
            if self._length(pf, merged[-1][1], sentences) <= self.max_chars:
                merged[-2:] = [(pf, merged[-1][1])]
        return merged
