"""Fixed-size sliding-window chunking."""

from __future__ import annotations

import re
from typing import Literal

from ..interfaces import Chunker
from ..registry import register
from ..types import Chunk, ParsedDocument
from .base import build_chunks, span_pieces
from .text import Span, sliding_windows, trim_span

_TOKEN = re.compile(r"\S+")


@register("chunker", "fixed")
class FixedChunker(Chunker):
    """Cut the text into windows of ``chunk_size`` with ``chunk_overlap`` shared between neighbours.

    Why it exists: it is the baseline every other strategy should be measured
    against. It is fast, trivially predictable (chunk count ~ len / step) and
    has no failure modes on weird input such as minified code, logs or text
    with no punctuation.

    Trade-off: it is blind to meaning. In ``"chars"`` mode a window can end in
    the middle of a word or a table row, and a fact that straddles a boundary
    is only retrievable thanks to the overlap - which in turn costs index size
    (``chunk_size / (chunk_size - chunk_overlap)`` times the text is stored).

    ``unit="tokens"`` counts whitespace-separated tokens instead of
    characters, which never cuts inside a word and approximates model token
    budgets (roughly 0.75 words per BPE token for English). It deliberately
    does not use a model tokenizer such as tiktoken: chunking must give the
    same output on every machine, and an optional dependency that silently
    changes boundaries when installed would break incremental indexing.
    """

    name = "fixed"

    def __init__(
        self, chunk_size: int = 800, chunk_overlap: int = 100, unit: Literal["chars", "tokens"] = "chars"
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must be in [0, chunk_size)")
        if unit not in ("chars", "tokens"):
            raise ValueError(f"unit must be 'chars' or 'tokens', got {unit!r}")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.unit = unit

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        spans = self._token_spans(doc.text) if self.unit == "tokens" else self._char_spans(doc.text)
        return build_chunks(doc, self.name, span_pieces(doc, spans))

    def _char_spans(self, text: str) -> list[Span]:
        spans = (trim_span(text, s, e) for s, e in sliding_windows(0, len(text), self.chunk_size, self.chunk_overlap))
        return [(s, e) for s, e in spans if e > s]

    def _token_spans(self, text: str) -> list[Span]:
        tokens = [m.span() for m in _TOKEN.finditer(text)]
        # Window over token *indices*, then map back to character offsets so
        # the chunk keeps the document's original spacing and newlines.
        return [
            (tokens[i][0], tokens[j - 1][1])
            for i, j in sliding_windows(0, len(tokens), self.chunk_size, self.chunk_overlap)
        ]
