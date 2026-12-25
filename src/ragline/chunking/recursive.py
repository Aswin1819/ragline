"""Recursive separator-based chunking (the LangChain ``RecursiveCharacterTextSplitter`` idea)."""

from __future__ import annotations

from collections.abc import Sequence

from ..interfaces import Chunker
from ..registry import register
from ..types import Chunk, ParsedDocument
from .base import build_chunks, span_pieces
from .text import DEFAULT_SEPARATORS, recursive_split


@register("chunker", "recursive")
class RecursiveChunker(Chunker):
    """Split on the coarsest natural boundary that yields pieces under ``chunk_size``.

    Why it exists: it is the pragmatic default. Paragraphs are tried first,
    then lines, sentences, words, and only as a last resort arbitrary
    characters, so chunks almost always end on a boundary a human would pick.
    Small pieces are merged back up to ``chunk_size`` so chunks are not
    fragmentary, with up to ``chunk_overlap`` characters repeated between
    neighbours to keep facts that straddle a cut retrievable.

    Trade-offs: it only sees the flat text. It does not know that a line is a
    heading or that a block is a table, so a chunk can start under one section
    and end in the next, and a large table is cut by lines with its header
    row left behind in the first piece. Use ``structure`` for documents where
    that matters. Overlap is measured in whole pieces, so the actual overlap
    can be smaller than ``chunk_overlap`` (never larger).
    """

    name = "recursive"

    def __init__(
        self, chunk_size: int = 800, chunk_overlap: int = 100, separators: Sequence[str] | None = None
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must be in [0, chunk_size)")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = list(DEFAULT_SEPARATORS if separators is None else separators)

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        spans = recursive_split(doc.text, self.chunk_size, self.chunk_overlap, self.separators)
        return build_chunks(doc, self.name, span_pieces(doc, spans))
