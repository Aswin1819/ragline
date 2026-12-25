"""Plumbing shared by all chunkers: turning pieces into ``Chunk`` objects.

Chunkers decide *where* to cut; this module makes every chunker produce the
same metadata contract and the same id scheme, which incremental indexing
depends on (same input -> same chunk ids, texts and metadata).
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from ..types import Chunk, ParsedDocument


@dataclass
class Piece:
    """A chunk-to-be: its text plus whatever provenance the chunker knows."""

    text: str
    char_start: int | None = None
    char_end: int | None = None
    pages: tuple[int, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


def build_chunks(doc: ParsedDocument, chunker: str, pieces: Iterable[Piece]) -> list[Chunk]:
    """Number non-blank pieces 0..n-1 and attach the standard metadata.

    Blank pieces are dropped *before* numbering so indexes stay contiguous.
    """
    chunks: list[Chunk] = []
    for piece in pieces:
        if not piece.text.strip():
            continue
        i = len(chunks)
        meta: dict[str, Any] = dict(doc.metadata)
        meta["chunker"] = chunker
        if piece.char_start is not None and piece.char_end is not None:
            meta["char_start"] = piece.char_start
            meta["char_end"] = piece.char_end
        if piece.pages:
            meta["page_start"] = min(piece.pages)
            meta["page_end"] = max(piece.pages)
        meta.update(piece.extra)
        chunks.append(
            Chunk(chunk_id=Chunk.make_id(doc.doc_id, i), doc_id=doc.doc_id, text=piece.text, index=i, metadata=meta)
        )
    return chunks


class PageMap:
    """Maps character offsets in ``doc.text`` back to page numbers.

    Offset-based chunkers (fixed, recursive, semantic) cut ``doc.text`` and
    never look at blocks, but blocks are where parsers record pages. We locate
    each paged block's text in ``doc.text`` (searching forward, so repeated
    boilerplate resolves to the right occurrence) and remember its span. A
    block that cannot be found - e.g. a cleaner rewrote the text - is simply
    skipped: page info is best-effort, never a reason to fail chunking.
    """

    def __init__(self, doc: ParsedDocument) -> None:
        self._starts: list[int] = []
        self._ends: list[int] = []
        self._pages: list[int] = []
        cursor = 0
        for block in doc.blocks:
            if block.page is None or not block.text:
                continue
            hit = doc.text.find(block.text, cursor)
            if hit == -1:
                continue
            self._starts.append(hit)
            self._ends.append(hit + len(block.text))
            self._pages.append(block.page)
            cursor = hit + len(block.text)

    def __bool__(self) -> bool:
        return bool(self._pages)

    def pages(self, start: int, end: int) -> tuple[int, ...]:
        """Pages of all located blocks overlapping ``[start, end)``."""
        # Blocks are located in order, so starts are sorted: only blocks that
        # start before ``end`` can overlap.
        hi = bisect.bisect_left(self._starts, end)
        return tuple(sorted({self._pages[i] for i in range(hi) if self._ends[i] > start}))


def span_pieces(doc: ParsedDocument, spans: Iterable[tuple[int, int]]) -> list[Piece]:
    """Pieces for chunkers that cut ``doc.text`` into spans."""
    page_map = PageMap(doc)
    return [
        Piece(text=doc.text[s:e], char_start=s, char_end=e, pages=page_map.pages(s, e) if page_map else ())
        for s, e in spans
    ]
