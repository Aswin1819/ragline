"""Structure-aware chunking driven by the parser's blocks (headings, tables, ...)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from ..interfaces import Chunker
from ..registry import register
from ..types import Block, Chunk, ParsedDocument
from .base import Piece, build_chunks
from .text import recursive_split

_PATH_SEP = " > "
# A markdown table delimiter row such as "|---|:--:|".
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


@dataclass
class _Section:
    """Blocks under one heading. ``path`` is the heading trail, root first."""

    path: list[str]
    heading: str = ""
    blocks: list[Block] = field(default_factory=list)


@dataclass
class _Part:
    """A rendered chunk candidate, kept split into header + body so small
    neighbours from the same section can be merged without repeating the header."""

    path: tuple[str, ...]
    header: str
    body: str
    pages: set[int]

    @property
    def text(self) -> str:
        return f"{self.header}\n{self.body}" if self.header else self.body


@register("chunker", "structure")
class StructureChunker(Chunker):
    """Chunk along the document's own structure instead of a character count.

    Why it exists: real-world docs (manuals, specs, policies, PDFs) carry
    meaning in their layout. A heading says what the following paragraphs are
    about, and a table only makes sense with its header row. Flat splitters
    throw that away: a chunk containing "Run the installer as admin" loses the
    fact that it is under "Install > Windows", and the middle of a table
    becomes a list of unlabeled numbers. This chunker:

    * starts a new chunk at every heading, so chunks never mix sections;
    * keeps tables whole when they fit, and otherwise splits them by rows,
      repeating the header row in every part so each part is self-describing;
    * packs consecutive blocks of a section up to ``max_chars``, splits
      oversized blocks with the recursive splitter, and merges neighbouring
      parts smaller than ``min_chars`` (when the result still fits) so tiny
      sections do not become low-signal chunks;
    * records ``heading_path`` (e.g. ``"Install > Windows"``) and the page
      range in metadata, for filtering and for citations.

    Design choice - ``include_heading_path=True`` prefixes each chunk's text
    with its heading path line. That text is what gets embedded and
    BM25-indexed, so a query like "windows install" can match a chunk whose
    body never repeats those words. The cost is a few tokens per chunk and a
    slight bias towards matching on headings; set it to ``False`` to embed
    the body only (the section's own heading line is then kept as the first
    line, as it appears in the document).

    ``page_breaks=True`` also starts a new chunk at every page boundary, so
    each chunk cites exactly one page. Use it when answers must point at a
    page (filings, contracts); the price is more, smaller chunks around page
    breaks, and a table split across two pages becomes two chunks.

    ``context="{name}"`` adds a first line naming the document (``{name}`` is
    the file name without extension, ``_``/``-`` turned into spaces; any
    document metadata key such as ``{title}`` works too). Questions over a
    collection of similar documents usually name the one they mean ("What was
    Boeing's FY2022 ..."), while the passage that answers it rarely repeats the
    company name. Like the heading path, the line is embedded and BM25-indexed;
    it is added after packing, so it does not count against ``max_chars``.

    Trade-offs: quality depends entirely on the parser emitting good blocks;
    for plain text with no headings it degrades to "pack paragraphs up to
    ``max_chars``". Chunk sizes are less uniform than with ``fixed`` or
    ``recursive``. No overlap is added: boundaries are semantic, and the
    heading prefix gives each chunk the context overlap would otherwise supply.
    ``char_start``/``char_end`` are not recorded because blocks are not
    guaranteed to map to offsets in ``doc.text``.
    """

    name = "structure"

    def __init__(
        self,
        max_chars: int = 1200,
        min_chars: int = 200,
        include_heading_path: bool = True,
        page_breaks: bool = False,
        context: str | None = None,
    ) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if not 0 <= min_chars <= max_chars:
            raise ValueError("min_chars must be in [0, max_chars]")
        self.max_chars = max_chars
        self.min_chars = min_chars
        self.include_heading_path = include_heading_path
        self.page_breaks = page_breaks
        self.context = context

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        parts: list[_Part] = []
        for section in self._sections(doc.blocks):
            parts.extend(self._section_parts(section))
        prefix = self._context_line(doc)
        pieces = [
            Piece(
                text=f"{prefix}\n{p.text}" if prefix else p.text,
                pages=tuple(p.pages),
                extra={"heading_path": _PATH_SEP.join(p.path)},
            )
            for p in self._merge_small(parts)
        ]
        return build_chunks(doc, self.name, pieces)

    def _context_line(self, doc: ParsedDocument) -> str:
        if not self.context:
            return ""
        stem = PurePosixPath(doc.doc_id.replace("\\", "/").split("?", 1)[0]).stem
        values = {str(k): v for k, v in doc.metadata.items()}
        values["name"] = re.sub(r"[_-]+", " ", stem).strip()
        try:
            line = self.context.format_map(_Missing(values))
        except (ValueError, IndexError) as e:
            raise ValueError(f"structure chunker: bad context template {self.context!r}: {e}") from e
        return " ".join(line.split())

    # --- step 1: group blocks into sections --------------------------------
    @staticmethod
    def _sections(blocks: list[Block]) -> list[_Section]:
        sections = [_Section(path=[])]  # content before the first heading
        trail: list[tuple[int, str]] = []  # (level, heading text) stack
        for block in blocks:
            if block.type != "heading":
                sections[-1].blocks.append(block)
                continue
            title = " ".join(block.text.split())
            level = max(block.level, 1)
            while trail and trail[-1][0] >= level:
                trail.pop()
            trail.append((level, title))
            sections.append(_Section(path=[t for _, t in trail], heading=block.text.strip()))
        return sections

    # --- step 2: pack each section's blocks into parts ---------------------
    def _section_parts(self, section: _Section) -> list[_Part]:
        if self.include_heading_path:
            header = _PATH_SEP.join(section.path)
        else:
            header = section.heading
        # Guarantee the body some room even under a pathologically long heading.
        budget = max(self.max_chars - (len(header) + 1 if header else 0), self.max_chars // 4)
        path = tuple(section.path)

        parts: list[_Part] = []
        buf: list[str] = []
        buf_pages: set[int] = set()

        def flush() -> None:
            if buf:
                parts.append(_Part(path, header, "\n\n".join(buf), set(buf_pages)))
                buf.clear()
                buf_pages.clear()

        def buffered_len() -> int:
            return sum(len(t) for t in buf) + 2 * max(len(buf) - 1, 0)

        for block in section.blocks:
            text = block.text.strip()
            if not text:
                continue
            pages = {block.page} if block.page is not None else set()
            if self.page_breaks and buf_pages and pages and not pages <= buf_pages:
                flush()
            if len(text) > budget:
                flush()
                pieces = (
                    self._split_table(text, budget)
                    if block.type == "table"
                    else [text[s:e] for s, e in recursive_split(text, budget)]
                )
                parts.extend(_Part(path, header, p, set(pages)) for p in pieces)
                continue
            if buf and buffered_len() + 2 + len(text) > budget:
                flush()
            buf.append(text)
            buf_pages |= pages
        flush()
        if not parts and header and not self.include_heading_path:
            # An empty section still contributes its heading line, so a run of
            # headings is not silently lost (it will usually merge forward).
            parts.append(_Part(path, "", header, set()))
        return parts

    @staticmethod
    def _split_table(table: str, budget: int) -> list[str]:
        """Split a table by rows, repeating the header (and a markdown rule row) in every part."""
        lines = [ln for ln in table.splitlines() if ln.strip()]
        n_header = 2 if len(lines) > 1 and _TABLE_RULE.match(lines[1]) else 1
        header = "\n".join(lines[:n_header])
        room = max(budget - len(header) - 1, 1)

        parts: list[str] = []
        rows: list[str] = []
        size = 0
        for row in lines[n_header:]:
            # A single row wider than the budget is cut with the recursive splitter.
            for seg in [row] if len(row) <= room else [row[s:e] for s, e in recursive_split(row, room)]:
                if rows and size + 1 + len(seg) > room:
                    parts.append("\n".join([header, *rows]))
                    rows, size = [], 0
                size += len(seg) + (1 if rows else 0)
                rows.append(seg)
        if rows or not parts:
            parts.append("\n".join([header, *rows]))
        return parts

    # --- step 3: merge undersized neighbours -------------------------------
    def _merge_small(self, parts: list[_Part]) -> list[_Part]:
        """Merge a part below ``min_chars`` into the following one when the result fits.

        Within one section only the bodies are joined. Across sections each
        part keeps its own header line, so no heading context is lost; the
        merged chunk's ``heading_path`` is that of its first section (where it
        starts), mirroring how ``page_start`` is defined.
        """
        merged: list[_Part] = []
        for part in parts:
            prev = merged[-1] if merged else None
            crosses_page = self.page_breaks and bool(prev and prev.pages and part.pages and prev.pages != part.pages)
            if prev is not None and len(prev.text) < self.min_chars and not crosses_page:
                same = prev.path == part.path and prev.header == part.header
                body = f"{prev.body}\n\n{part.body}" if same else f"{prev.body}\n\n{part.text}"
                candidate = _Part(prev.path, prev.header, body, prev.pages | part.pages)
                if len(candidate.text) <= self.max_chars:
                    merged[-1] = candidate
                    continue
            merged.append(part)
        return merged


class _Missing(dict[str, object]):
    """``format_map`` mapping that renders unknown keys as empty strings."""

    def __missing__(self, key: str) -> str:
        return ""
