"""Helpers shared by the parsers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..types import Block, ParsedDocument, RawDocument


class ParseError(ValueError):
    """Raised when a document cannot be parsed; the runtime records it per document."""


def _cell(value: Any) -> str:
    text = "" if value is None else " ".join(str(value).split())
    return text.replace("|", "\\|")


def rows_to_markdown(rows: Sequence[Sequence[Any]]) -> str:
    """Render a table as a GitHub-flavoured markdown table.

    Tables become markdown rather than flattened text because markdown keeps
    the row/column structure visible to both embedders and LLMs ("| Q3 | 4.2M |"
    stays attached to its header), and it survives chunking as plain text.
    The first row is treated as the header; ragged rows are padded.
    """
    rows = [[_cell(c) for c in row] for row in rows if row and any(_cell(c) for c in row)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def make_document(raw: RawDocument, blocks: list[Block], **extra_meta: Any) -> ParsedDocument:
    """Assemble a :class:`ParsedDocument`, carrying over the connector's metadata."""
    blocks = [b for b in blocks if b.text.strip()]
    metadata = {**raw.metadata, **extra_meta}
    return ParsedDocument(
        doc_id=raw.doc_id, uri=raw.uri, text="\n\n".join(b.text for b in blocks), blocks=blocks, metadata=metadata
    )
