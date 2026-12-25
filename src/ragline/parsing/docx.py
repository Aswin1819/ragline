"""Word (.docx) parser built on python-docx."""

from __future__ import annotations

import io
import re
from typing import TYPE_CHECKING

from ..interfaces import Parser
from ..registry import register
from ..types import Block, ParsedDocument, RawDocument
from .base import ParseError, make_document, rows_to_markdown

if TYPE_CHECKING:
    from docx.text.paragraph import Paragraph

_HEADING_STYLE = re.compile(r"^heading\s*(\d)$", re.IGNORECASE)
_LIST_STYLE = re.compile(r"list", re.IGNORECASE)


@register("parser", "docx")
class DocxParser(Parser):
    """Paragraphs and tables in document order.

    python-docx exposes ``doc.paragraphs`` and ``doc.tables`` as separate
    lists, which loses where each table sat in the text. We walk the body XML
    children instead so a table stays next to the paragraph that introduces it.
    """

    def parse(self, raw: RawDocument) -> ParsedDocument:
        try:
            import docx
            from docx.table import Table
            from docx.text.paragraph import Paragraph
        except ImportError as e:  # pragma: no cover - core dependency
            raise ImportError("The docx parser needs python-docx") from e
        try:
            document = docx.Document(io.BytesIO(raw.data))
        except Exception as e:  # python-docx raises several unrelated types on bad zips
            raise ParseError(f"{raw.doc_id}: not a readable .docx file ({e})") from e

        blocks: list[Block] = []
        body = document.element.body
        for child in body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                par = Paragraph(child, document)
                if not par.text.strip():
                    continue
                block = self._paragraph(par)
                if block.type == "list" and blocks and blocks[-1].type == "list":
                    blocks[-1].text += "\n" + block.text  # keep one block per list
                else:
                    blocks.append(block)
            elif tag == "tbl":
                table = Table(child, document)
                rows = [[cell.text for cell in row.cells] for row in table.rows]
                blocks.append(Block(type="table", text=rows_to_markdown(rows)))

        props = document.core_properties
        extra = {"title": props.title} if props.title else {}
        return make_document(raw, blocks, **extra)

    @staticmethod
    def _paragraph(par: Paragraph) -> Block:
        text = par.text.strip()
        style = (par.style.name if par.style is not None else "") or ""
        m = _HEADING_STYLE.match(style)
        if m:
            return Block(type="heading", text=text, level=int(m.group(1)))
        if style.lower() == "title":
            return Block(type="heading", text=text, level=1)
        if _LIST_STYLE.search(style):
            return Block(type="list", text=f"- {text}")
        return Block(type="paragraph", text=text)
