"""PDF parser: pdfplumber for layout-aware text and tables, pypdf as fallback, optional OCR."""

from __future__ import annotations

import functools
import io
import logging
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ..interfaces import Parser
from ..registry import register
from ..types import Block, ParsedDocument, RawDocument
from .base import ParseError, make_document, rows_to_markdown

log = logging.getLogger(__name__)

# A page with fewer extractable characters than this is assumed to be scanned.
MIN_PAGE_CHARS = 20


@dataclass
class _Line:
    text: str
    top: float
    bottom: float
    size: float  # median font size of the line's characters


class _OcrUnavailable(RuntimeError):
    pass


@register("parser", "pdf")
class PdfParser(Parser):
    """Extract paragraphs, headings and tables from a PDF, page by page.

    * **Tables** are found with pdfplumber's ruling-line detector, emitted as
      markdown table blocks, and their regions are removed from the page
      text so cell contents are not indexed twice as word soup.
    * **Paragraphs** are rebuilt from text lines: a vertical gap noticeably
      larger than the line height starts a new paragraph.
    * **Headings** are short lines set in a font clearly larger than the
      document's body text. Font size is a cheap, robust signal; we do not
      attempt full layout analysis.
    * **Scanned pages** (almost no text layer) are OCR'd with pytesseract +
      pdf2image when ``ocr=True`` and both are installed. Otherwise the page
      numbers are recorded in ``metadata["ocr_needed_pages"]`` so the gap is
      visible instead of silently producing an empty document.

    If pdfplumber cannot open the file, pypdf is tried before giving up with a
    :class:`ParseError`.
    """

    def __init__(self, ocr: bool = True, tables: bool = True) -> None:
        self.ocr = ocr
        self.tables = tables
        self._ocr_warned = False

    def parse(self, raw: RawDocument) -> ParsedDocument:
        try:
            blocks, meta = self._parse_pdfplumber(raw.data)
        except Exception as plumber_err:  # noqa: BLE001 - any failure triggers the fallback
            log.warning("%s: pdfplumber failed (%s); falling back to pypdf", raw.doc_id, plumber_err)
            try:
                blocks, meta = self._parse_pypdf(raw.data)
            except Exception as e:
                raise ParseError(f"{raw.doc_id}: unreadable PDF ({e})") from e
        return make_document(raw, blocks, **meta)

    # --- pdfplumber path ------------------------------------------------------------
    def _parse_pdfplumber(self, data: bytes) -> tuple[list[Block], dict[str, Any]]:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages: list[tuple[list[_Line], list[tuple[float, str]]]] = []
            for page in pdf.pages:
                tables: list[tuple[float, str]] = []
                text_page = page
                if self.tables:
                    found = page.find_tables()
                    for t in found:
                        md = rows_to_markdown(t.extract())
                        if md:
                            tables.append((t.bbox[1], md))
                    if found:
                        bboxes = [t.bbox for t in found]
                        text_page = page.filter(functools.partial(_outside_all, boxes=bboxes))
                pages.append((_lines(text_page), tables))
                page.close()  # release pdfplumber's per-page object cache on long documents
            title = (pdf.metadata or {}).get("Title")
            n_pages = len(pdf.pages)

        # Body font size = the size most characters are set in (mode, weighted by length).
        weights: Counter[float] = Counter()
        for lines, _ in pages:
            for ln in lines:
                weights[round(ln.size, 1)] += len(ln.text)
        body_size = weights.most_common(1)[0][0] if weights else 0.0

        blocks: list[Block] = []
        empty_pages: list[int] = []
        for page_no, (lines, tables) in enumerate(pages, start=1):
            if sum(len(ln.text) for ln in lines) < MIN_PAGE_CHARS and not tables:
                empty_pages.append(page_no)
                continue
            items = _line_blocks(lines, body_size, page_no)
            items += [(top, Block(type="table", text=md, page=page_no)) for top, md in tables]
            items.sort(key=lambda it: it[0])
            blocks.extend(b for _, b in items)

        meta: dict[str, Any] = {"pages": n_pages}
        if isinstance(title, str) and title.strip():
            meta["title"] = title.strip()
        blocks = self._handle_empty_pages(data, blocks, empty_pages, meta)
        return blocks, meta

    # --- pypdf fallback ---------------------------------------------------------------
    def _parse_pypdf(self, data: bytes) -> tuple[list[Block], dict[str, Any]]:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        blocks: list[Block] = []
        empty_pages: list[int] = []
        for page_no, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if len(text.strip()) < MIN_PAGE_CHARS:
                empty_pages.append(page_no)
                continue
            for para in _split_paragraphs(text):
                blocks.append(Block(type="paragraph", text=para, page=page_no))
        meta: dict[str, Any] = {"pages": len(reader.pages), "parser_fallback": "pypdf"}
        title = reader.metadata.title if reader.metadata else None
        if title:
            meta["title"] = str(title)
        blocks = self._handle_empty_pages(data, blocks, empty_pages, meta)
        return blocks, meta

    # --- OCR -----------------------------------------------------------------------
    def _handle_empty_pages(
        self, data: bytes, blocks: list[Block], empty_pages: list[int], meta: dict[str, Any]
    ) -> list[Block]:
        """OCR text-less pages if possible, else record them in ``ocr_needed_pages``."""
        if not empty_pages:
            return blocks
        missing: list[int] = []
        ocr_blocks: list[Block] = []
        for page_no in empty_pages:
            text = ""
            if self.ocr:
                try:
                    text = _ocr_page(data, page_no)
                except _OcrUnavailable as e:
                    if not self._ocr_warned:
                        log.warning("OCR unavailable (%s); scanned pages will be skipped", e)
                        self._ocr_warned = True
            if text.strip():
                ocr_blocks += [
                    Block(type="paragraph", text=p, page=page_no, metadata={"ocr": True})
                    for p in _split_paragraphs(text)
                ]
            else:
                missing.append(page_no)
        if ocr_blocks:
            meta["ocr_pages"] = sorted({b.page for b in ocr_blocks if b.page is not None})
            blocks = sorted(blocks + ocr_blocks, key=lambda b: b.page or 0)  # stable within a page
        if missing:
            meta["ocr_needed_pages"] = missing
        return blocks


def _ocr_page(data: bytes, page_no: int) -> str:
    try:
        import pytesseract
        from pdf2image import convert_from_bytes
    except ImportError as e:
        raise _OcrUnavailable("install 'ragline[ocr]' (pytesseract, pdf2image)") from e
    try:
        images = convert_from_bytes(data, first_page=page_no, last_page=page_no, dpi=300)
        return "\n".join(pytesseract.image_to_string(img) for img in images)
    except Exception as e:  # missing tesseract/poppler binaries surface as assorted errors
        raise _OcrUnavailable(str(e)) from e


# --- layout helpers -------------------------------------------------------------------
def _outside_all(obj: dict[str, Any], boxes: list[Any]) -> bool:
    """pdfplumber filter: keep objects that sit outside every table box."""
    return not _inside_any(obj, boxes)


def _inside_any(obj: dict[str, Any], bboxes: list[tuple[float, float, float, float]]) -> bool:
    if "x0" not in obj or "top" not in obj:
        return False
    cx = (obj["x0"] + obj["x1"]) / 2
    cy = (obj["top"] + obj["bottom"]) / 2
    return any(x0 <= cx <= x1 and top <= cy <= bottom for x0, top, x1, bottom in bboxes)


def _lines(page: Any) -> list[_Line]:
    out = []
    for ln in page.extract_text_lines(return_chars=True, strip=True):
        text = " ".join(ln["text"].split())
        if not text:
            continue
        sizes = [c.get("size", 0.0) for c in ln.get("chars", [])] or [0.0]
        out.append(_Line(text=text, top=ln["top"], bottom=ln["bottom"], size=statistics.median(sizes)))
    return out


def _is_heading(line: _Line, body_size: float) -> bool:
    return (
        body_size > 0
        and line.size >= body_size * 1.15
        and len(line.text) <= 120
        and not line.text.endswith((".", ",", ";"))
    )


def _line_blocks(lines: list[_Line], body_size: float, page_no: int) -> list[tuple[float, Block]]:
    """Group a page's lines into heading and paragraph blocks, keyed by their top coordinate.

    Wrapped lines are joined with ``\n`` rather than spaces so the normalize
    cleaner can still repair hyphenated breaks and spot running headers.
    """
    out: list[tuple[float, Block]] = []
    para: list[_Line] = []

    def flush() -> None:
        if para:
            out.append((para[0].top, Block(type="paragraph", text="\n".join(ln.text for ln in para), page=page_no)))
            para.clear()

    for line in lines:
        if _is_heading(line, body_size):
            flush()
            level = 1 if line.size >= body_size * 1.5 else 2
            out.append((line.top, Block(type="heading", text=line.text, level=level, page=page_no)))
            continue
        if para:
            prev = para[-1]
            height = max(prev.bottom - prev.top, 1.0)
            if line.top - prev.bottom > 0.8 * height:
                flush()
        para.append(line)
    flush()
    return out


def _split_paragraphs(text: str) -> list[str]:
    paras = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n")]
    return [p for p in paras if p]
