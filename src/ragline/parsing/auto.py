"""Format-dispatching parser: the default for mixed-format sources."""

from __future__ import annotations

import json
from pathlib import PurePosixPath

from ..interfaces import Parser
from ..registry import register
from ..types import Block, ParsedDocument, RawDocument
from .base import decode_text, make_document
from .docx import DocxParser
from .html import HtmlParser
from .image import IMAGE_EXTENSIONS, ImageParser
from .markdown import MarkdownParser
from .pdf import PdfParser

_EXT_KIND = {
    ".pdf": "pdf",
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".markdown": "markdown",
    ".docx": "docx",
    ".json": "json",
    **{ext: "image" for ext in IMAGE_EXTENSIONS},
}
_MIME_KIND = {
    "application/pdf": "pdf",
    "text/html": "html",
    "application/xhtml+xml": "html",
    "text/markdown": "markdown",
    "text/x-markdown": "markdown",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/json": "json",
    "image/png": "image",
    "image/jpeg": "image",
    "image/tiff": "image",
    "image/bmp": "image",
    "image/gif": "image",
    "image/webp": "image",
}


@register("parser", "auto")
class AutoParser(Parser):
    """Pick a parser from the MIME type, then the URI extension, then magic bytes.

    Anything unrecognised is decoded as text (UTF-8, else Windows-1252/Latin-1), so
    an odd file degrades to plain paragraphs instead of failing the run.
    JSON is pretty-printed so keys and values tokenise sensibly.
    """

    def __init__(
        self, ocr: bool = True, pdf_tables: bool = True, ocr_lang: str = "eng", tesseract_cmd: str | None = None
    ) -> None:
        self._parsers: dict[str, Parser] = {
            "pdf": PdfParser(ocr=ocr, tables=pdf_tables, ocr_lang=ocr_lang, tesseract_cmd=tesseract_cmd),
            "image": ImageParser(ocr=ocr, ocr_lang=ocr_lang, tesseract_cmd=tesseract_cmd),
            "html": HtmlParser(),
            "markdown": MarkdownParser(),
            "docx": DocxParser(),
        }

    @staticmethod
    def detect(raw: RawDocument) -> str:
        kind = _MIME_KIND.get(raw.mime.split(";")[0].strip().lower())
        if kind:
            return kind
        path = PurePosixPath(raw.uri.split("?", 1)[0].split("#", 1)[0] or raw.doc_id)
        kind = _EXT_KIND.get(path.suffix.lower())
        if kind:
            return kind
        head = raw.data[:512].lstrip()
        if head.startswith(b"%PDF"):
            return "pdf"
        if head.startswith((b"\x89PNG", b"\xff\xd8\xff", b"II*\x00", b"MM\x00*")):
            return "image"
        if head[:15].lower().startswith((b"<!doctype html", b"<html")):
            return "html"
        return "text"

    def parse(self, raw: RawDocument) -> ParsedDocument:
        kind = self.detect(raw)
        if kind in self._parsers:
            return self._parsers[kind].parse(raw)
        text = decode_text(raw.data)
        if kind == "json":
            try:
                text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                pass  # malformed JSON is still useful as text
        paras = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]
        return make_document(raw, [Block(type="paragraph", text=p) for p in paras])
