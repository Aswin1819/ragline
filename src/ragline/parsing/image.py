"""Image parser: scanned pages saved as PNG, JPEG, TIFF and similar, read with OCR."""

from __future__ import annotations

import io

from ..interfaces import Parser
from ..registry import register
from ..types import Block, ParsedDocument, RawDocument
from .base import ParseError, make_document
from .ocr import OcrUnavailable, ocr_image

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp")


@register("parser", "image")
class ImageParser(Parser):
    """OCR every frame of an image into paragraphs.

    A multi-page TIFF becomes one page per frame. When OCR cannot run, the
    document is kept with no text and ``metadata["ocr_needed_pages"]`` set, so
    the ingest warns about it instead of failing the run.
    """

    def __init__(self, ocr: bool = True, ocr_lang: str = "eng", tesseract_cmd: str | None = None) -> None:
        self.ocr = ocr
        self.ocr_lang = ocr_lang
        self.tesseract_cmd = tesseract_cmd

    def parse(self, raw: RawDocument) -> ParsedDocument:
        from PIL import Image, ImageSequence, UnidentifiedImageError

        try:
            img = Image.open(io.BytesIO(raw.data))
            frames = [f.convert("RGB") for f in ImageSequence.Iterator(img)]
        except (UnidentifiedImageError, OSError) as e:
            raise ParseError(f"{raw.doc_id}: unreadable image ({e})") from e
        pages = list(range(1, len(frames) + 1))
        if not self.ocr:
            return make_document(raw, [], pages=len(frames), ocr_needed_pages=pages, ocr_error="OCR is turned off")
        blocks: list[Block] = []
        missing: list[int] = []
        try:
            for page_no, frame in zip(pages, frames, strict=True):
                paras = _paragraphs(ocr_image(frame, self.ocr_lang, self.tesseract_cmd))
                blocks += [Block(type="paragraph", text=p, page=page_no, metadata={"ocr": True}) for p in paras]
                if not paras:
                    missing.append(page_no)
        except OcrUnavailable as e:
            return make_document(raw, [], pages=len(frames), ocr_needed_pages=pages, ocr_error=str(e))
        extra: dict[str, object] = {"pages": len(frames), "ocr_pages": sorted({b.page for b in blocks if b.page})}
        if missing:
            extra["ocr_needed_pages"] = missing
        return make_document(raw, blocks, **extra)


def _paragraphs(text: str) -> list[str]:
    paras = [" ".join(p.split()) for p in text.replace("\r\n", "\n").split("\n\n")]
    return [p for p in paras if p]
