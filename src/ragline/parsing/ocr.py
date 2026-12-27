"""OCR with Tesseract, for scanned PDF pages and images.

Two pieces are needed: the ``pytesseract`` package (``pip install
'ragline[ocr]'``) and the Tesseract program itself. The program is found in
this order:

1. the parser's ``tesseract_cmd`` setting,
2. the ``RAGLINE_TESSERACT`` environment variable,
3. ``tesseract`` on ``PATH``,
4. the default Windows install, ``C:\\Program Files\\Tesseract-OCR\\tesseract.exe``.

PDF pages are rendered with pypdfium2, which pdfplumber already depends on, so
no Poppler install is needed.

When either piece is missing, :class:`OcrUnavailable` says what to install.
The parsers then record the pages in ``ocr_needed_pages`` and the ingest warns,
so a scan is never silently empty.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any

WINDOWS_DEFAULT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
ENV_VAR = "RAGLINE_TESSERACT"
OCR_DPI = 300  # Tesseract is most accurate around 300 dpi


class OcrUnavailable(RuntimeError):
    """OCR cannot run here; the message says what to install or set."""


def find_tesseract(cmd: str | None = None) -> str | None:
    """Path of the Tesseract program, or None when it cannot be found."""
    for candidate in (cmd, os.environ.get(ENV_VAR)):
        if candidate:
            return candidate if Path(candidate).is_file() else shutil.which(candidate)
    found = shutil.which("tesseract")
    if found:
        return found
    if sys.platform == "win32" and WINDOWS_DEFAULT.is_file():
        return str(WINDOWS_DEFAULT)
    return None


def _pytesseract(cmd: str | None) -> Any:
    try:
        import pytesseract
    except ImportError as e:
        raise OcrUnavailable("install the OCR extra: pip install 'ragline[ocr]'") from e
    exe = find_tesseract(cmd)
    if exe is None:
        where = f"set {ENV_VAR} or the parser's tesseract_cmd" if cmd is None else f"tesseract_cmd {cmd!r} not found"
        raise OcrUnavailable(f"Tesseract is not installed or not found ({where})")
    pytesseract.pytesseract.tesseract_cmd = exe
    return pytesseract


def ocr_image(image: Any, lang: str = "eng", cmd: str | None = None) -> str:
    """Text of a PIL image."""
    pytesseract = _pytesseract(cmd)
    try:
        return str(pytesseract.image_to_string(image, lang=lang))
    except Exception as e:  # a broken install or a missing language pack surface as assorted errors
        raise OcrUnavailable(f"Tesseract failed: {e}") from e


def ocr_pdf_page(data: bytes, page_no: int, lang: str = "eng", cmd: str | None = None) -> str:
    """Text of one PDF page (1-based), rendered at :data:`OCR_DPI`."""
    _pytesseract(cmd)  # fail before rendering when OCR cannot run anyway
    import pypdfium2

    pdf = pypdfium2.PdfDocument(data)
    try:
        image = pdf[page_no - 1].render(scale=OCR_DPI / 72).to_pil()
    finally:
        pdf.close()
    return ocr_image(image, lang, cmd)
