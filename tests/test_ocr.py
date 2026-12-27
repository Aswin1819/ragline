"""OCR for scanned PDFs and images (docs/edge-cases.md, "Files").

The tests marked ``needs_tesseract`` run the real Tesseract program and are
skipped where it is not installed; the rest stub OCR out and always run.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from ragline.parsing import AutoParser, ImageParser, ocr
from ragline.parsing.base import ParseError
from ragline.runtime.pipeline import Pipeline
from ragline.types import RawDocument
from tests.conftest import offline_config, write_docs


def _have_tesseract() -> bool:
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return ocr.find_tesseract() is not None


needs_tesseract = pytest.mark.skipif(not _have_tesseract(), reason="Tesseract or pytesseract is not installed")

NOTICE = [
    "NOTICE OF OFFICE MOVE",
    "From 2 June 2026 the Quillfield support desk moves",
    "to the fourth floor of Marrow House, room 4.12.",
    "The desk phone number stays the same.",
]


def _page_image(lines: list[str]):
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("L", (1400, 600), 255)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=36)
    for i, line in enumerate(lines):
        draw.text((80, 80 + i * 70), line, fill=20, font=font)
    return img


def _scanned_pdf(lines: list[str]) -> bytes:
    buf = io.BytesIO()
    _page_image(lines).save(buf, "PDF", resolution=150.0)
    return buf.getvalue()


def _png(lines: list[str]) -> bytes:
    buf = io.BytesIO()
    _page_image(lines).save(buf, "PNG")
    return buf.getvalue()


def raw(data: bytes, doc_id: str, mime: str = "") -> RawDocument:
    return RawDocument(doc_id=doc_id, uri=f"mem://{doc_id}", data=data, mime=mime)


# --- real Tesseract ------------------------------------------------------------------


@needs_tesseract
def test_real_ocr_reads_a_scanned_pdf_and_an_image(tmp_path: Path) -> None:
    docs = write_docs(tmp_path / "docs", {"vpn.md": "# VPN\n\nUse the GlobalConnect client with MFA."})
    (docs / "move-scan.pdf").write_bytes(_scanned_pdf(NOTICE))
    (docs / "move-fax.png").write_bytes(_png(NOTICE[:1] + ["Desk hours are 8am to 6pm, Monday to Friday."]))
    with Pipeline(offline_config(tmp_path, docs, cleaners=[{"type": "normalize"}])) as p:
        rep = p.ingest()
        hits = p.retrieve("Which room is the support desk moving to?", k=3, mode="bm25")
        hours = p.retrieve("desk hours Monday to Friday", k=3, mode="bm25")
    assert rep.warnings == [] and rep.counts["dropped"] == 0
    assert hits[0].chunk.doc_id == "move-scan.pdf" and "4.12" in hits[0].chunk.text
    assert hours[0].chunk.doc_id == "move-fax.png" and "8am to 6pm" in hours[0].chunk.text


@needs_tesseract
def test_real_ocr_marks_pages_and_keeps_them_citable() -> None:
    doc = AutoParser().parse(raw(_scanned_pdf(NOTICE), "move.pdf", "application/pdf"))
    assert doc.metadata["ocr_pages"] == [1] and "ocr_needed_pages" not in doc.metadata
    assert all(b.page == 1 and b.metadata.get("ocr") for b in doc.blocks)
    assert "Marrow House" in doc.text


# --- finding Tesseract ---------------------------------------------------------------


def test_tesseract_is_found_from_setting_then_env_then_path_then_windows_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exe = tmp_path / "tess.exe"
    exe.write_bytes(b"")
    other = tmp_path / "other.exe"
    other.write_bytes(b"")
    monkeypatch.setattr(ocr.shutil, "which", lambda name: None)
    monkeypatch.setattr(ocr, "WINDOWS_DEFAULT", tmp_path / "missing.exe")
    monkeypatch.delenv(ocr.ENV_VAR, raising=False)
    assert ocr.find_tesseract() is None
    monkeypatch.setattr(ocr, "WINDOWS_DEFAULT", other)
    monkeypatch.setattr(ocr.sys, "platform", "win32")
    assert ocr.find_tesseract() == str(other)
    monkeypatch.setenv(ocr.ENV_VAR, str(exe))
    assert ocr.find_tesseract() == str(exe)
    assert ocr.find_tesseract(str(other)) == str(other)  # the parser setting wins over the env var


def test_a_wrong_tesseract_path_is_a_clear_warning_not_a_crash(tmp_path: Path) -> None:
    pytest.importorskip("pytesseract")
    docs = write_docs(tmp_path / "docs", {"vpn.md": "# VPN\n\nUse the GlobalConnect client with MFA."})
    (docs / "move-fax.png").write_bytes(_png(NOTICE))
    parser = {"type": "auto", "tesseract_cmd": str(tmp_path / "no-such-tesseract.exe")}
    with Pipeline(offline_config(tmp_path, docs, parser=parser)) as p:
        rep = p.ingest()
    notes = [w["warning"] for w in rep.warnings if w["doc_id"] == "move-fax.png"]
    assert any("not OCR'd" in n and "no-such-tesseract" in n for n in notes)
    assert any("not searchable" in n for n in notes)


# --- images without OCR --------------------------------------------------------------


def test_image_without_ocr_is_flagged_with_the_reason(tmp_path: Path) -> None:
    docs = write_docs(tmp_path / "docs", {"vpn.md": "# VPN\n\nUse the GlobalConnect client with MFA."})
    (docs / "move-fax.png").write_bytes(_png(NOTICE))
    with Pipeline(offline_config(tmp_path, docs, parser={"type": "auto", "ocr": False})) as p:
        rep = p.ingest()
    assert rep.counts["dropped"] == 1
    notes = [w["warning"] for w in rep.warnings if w["doc_id"] == "move-fax.png"]
    assert any("OCR is turned off" in n for n in notes)


def test_images_are_detected_by_extension_and_magic_bytes() -> None:
    png = _png(["x"])
    assert AutoParser.detect(raw(png, "fax.PNG")) == "image"
    assert AutoParser.detect(raw(png, "upload.bin", "application/octet-stream")) == "image"
    assert AutoParser.detect(raw(b"\xff\xd8\xff\xe0rest", "photo")) == "image"


def test_a_broken_image_fails_alone_with_a_parse_error() -> None:
    with pytest.raises(ParseError, match="unreadable image"):
        ImageParser(ocr=False).parse(raw(b"\x89PNG not really", "bad.png", "image/png"))


def test_image_ocr_uses_each_tiff_frame_as_a_page(monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    from ragline.parsing import image as image_module

    frames = [Image.new("L", (40, 40), 255) for _ in range(3)]
    buf = io.BytesIO()
    frames[0].save(buf, "TIFF", save_all=True, append_images=frames[1:])
    texts = iter(["First page text.", "", "Third page text."])
    monkeypatch.setattr(image_module, "ocr_image", lambda *_a: next(texts))
    doc = ImageParser().parse(raw(buf.getvalue(), "scan.tiff", "image/tiff"))
    assert [b.page for b in doc.blocks] == [1, 3]
    assert doc.metadata["ocr_pages"] == [1, 3] and doc.metadata["ocr_needed_pages"] == [2]
