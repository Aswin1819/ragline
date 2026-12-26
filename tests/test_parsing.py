"""Parser tests. Fixtures are generated in-memory so the suite stays offline and fast."""

from __future__ import annotations

import io

import pytest

from ragline.parsing import AutoParser, DocxParser, HtmlParser, MarkdownParser, ParseError, PdfParser
from ragline.parsing import pdf as pdf_module
from ragline.registry import create
from ragline.types import RawDocument


# --- a tiny hand-written PDF ------------------------------------------------------------
def make_pdf(page_streams: list[str], title: str = "Test Report") -> bytes:
    """Assemble a valid PDF (Helvetica, US Letter) from raw content streams.

    Hand-writing the file avoids a reportlab test dependency and lets us place
    text and ruling lines at exact coordinates.
    """
    n = len(page_streams)
    # object numbers: 1 catalog, 2 pages, 3 font, 4 info, then (page, content) pairs
    page_ids = [5 + 2 * i for i in range(n)]
    objs: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] /Count {n} >>".encode(),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        4: f"<< /Title ({title}) >>".encode(),
    }
    for pid, stream in zip(page_ids, page_streams):
        data = stream.encode("latin-1")
        objs[pid] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {pid + 1} 0 R >>"
        ).encode()
        objs[pid + 1] = f"<< /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = {}
    for num in sorted(objs):
        offsets[num] = out.tell()
        out.write(f"{num} 0 obj\n".encode() + objs[num] + b"\nendobj\n")
    xref = out.tell()
    size = max(objs) + 1
    out.write(f"xref\n0 {size}\n0000000000 65535 f \n".encode())
    for num in range(1, size):
        out.write(f"{offsets[num]:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {size} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def text(x: float, y: float, s: str, size: int = 11) -> str:
    return f"BT /F1 {size} Tf {x} {y} Td ({s}) Tj ET\n"


def table_stream(x0: float, top: float, cells: list[list[str]], w: float = 120, h: float = 20) -> str:
    rows, cols = len(cells), len(cells[0])
    s = "0.5 w\n"
    for r in range(rows + 1):
        y = top - r * h
        s += f"{x0} {y} m {x0 + cols * w} {y} l S\n"
    for c in range(cols + 1):
        x = x0 + c * w
        s += f"{x} {top} m {x} {top - rows * h} l S\n"
    for r, row in enumerate(cells):
        for c, cell in enumerate(row):
            s += text(x0 + c * w + 4, top - (r + 1) * h + 6, cell, size=10)
    return s


@pytest.fixture
def report_pdf() -> bytes:
    page1 = (
        text(72, 720, "Quarterly Results", size=20)
        + text(72, 690, "Revenue grew strongly in the third quarter driven by")
        + text(72, 676, "new enterprise customers across all regions.")
        + text(72, 640, "Costs were flat compared with the previous quarter.")
        + table_stream(72, 600, [["Region", "Revenue", "Growth"], ["EMEA", "4.2M", "12%"], ["APAC", "3.1M", "9%"]])
        + text(72, 500, "The table above summarises revenue by region.")
    )
    page2 = text(72, 720, "Outlook", size=20) + text(72, 690, "We expect continued growth next year.")
    page3 = ""  # a "scanned" page: no text layer at all
    return make_pdf([page1, page2, page3])


def raw(data: bytes, doc_id: str, mime: str = "application/octet-stream", **meta) -> RawDocument:
    return RawDocument(
        doc_id=doc_id, uri=f"file:///{doc_id}", data=data, mime=mime, metadata={"source": "test", **meta}
    )


# --- PDF -------------------------------------------------------------------------------
def test_pdf_extracts_headings_paragraphs_and_tables(report_pdf: bytes) -> None:
    doc = PdfParser(ocr=False).parse(raw(report_pdf, "report.pdf", "application/pdf"))

    assert doc.metadata["title"] == "Test Report"
    assert doc.metadata["pages"] == 3
    assert doc.metadata["source"] == "test"  # connector metadata carried over
    types = [(b.type, b.page) for b in doc.blocks]
    assert types[0] == ("heading", 1)
    assert doc.blocks[0].text == "Quarterly Results"

    tables = [b for b in doc.blocks if b.type == "table"]
    assert len(tables) == 1
    assert tables[0].page == 1
    assert tables[0].text.splitlines()[0] == "| Region | Revenue | Growth |"
    assert "| EMEA | 4.2M | 12% |" in tables[0].text
    # table cells must not leak into prose blocks
    prose = " ".join(b.text for b in doc.blocks if b.type == "paragraph")
    assert "EMEA" not in prose

    paragraphs = [b for b in doc.blocks if b.type == "paragraph" and b.page == 1]
    assert len(paragraphs) == 3  # two before the table, one after
    assert paragraphs[0].text.startswith("Revenue grew") and "regions." in paragraphs[0].text
    # document order: the table sits between the 2nd and 3rd paragraph
    order = [b.text[:6] for b in doc.blocks if b.page == 1]
    assert order.index("| Regi") == order.index("The ta") - 1

    assert any(b.type == "heading" and b.text == "Outlook" and b.page == 2 for b in doc.blocks)
    assert doc.text == "\n\n".join(b.text for b in doc.blocks)


def test_pdf_records_pages_needing_ocr(report_pdf: bytes) -> None:
    doc = PdfParser(ocr=False).parse(raw(report_pdf, "r.pdf"))
    assert doc.metadata["ocr_needed_pages"] == [3]


def test_pdf_ocr_unavailable_does_not_crash(report_pdf: bytes, monkeypatch) -> None:
    def no_ocr(data: bytes, page_no: int) -> str:
        raise pdf_module._OcrUnavailable("tesseract not installed")

    monkeypatch.setattr(pdf_module, "_ocr_page", no_ocr)
    doc = PdfParser(ocr=True).parse(raw(report_pdf, "r.pdf"))
    assert doc.metadata["ocr_needed_pages"] == [3]


def test_pdf_uses_ocr_text_when_available(report_pdf: bytes, monkeypatch) -> None:
    monkeypatch.setattr(pdf_module, "_ocr_page", lambda data, page_no: "Scanned appendix text.")
    doc = PdfParser(ocr=True).parse(raw(report_pdf, "r.pdf"))
    assert doc.metadata["ocr_pages"] == [3]
    assert "ocr_needed_pages" not in doc.metadata
    assert doc.blocks[-1].text == "Scanned appendix text." and doc.blocks[-1].page == 3


def test_pdf_falls_back_to_pypdf(report_pdf: bytes, monkeypatch) -> None:
    def broken(self, data):
        raise RuntimeError("layout engine exploded")

    monkeypatch.setattr(PdfParser, "_parse_pdfplumber", broken)
    doc = PdfParser(ocr=False).parse(raw(report_pdf, "r.pdf"))
    assert doc.metadata["parser_fallback"] == "pypdf"
    assert "Revenue grew strongly" in doc.text
    assert doc.metadata["ocr_needed_pages"] == [3]


def test_pdf_garbage_raises_parse_error() -> None:
    with pytest.raises(ParseError, match="bad.pdf"):
        PdfParser().parse(raw(b"%PDF-1.4 this is not really a pdf", "bad.pdf"))


# --- HTML ------------------------------------------------------------------------------
HTML = """<!doctype html><html><head><title>Ragline Docs</title><style>p{}</style></head>
<body>
<header><p>Site header</p></header>
<nav><ul><li>Home</li><li>About</li></ul></nav>
<main>
  <h1>Getting started</h1>
  <p>Install the package with <code>pip</code>.</p>
  <h2>Usage</h2>
  <ul><li>Configure sources</li><li>Run ingest</li></ul>
  <pre><code>ragline ingest --config pipeline.yaml</code></pre>
  <table><tr><th>Stage</th><th>Default</th></tr><tr><td>chunker</td><td>recursive</td></tr></table>
  <script>console.log("tracking")</script>
</main>
<footer>Copyright 2026</footer>
</body></html>"""


def test_html_blocks() -> None:
    doc = HtmlParser().parse(raw(HTML.encode(), "page.html", "text/html"))
    assert doc.metadata["title"] == "Ragline Docs"
    kinds = [(b.type, b.level) for b in doc.blocks]
    assert kinds == [("heading", 1), ("paragraph", 0), ("heading", 2), ("list", 0), ("code", 0), ("table", 0)]
    assert doc.blocks[1].text == "Install the package with pip."
    assert doc.blocks[3].text == "- Configure sources\n- Run ingest"
    assert doc.blocks[4].text == "ragline ingest --config pipeline.yaml"
    assert doc.blocks[5].text == "| Stage | Default |\n| --- | --- |\n| chunker | recursive |"
    for junk in ("Site header", "Home", "Copyright", "tracking"):
        assert junk not in doc.text


def test_html_without_semantic_tags_keeps_text() -> None:
    doc = HtmlParser().parse(raw(b"<html><body><div>Just a div with text</div></body></html>", "d.html"))
    assert doc.text == "Just a div with text"


# --- Markdown --------------------------------------------------------------------------
MARKDOWN = """# Title

Intro paragraph
spanning two lines.

## Steps

1. First
2. Second
   - nested

```python
# not a heading
print("hi")
```

| a | b |
|---|---|
| 1 | 2 |
"""


def test_markdown_blocks() -> None:
    doc = MarkdownParser().parse(raw(MARKDOWN.encode(), "readme.md", "text/markdown"))
    kinds = [(b.type, b.level) for b in doc.blocks]
    assert kinds == [("heading", 1), ("paragraph", 0), ("heading", 2), ("list", 0), ("code", 0), ("table", 0)]
    assert doc.blocks[1].text == "Intro paragraph\nspanning two lines."
    assert doc.blocks[3].text == "1. First\n2. Second\n  - nested"
    assert doc.blocks[4].text == '# not a heading\nprint("hi")'
    assert doc.blocks[4].metadata == {"lang": "python"}
    assert doc.blocks[5].text == "| a | b |\n| --- | --- |\n| 1 | 2 |"


# --- DOCX ------------------------------------------------------------------------------
def make_docx() -> bytes:
    import docx

    d = docx.Document()
    d.core_properties.title = "Policy"
    d.add_heading("Travel policy", level=1)
    d.add_paragraph("Employees may book economy flights.")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Class", "Allowed"
    t.cell(1, 0).text, t.cell(1, 1).text = "Economy", "Yes"
    d.add_heading("Exceptions", level=2)
    d.add_paragraph("Long-haul flights", style="List Bullet")
    d.add_paragraph("Medical needs", style="List Bullet")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_docx_blocks_in_document_order() -> None:
    doc = DocxParser().parse(raw(make_docx(), "policy.docx"))
    assert doc.metadata["title"] == "Policy"
    kinds = [(b.type, b.level) for b in doc.blocks]
    assert kinds == [("heading", 1), ("paragraph", 0), ("table", 0), ("heading", 2), ("list", 0)]
    assert doc.blocks[2].text == "| Class | Allowed |\n| --- | --- |\n| Economy | Yes |"
    assert doc.blocks[4].text == "- Long-haul flights\n- Medical needs"


def test_docx_invalid_raises_parse_error() -> None:
    with pytest.raises(ParseError):
        DocxParser().parse(raw(b"not a zip", "broken.docx"))


# --- auto dispatch ---------------------------------------------------------------------
def test_auto_dispatch(report_pdf: bytes) -> None:
    parser = create("parser", "auto", ocr=False)
    assert isinstance(parser, AutoParser)
    # by MIME
    assert parser.parse(raw(HTML.encode(), "x", "text/html")).metadata["title"] == "Ragline Docs"
    # by extension when MIME is generic
    assert parser.parse(raw(MARKDOWN.encode(), "notes.md")).blocks[0].type == "heading"
    assert parser.parse(raw(make_docx(), "policy.docx")).blocks[0].text == "Travel policy"
    # by magic bytes when neither helps
    assert parser.parse(raw(report_pdf, "blob")).metadata["pages"] == 3


def test_auto_plain_text_and_json_fallback() -> None:
    parser = AutoParser()
    # not UTF-8: decoded as Windows-1252, where 0xff is "ÿ" (not the U+FFFD replacement character)
    doc = parser.parse(raw(b"first para\n\nsecond \xff para", "notes.txt", "text/plain"))
    assert [b.text for b in doc.blocks] == ["first para", "second \xff para"]
    doc = parser.parse(raw(b'{"k": "v"}', "data.json", "application/json"))
    assert doc.text == '{\n  "k": "v"\n}'


def test_html_drops_sphinx_chrome_and_permalinks() -> None:
    from ragline.parsing.html import HtmlParser
    from ragline.types import RawDocument

    html = b"""<html><body><div class="related" role="navigation"><h3>Navigation</h3><ul><li>index</li></ul></div>
    <div class="body" role="main"><h1>Errors<a class="headerlink" href="#e">\xc2\xb6</a></h1>
    <p>Exceptions are raised.</p></div><div class="sphinxsidebar"><p>sidebar</p></div></body></html>"""
    doc = HtmlParser().parse(RawDocument(doc_id="x", uri="x", data=html, mime="text/html"))
    assert "Navigation" not in doc.text and "sidebar" not in doc.text and "\u00b6" not in doc.text
    assert doc.blocks[0].type == "heading" and doc.blocks[0].text == "Errors"
