"""HTML parser (BeautifulSoup + lxml)."""

from __future__ import annotations

from typing import Any

from ..interfaces import Parser
from ..registry import register
from ..types import Block, ParsedDocument, RawDocument
from .base import make_document, rows_to_markdown

# Page chrome that repeats across a site and pollutes retrieval if indexed.
_DROP = ["script", "style", "noscript", "template", "nav", "footer", "header", "aside", "form", "iframe", "svg"]
# Chrome that is not marked up with semantic tags: ARIA roles, and the
# class names used by the big doc generators (Sphinx, MkDocs, Docusaurus).
_DROP_SELECTORS = [
    '[role="navigation"]',
    '[role="banner"]',
    '[role="contentinfo"]',
    '[role="search"]',
    ".related",
    ".sphinxsidebar",
    ".headerlink",
    ".md-sidebar",
    ".md-header",
    ".md-footer",
    ".theme-doc-sidebar-container",
    ".breadcrumbs",
    ".toc",
]
_HEADINGS = {f"h{i}": i for i in range(1, 7)}
_BLOCK_TAGS = [*_HEADINGS, "p", "ul", "ol", "pre", "table", "blockquote", "dl"]


def _text(el: Any) -> str:
    # No separator: inline tags (<code>, <a>) must not add spaces ("pip ."); the
    # source whitespace between block-level children already separates words.
    return " ".join(el.get_text().split())


def _table_markdown(table: Any) -> str:
    rows = []
    for tr in table.find_all("tr"):
        if tr.find_parent("table") is not table:  # skip rows of nested tables
            continue
        rows.append([_text(c) for c in tr.find_all(["th", "td"], recursive=False)])
    return rows_to_markdown(rows)


def decode_html(data: bytes) -> str:
    """Decode bytes, letting BeautifulSoup's charset sniffing handle non-UTF-8 pages."""
    from bs4 import UnicodeDammit

    return UnicodeDammit(data, is_html=True).unicode_markup or data.decode("utf-8", errors="replace")


@register("parser", "html")
class HtmlParser(Parser):
    """Turn an HTML page into structural blocks, in document order.

    Navigation, headers, footers and asides are dropped before extraction:
    they are identical on every page of a site and would otherwise dominate
    nearest-neighbour search. Headings keep their level so the chunker can
    attach section paths to chunks.
    """

    def parse(self, raw: RawDocument) -> ParsedDocument:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(decode_html(raw.data), "lxml")
        title = _text(soup.title) if soup.title else ""
        for tag in soup.find_all(_DROP):
            tag.decompose()
        for tag in soup.select(", ".join(_DROP_SELECTORS)):
            tag.decompose()
        root = soup.find("main") or soup.find(True, attrs={"role": "main"}) or soup.find("article") or soup.body or soup

        blocks: list[Block] = []
        emitted: set[int] = set()  # ids, since bs4 Tags compare equal by content
        for el in root.find_all(_BLOCK_TAGS):
            if any(id(parent) in emitted for parent in el.parents):
                continue  # already covered by an enclosing list/table/pre/blockquote
            blocks.append(self._block(el))
            emitted.add(id(el))
        if not blocks:  # markup without semantic tags: keep the visible text
            text = root.get_text("\n", strip=True)
            blocks = [Block(type="paragraph", text=p) for p in text.split("\n") if p.strip()]

        extra = {"title": title} if title else {}
        return make_document(raw, blocks, **extra)

    @staticmethod
    def _block(el: Any) -> Block:
        name = el.name
        if name in _HEADINGS:
            return Block(type="heading", text=_text(el), level=_HEADINGS[name])
        if name == "pre":
            return Block(type="code", text=el.get_text().strip("\n"))
        if name == "table":
            return Block(type="table", text=_table_markdown(el))
        if name in ("ul", "ol"):
            items = [_text(li) for li in el.find_all("li", recursive=False)]
            marks = [f"{i}." for i in range(1, len(items) + 1)] if name == "ol" else ["-"] * len(items)
            return Block(type="list", text="\n".join(f"{m} {t}" for m, t in zip(marks, items) if t))
        return Block(type="paragraph", text=_text(el))
