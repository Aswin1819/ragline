"""Markdown parser built on the markdown-it-py token stream."""

from __future__ import annotations

from functools import cache
from typing import Any

from ..interfaces import Parser
from ..registry import register
from ..types import Block, ParsedDocument, RawDocument
from .base import make_document, rows_to_markdown


@cache
def _markdown_it() -> Any:
    from markdown_it import MarkdownIt

    return MarkdownIt("commonmark").enable("table")


@register("parser", "markdown")
class MarkdownParser(Parser):
    """Map markdown structure to blocks.

    Using a real CommonMark tokenizer (instead of regexes on ``#``) means
    fenced code containing ``# comments`` is not mistaken for headings, and
    GFM tables are recognised so they can be re-emitted as normalised
    markdown table blocks.
    """

    def parse(self, raw: RawDocument) -> ParsedDocument:
        text = raw.data.decode("utf-8", errors="replace")
        tokens = _markdown_it().parse(text)
        blocks: list[Block] = []
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok.type == "heading_open":
                blocks.append(Block(type="heading", text=tokens[i + 1].content.strip(), level=int(tok.tag[1])))
                i += 3
            elif tok.type == "paragraph_open":
                blocks.append(Block(type="paragraph", text=tokens[i + 1].content.strip()))
                i += 3
            elif tok.type in ("fence", "code_block"):
                blocks.append(
                    Block(
                        type="code",
                        text=tok.content.rstrip("\n"),
                        metadata={"lang": tok.info.strip()} if tok.info.strip() else {},
                    )
                )
                i += 1
            elif tok.type in ("bullet_list_open", "ordered_list_open"):
                end = self._matching_close(tokens, i)
                blocks.append(Block(type="list", text=self._list_text(tokens[i : end + 1])))
                i = end + 1
            elif tok.type == "table_open":
                end = self._matching_close(tokens, i)
                blocks.append(Block(type="table", text=self._table_text(tokens[i : end + 1])))
                i = end + 1
            elif tok.type == "html_block":
                blocks.append(Block(type="paragraph", text=tok.content.strip()))
                i += 1
            else:  # blockquote/hr wrappers: their inner paragraphs are handled above
                i += 1
        return make_document(raw, blocks)

    @staticmethod
    def _matching_close(tokens: list[Any], start: int) -> int:
        depth = 0
        for j in range(start, len(tokens)):
            depth += tokens[j].nesting
            if depth == 0:
                return j
        return len(tokens) - 1

    @staticmethod
    def _list_text(tokens: list[Any]) -> str:
        """Flatten (possibly nested) list tokens to indented ``- item`` lines."""
        lines: list[str] = []
        depth = -1
        counters: list[int | None] = []
        for tok in tokens:
            if tok.type in ("bullet_list_open", "ordered_list_open"):
                depth += 1
                start = tok.attrGet("start")
                counters.append(int(start) if start else 1 if tok.type == "ordered_list_open" else None)
            elif tok.type in ("bullet_list_close", "ordered_list_close"):
                depth -= 1
                counters.pop()
            elif tok.type == "list_item_open":
                n = counters[-1]
                marker = "-" if n is None else f"{n}."
                if n is not None:
                    counters[-1] = n + 1
                lines.append("  " * depth + marker + " ")
            elif tok.type == "inline" and lines:
                sep = "" if lines[-1].endswith(" ") else " "
                lines[-1] += sep + tok.content.strip()
            elif tok.type in ("fence", "code_block") and lines:
                lines[-1] += " " + " ".join(tok.content.split())
        return "\n".join(line.rstrip() for line in lines if line.strip())

    @staticmethod
    def _table_text(tokens: list[Any]) -> str:
        rows: list[list[str]] = []
        for tok in tokens:
            if tok.type == "tr_open":
                rows.append([])
            elif tok.type == "inline" and rows:
                rows[-1].append(tok.content.strip())
        return rows_to_markdown(rows)
