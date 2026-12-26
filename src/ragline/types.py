"""Core data types that flow between pipeline stages.

Every stage consumes and produces these plain dataclasses, so stages can be
swapped without touching each other. Keep them free of heavy dependencies.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class RawDocument:
    """What a connector yields: bytes plus where they came from.

    ``doc_id`` must be stable across runs for the same logical document
    (e.g. a relative path or a URL) - incremental indexing keys on it.
    """

    doc_id: str
    uri: str
    data: bytes
    mime: str = "application/octet-stream"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return sha256_bytes(self.data)


@dataclass
class Block:
    """A structural unit of a parsed document.

    type: one of "heading", "paragraph", "table", "code", "list".
    level: heading depth (1 = top) for headings, else 0.
    page: 1-based page number when known (PDF), else None.
    """

    type: str
    text: str
    level: int = 0
    page: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    doc_id: str
    uri: str
    text: str
    blocks: list[Block] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    content_hash: str = ""  # hash of the *raw* bytes, set by the runtime

    def __post_init__(self) -> None:
        if not self.blocks and self.text:
            self.blocks = [Block(type="paragraph", text=self.text)]
        if not self.text and self.blocks:
            self.text = "\n\n".join(b.text for b in self.blocks)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None

    @property
    def text_hash(self) -> str:
        return sha256_text(self.text)

    @staticmethod
    def make_id(doc_id: str, index: int) -> str:
        return f"{doc_id}#{index}"


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    # per-stage scores, e.g. {"dense": 0.81, "bm25": 12.3, "rrf": 0.03, "rerank": 4.2}
    scores: dict[str, float] = field(default_factory=dict)
    # per-stage ranks (1-based), useful in the inspection UI
    ranks: dict[str, int] = field(default_factory=dict)


@dataclass
class Citation:
    marker: int  # the [n] in the answer text
    chunk_id: str
    doc_id: str
    uri: str = ""
    quote: str = ""
    # False when the sentences that cite this source share few words with it, or
    # contain a number it does not: a cheap "is the citation real?" signal.
    supported: bool = True
    note: str = ""


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False
    abstain_reason: str = ""
    contexts: list[ScoredChunk] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
