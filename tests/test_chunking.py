"""Offline tests for the chunkers and their shared text helpers."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np
import pytest

from ragline import registry
from ragline.chunking import FixedChunker, RecursiveChunker, SemanticChunker, StructureChunker
from ragline.chunking.text import recursive_split, split_sentences
from ragline.interfaces import Embedder
from ragline.types import Block, Chunk, ParsedDocument

LOREM = (
    "Ragline ingests documents from many sources. It parses them into blocks. "
    "Chunkers then cut the text into retrievable pieces.\n\n"
    "Embeddings are computed per chunk and cached by text hash. Unchanged chunks "
    "are never re-embedded, which keeps incremental runs cheap.\n\n"
    "Retrieval combines dense vectors with BM25. Results are fused with reciprocal "
    "rank fusion and optionally reranked by a cross-encoder model."
) * 4


def doc_of(text: str = "", blocks: list[Block] | None = None, **meta: object) -> ParsedDocument:
    return ParsedDocument(doc_id="doc-1", uri="file://doc-1", text=text, blocks=blocks or [], metadata=dict(meta))


def assert_well_formed(chunks: list[Chunk], doc: ParsedDocument, name: str) -> None:
    assert chunks, "expected at least one chunk"
    for i, c in enumerate(chunks):
        assert c.index == i
        assert c.chunk_id == Chunk.make_id(doc.doc_id, i)
        assert c.doc_id == doc.doc_id
        assert c.text.strip() and c.text == c.text.strip()
        assert c.metadata["chunker"] == name
        if "char_start" in c.metadata:
            assert doc.text[c.metadata["char_start"] : c.metadata["char_end"]] == c.text


# --- helpers -----------------------------------------------------------------


def test_split_sentences_handles_abbreviations_and_newlines() -> None:
    text = "Use e.g. the CLI. Dr. Smith agreed! Was it fast? yes it was.\nNext line"
    got = [text[s:e] for s, e in split_sentences(text)]
    assert got == ["Use e.g. the CLI.", "Dr. Smith agreed!", "Was it fast? yes it was.", "Next line"]


def test_recursive_split_never_splits_words_unless_forced() -> None:
    text = " ".join(f"word{i:03d}" for i in range(200))
    spans = recursive_split(text, 50, 10)
    for s, e in spans:
        assert e - s <= 50
        assert re.fullmatch(r"word\d{3}( word\d{3})*", text[s:e])
    # A single 120-char token forces character cuts.
    forced = recursive_split("x" * 120, 50, 0)
    assert [e - s for s, e in forced] == [50, 50, 20]


def test_recursive_split_rejects_bad_overlap() -> None:
    with pytest.raises(ValueError):
        recursive_split("abc", 10, 10)


# --- fixed -------------------------------------------------------------------


def test_fixed_chars_overlap_and_coverage() -> None:
    text = "".join(chr(ord("a") + i % 26) for i in range(1000))  # no whitespace to trim
    doc = doc_of(text)
    chunks = FixedChunker(chunk_size=300, chunk_overlap=50).chunk(doc)
    assert_well_formed(chunks, doc, "fixed")
    starts = [c.metadata["char_start"] for c in chunks]
    assert starts == [0, 250, 500, 750]
    for a, b in zip(chunks, chunks[1:]):
        assert a.text[-50:] == b.text[:50]  # exact overlap
    assert chunks[-1].metadata["char_end"] == len(text)
    assert all(len(c.text) <= 300 for c in chunks)


def test_fixed_tokens_counts_whitespace_tokens() -> None:
    text = " ".join(f"t{i}" for i in range(25))
    doc = doc_of(text)
    chunks = FixedChunker(chunk_size=10, chunk_overlap=3, unit="tokens").chunk(doc)
    assert_well_formed(chunks, doc, "fixed")
    toks = [c.text.split() for c in chunks]
    assert all(len(t) <= 10 for t in toks)
    assert toks[0][-3:] == toks[1][:3]
    assert toks[-1][-1] == "t24"


def test_fixed_validates_params() -> None:
    with pytest.raises(ValueError):
        FixedChunker(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        FixedChunker(unit="words")  # type: ignore[arg-type]


# --- recursive ---------------------------------------------------------------


def test_recursive_respects_size_overlap_and_metadata() -> None:
    doc = doc_of(LOREM, lang="en")
    chunks = RecursiveChunker(chunk_size=120, chunk_overlap=60).chunk(doc)
    assert_well_formed(chunks, doc, "recursive")
    assert all(len(c.text) <= 120 for c in chunks)
    assert all(c.metadata["lang"] == "en" for c in chunks)
    # Neighbours overlap in the source text, by at most chunk_overlap chars.
    overlaps = [a.metadata["char_end"] - b.metadata["char_start"] for a, b in zip(chunks, chunks[1:])]
    assert any(o > 0 for o in overlaps)
    assert all(o <= 60 for o in overlaps)
    # Doc metadata is copied, not shared.
    chunks[0].metadata["lang"] = "xx"
    assert doc.metadata["lang"] == "en"


def test_recursive_is_deterministic() -> None:
    a = RecursiveChunker(chunk_size=150, chunk_overlap=30).chunk(doc_of(LOREM))
    b = RecursiveChunker(chunk_size=150, chunk_overlap=30).chunk(doc_of(LOREM))
    assert [(c.chunk_id, c.text, c.metadata) for c in a] == [(c.chunk_id, c.text, c.metadata) for c in b]


def test_offset_chunkers_map_pages_from_blocks() -> None:
    blocks = [Block("paragraph", f"Page {p} says something about topic {p}. " * 5, page=p) for p in (1, 2, 3)]
    doc = doc_of(blocks=blocks)
    chunks = RecursiveChunker(chunk_size=250, chunk_overlap=0).chunk(doc)
    assert len(chunks) == 3
    for c in chunks:
        mentioned = {int(p) for p in re.findall(r"Page (\d)", c.text)}
        assert (c.metadata["page_start"], c.metadata["page_end"]) == (min(mentioned), max(mentioned))


def test_whitespace_only_document_yields_no_chunks() -> None:
    doc = doc_of("   \n\n \t ")
    for chunker in (FixedChunker(), RecursiveChunker(), StructureChunker()):
        assert chunker.chunk(doc) == []


# --- structure ---------------------------------------------------------------


def manual() -> ParsedDocument:
    return doc_of(
        blocks=[
            Block("paragraph", "Intro text for the manual. " * 3, page=1),
            Block("heading", "Install", level=1, page=1),
            Block("paragraph", "General install notes. " * 4, page=1),
            Block("heading", "Windows", level=2, page=2),
            Block("paragraph", "Run the installer as administrator. " * 8, page=2),
            Block("heading", "Linux", level=2, page=3),
            Block("paragraph", "Use the package manager. " * 8, page=3),
            Block("heading", "Configure", level=1, page=4),
            Block("paragraph", "Edit the YAML config file. " * 8, page=4),
        ]
    )


def test_structure_heading_paths_and_prefix() -> None:
    doc = manual()
    chunks = StructureChunker(max_chars=400, min_chars=0).chunk(doc)
    assert_well_formed(chunks, doc, "structure")
    paths = [c.metadata["heading_path"] for c in chunks]
    assert paths == ["", "Install", "Install > Windows", "Install > Linux", "Configure"]
    win = chunks[2]
    assert win.text.startswith("Install > Windows\n")
    assert "Run the installer" in win.text
    assert (win.metadata["page_start"], win.metadata["page_end"]) == (2, 2)
    # Sections never mix.
    assert "package manager" not in win.text


def test_structure_without_heading_prefix_keeps_heading_line() -> None:
    chunks = StructureChunker(max_chars=400, min_chars=0, include_heading_path=False).chunk(manual())
    win = next(c for c in chunks if c.metadata["heading_path"] == "Install > Windows")
    assert win.text.startswith("Windows\n")
    assert "Install > Windows" not in win.text


def test_structure_merges_small_sections_but_respects_max() -> None:
    blocks: list[Block] = []
    for i in range(6):
        blocks += [Block("heading", f"S{i}", level=1, page=i + 1), Block("paragraph", f"Tiny section {i}.", page=i + 1)]
    doc = doc_of(blocks=blocks)
    chunks = StructureChunker(max_chars=60, min_chars=40).chunk(doc)
    assert len(chunks) < 6
    assert all(len(c.text) <= 60 for c in chunks)
    first = chunks[0]
    assert first.metadata["heading_path"] == "S0"
    assert "S1\nTiny section 1." in first.text  # merged section keeps its own heading line
    assert first.metadata["page_end"] > first.metadata["page_start"]


def test_structure_page_breaks_keep_each_chunk_on_one_page() -> None:
    blocks = [Block("heading", "Results", level=1, page=1)]
    blocks += [Block("paragraph", f"Paragraph {i} on page {1 + i // 2}.", page=1 + i // 2) for i in range(6)]
    doc = doc_of(blocks=blocks)
    packed = StructureChunker(max_chars=1200, min_chars=200).chunk(doc)
    paged = StructureChunker(max_chars=1200, min_chars=200, page_breaks=True).chunk(doc)
    assert len(packed) == 1 and packed[0].metadata["page_end"] == 3  # default packs across pages
    assert [(c.metadata["page_start"], c.metadata["page_end"]) for c in paged] == [(1, 1), (2, 2), (3, 3)]
    assert all(c.text.startswith("Results\n") for c in paged)  # every page part keeps its heading
    assert_well_formed(paged, doc, "structure")


def test_structure_page_breaks_do_not_merge_small_parts_across_pages() -> None:
    blocks: list[Block] = []
    for i in range(4):
        blocks += [
            Block("heading", f"S{i}", level=1, page=1 + i // 2),
            Block("paragraph", f"Tiny {i}.", page=1 + i // 2),
        ]
    chunks = StructureChunker(max_chars=200, min_chars=100, page_breaks=True).chunk(doc_of(blocks=blocks))
    assert [(c.metadata["page_start"], c.metadata["page_end"]) for c in chunks] == [(1, 1), (2, 2)]


def test_structure_context_line_names_the_document() -> None:
    blocks = [
        Block("heading", "Cash flow", level=1, page=4),
        Block("paragraph", "Capital expenditure was $1.2bn.", page=4),
    ]
    doc = ParsedDocument(
        doc_id="BOEING_2022_10K.pdf", uri="file://x", text="", blocks=blocks, metadata={"form": "10-K"}
    )
    (chunk,) = StructureChunker(context="{name}").chunk(doc)
    assert chunk.text.splitlines()[:2] == ["BOEING 2022 10K", "Cash flow"]
    (chunk,) = StructureChunker(context="{name} ({form}) {missing}").chunk(doc)
    assert chunk.text.splitlines()[0] == "BOEING 2022 10K (10-K)"  # unknown keys render empty
    assert StructureChunker().chunk(doc)[0].text.startswith("Cash flow")  # off by default
    with pytest.raises(ValueError, match="context template"):
        StructureChunker(context="{name").chunk(doc)


def test_structure_splits_oversized_paragraph_within_limit() -> None:
    doc = doc_of(blocks=[Block("heading", "Big", level=1), Block("paragraph", LOREM)])
    chunks = StructureChunker(max_chars=300, min_chars=0).chunk(doc)
    assert len(chunks) > 3
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.text.startswith("Big\n") for c in chunks)
    assert all("page_start" not in c.metadata for c in chunks)


TABLE = "| port | service |\n|---|---|\n" + "\n".join(f"| {8000 + i} | svc-{i:02d} |" for i in range(40))


def test_structure_keeps_small_table_whole() -> None:
    small = "| a | b |\n|---|---|\n| 1 | 2 |"
    doc = doc_of(
        blocks=[Block("heading", "Ports", level=1), Block("paragraph", "The table lists ports."), Block("table", small)]
    )
    chunks = StructureChunker(max_chars=500, min_chars=0).chunk(doc)
    assert len(chunks) == 1
    assert small in chunks[0].text and "lists ports" in chunks[0].text


def test_structure_splits_large_table_repeating_header() -> None:
    doc = doc_of(blocks=[Block("heading", "Ports", level=1), Block("table", TABLE, page=7)])
    chunks = StructureChunker(max_chars=250, min_chars=0).chunk(doc)
    assert len(chunks) > 1
    rows_seen: list[str] = []
    for c in chunks:
        assert len(c.text) <= 250
        lines = c.text.splitlines()
        assert lines[:3] == ["Ports", "| port | service |", "|---|---|"]
        rows_seen += lines[3:]
        assert c.metadata["page_start"] == c.metadata["page_end"] == 7
    assert rows_seen == TABLE.splitlines()[2:]  # every row exactly once, in order


def test_structure_is_deterministic() -> None:
    a = StructureChunker(max_chars=300).chunk(manual())
    b = StructureChunker(max_chars=300).chunk(manual())
    assert [(c.text, c.metadata) for c in a] == [(c.text, c.metadata) for c in b]


# --- semantic ----------------------------------------------------------------


class HashingEmbedder(Embedder):
    """Bag-of-words hashed into 256 dims: texts sharing words get similar vectors."""

    name = "hashing"
    dim = 256

    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1.0, norms)


CATS = [
    "Cats purr softly when cats feel calm.",
    "Cats chase mice around the barn.",
    "Cats sleep most of the day in sunny spots.",
    "Cats groom their fur with rough tongues.",
]
ROCKETS = [
    "Rockets burn liquid fuel in large engines.",
    "Rockets need thrust to escape orbit gravity.",
    "Rockets carry satellites into orbit.",
    "Rockets stage engines to shed weight.",
]


def test_semantic_cuts_at_topic_shift() -> None:
    text = " ".join(CATS + ROCKETS)
    doc = doc_of(text)
    emb = HashingEmbedder()
    chunker = SemanticChunker(threshold_percentile=90, max_chars=1000, min_chars=0, buffer_size=0)
    chunker.embedder = emb  # injected the way the runtime does it
    chunks = chunker.chunk(doc)
    assert_well_formed(chunks, doc, "semantic")
    assert emb.calls == 1  # all sentences embedded in one batch
    assert [c.text for c in chunks] == [" ".join(CATS), " ".join(ROCKETS)]


def test_semantic_respects_max_and_min() -> None:
    text = " ".join((CATS + ROCKETS) * 3)
    doc = doc_of(text)
    chunks = SemanticChunker(embedder=HashingEmbedder(), max_chars=200, min_chars=80).chunk(doc)
    assert_well_formed(chunks, doc, "semantic")
    assert all(len(c.text) <= 200 for c in chunks)
    # A chunk below min_chars survives only where merging it would break max_chars.
    for a, b in zip(chunks, chunks[1:]):
        if len(a.text) < 80 or (b is chunks[-1] and len(b.text) < 80):
            assert b.metadata["char_end"] - a.metadata["char_start"] > 200


def test_semantic_splits_single_oversized_sentence() -> None:
    long_sentence = " ".join(["verylongword"] * 60) + "."
    doc = doc_of(long_sentence)
    chunks = SemanticChunker(embedder=HashingEmbedder(), max_chars=200).chunk(doc)
    assert len(chunks) > 1 and all(len(c.text) <= 200 for c in chunks)


def test_semantic_is_deterministic() -> None:
    text = " ".join((CATS + ROCKETS) * 2)

    def run() -> list[tuple[str, dict]]:
        chunker = SemanticChunker(embedder=HashingEmbedder(), max_chars=300)
        return [(c.text, c.metadata) for c in chunker.chunk(doc_of(text))]

    assert run() == run()


def test_semantic_without_embedder_raises_clear_error() -> None:
    with pytest.raises(RuntimeError, match="embedder"):
        SemanticChunker().chunk(doc_of("One sentence. Another one."))


# --- registry ----------------------------------------------------------------


def test_chunkers_are_registered() -> None:
    assert {"fixed", "recursive", "structure", "semantic"} <= set(registry.available("chunker"))
    chunker = registry.create("chunker", "recursive", chunk_size=100, chunk_overlap=10)
    assert isinstance(chunker, RecursiveChunker)
