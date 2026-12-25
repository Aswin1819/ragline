"""Cleaner tests."""

from __future__ import annotations

from ragline.cleaning import DedupCleaner, NormalizeCleaner
from ragline.registry import create
from ragline.types import Block, ParsedDocument


def doc(doc_id: str, *blocks: Block) -> ParsedDocument:
    return ParsedDocument(doc_id=doc_id, uri=f"mem://{doc_id}", text="", blocks=list(blocks), metadata={"source": "t"})


# --- normalize -------------------------------------------------------------------------
def test_normalize_text_fixes() -> None:
    d = doc(
        "a",
        Block("heading", "  The \ufb01rst   section ", level=1),
        Block("paragraph", "We need more infor-\nmation about the\n  Jean-\nPaul case."),
        Block("paragraph", "   \n "),
        Block("table", "| a  |  b |\n| --- | --- |\n|  1 | 2 |"),
        Block("code", "def f():\n    return 1   \n"),
    )
    (out,) = NormalizeCleaner().process([d])

    assert [b.type for b in out.blocks] == ["heading", "paragraph", "table", "code"]
    assert out.blocks[0].text == "The first section"  # NFKC folds the ligature
    assert out.blocks[1].text == "We need more information about the Jean- Paul case."
    assert out.blocks[2].text == "| a | b |\n| --- | --- |\n| 1 | 2 |"  # rows kept
    assert out.blocks[3].text == "def f():\n    return 1"  # indentation kept
    assert out.text == "\n\n".join(b.text for b in out.blocks)
    assert out.metadata == {"source": "t"}
    assert d.blocks[0].text == "  The \ufb01rst   section "  # input not mutated


def test_normalize_drops_short_docs() -> None:
    docs = [doc("short", Block("paragraph", "tiny")), doc("long", Block("paragraph", "x" * 30))]
    assert [d.doc_id for d in create("cleaner", "normalize", min_chars=20).process(docs)] == ["long"]


def test_normalize_strips_running_headers_and_footers() -> None:
    blocks = []
    bodies = ["Revenue grew.", "Costs fell.", "Hiring paused.", "Outlook is stable."]
    for page, body in enumerate(bodies, start=1):
        blocks.append(Block("paragraph", f"ACME Corp - Annual Report\n{body}", page=page))
        blocks.append(Block("paragraph", f"Page {page} of 4", page=page))
    blocks.append(Block("table", "| ACME Corp - Annual Report |\n| --- |", page=1))  # tables untouched
    (out,) = NormalizeCleaner().process([doc("pdf", *blocks)])

    assert "Page 1 of 4" not in out.text and "Page 3 of 4" not in out.text
    assert out.blocks[0].text == "Revenue grew."
    assert len([b for b in out.blocks if b.type == "paragraph"]) == 4
    assert out.blocks[-1].type == "table" and "ACME" in out.blocks[-1].text


def test_normalize_keeps_repeats_on_short_documents() -> None:
    blocks = [Block("paragraph", "Shared line here.", page=p) for p in (1, 2)]
    (out,) = NormalizeCleaner(min_chars=0).process([doc("two-pages", *blocks)])
    assert len(out.blocks) == 2


# --- dedup -----------------------------------------------------------------------------
BASE = (
    "Retrieval augmented generation combines a search index with a language model so that answers "
    "are grounded in source documents and can cite the passages they rely on for every claim made. "
    "Chunking, embedding, hybrid retrieval and reranking all influence the final answer quality."
)


def test_dedup_exact_and_near() -> None:
    docs = [
        doc("orig", Block("paragraph", BASE)),
        doc("exact", Block("paragraph", "  " + BASE.upper().replace(" ", "   "))),  # case/space only
        doc("near", Block("paragraph", BASE.replace("answer quality.", "answer quality!"))),
        doc(
            "different",
            Block(
                "paragraph",
                "A completely unrelated document about the migration "
                "patterns of arctic terns and their remarkable endurance.",
            ),
        ),
        doc("tiny", Block("paragraph", "short text")),
        doc("tiny-dup", Block("paragraph", "Short   text")),
    ]
    cleaner = create("cleaner", "dedup")
    kept = cleaner.process(docs)

    assert [d.doc_id for d in kept] == ["orig", "different", "tiny"]
    assert cleaner.last_stats["exact"] == 2 and cleaner.last_stats["near"] == 1
    assert cleaner.last_stats["dropped"] == {"exact": "orig", "near": "orig", "tiny-dup": "tiny"}


def test_dedup_state_spans_batches_but_not_self() -> None:
    cleaner = DedupCleaner()
    assert len(cleaner.process([doc("a", Block("paragraph", BASE))])) == 1
    # a second batch: a copy under a new id is dropped, the same id re-seen is kept
    kept = cleaner.process([doc("b", Block("paragraph", BASE)), doc("a", Block("paragraph", BASE))])
    assert [d.doc_id for d in kept] == ["a"]
    cleaner.reset()
    assert len(cleaner.process([doc("b", Block("paragraph", BASE))])) == 1


def test_minhash_estimates_jaccard() -> None:
    cleaner = DedupCleaner(num_perm=128)
    words = [f"w{i}" for i in range(400)]
    a = cleaner.signature(" ".join(words))
    b = cleaner.signature(" ".join(words[:200] + [f"x{i}" for i in range(200)]))
    # true 5-shingle Jaccard: 196 shared / (396 + 396 - 196) ~= 0.33
    est = float((a == b).mean())
    assert 0.2 < est < 0.47
    assert cleaner.signature("too few words") is None
