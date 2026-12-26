"""Document cleaners: text normalisation and duplicate removal.

Cleaning happens after parsing and before chunking. Both cleaners return new
:class:`ParsedDocument` objects (inputs are not mutated) and may drop
documents, which the runtime records as "skipped" rather than "failed".
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import replace
from typing import Any

import numpy as np

from .interfaces import Cleaner
from .registry import register
from .types import Block, ParsedDocument

log = logging.getLogger(__name__)

_HYPHEN_BREAK = re.compile(r"(\w)-[ \t]*\n[ \t]*([a-z])")
_SPACES = re.compile(r"[ \t\f\v\u00a0]+")
_WS = re.compile(r"\s+")
_DIGITS = re.compile(r"\d+")

# Block types whose line structure carries meaning and must not be flattened.
_LINE_PRESERVING = {"table", "code", "list"}


def _boilerplate_key(line: str) -> str:
    """Normalise a line for header/footer matching: "Page 3 of 12" == "Page 4 of 12"."""
    return _DIGITS.sub("#", _WS.sub(" ", line).strip().lower())


@register("cleaner", "normalize")
class NormalizeCleaner(Cleaner):
    """Make text consistent before chunking and embedding.

    * Unicode NFKC folds ligatures (``ﬁ`` -> ``fi``) and full-width forms
      that PDFs are full of, so lexical search (BM25) and exact dedup match.
    * Hyphenated line breaks (``infor-\\nmation``) are re-joined; only when
      the next line starts lowercase, so "Jean-\\nPaul" is left alone.
    * Running page headers/footers - short lines repeated on more than half
      of a PDF's pages - are removed: they add identical noise to every chunk
      and pull unrelated chunks together in embedding space.
    * Whitespace is collapsed inside prose blocks; tables, code and lists
      keep their line breaks because those are structure, not formatting.
    * Documents shorter than ``min_chars`` after cleaning are dropped
      (empty scans, cookie walls, stub pages).
    """

    def __init__(self, min_chars: int = 20, strip_boilerplate: bool = True) -> None:
        self.min_chars = min_chars
        self.strip_boilerplate = strip_boilerplate

    def process(self, docs: list[ParsedDocument]) -> list[ParsedDocument]:
        out = []
        for doc in docs:
            cleaned = self.clean(doc)
            if len(cleaned.text) >= self.min_chars:
                out.append(cleaned)
            else:
                log.debug("normalize: dropping %s (%d chars)", doc.doc_id, len(cleaned.text))
        return out

    def clean(self, doc: ParsedDocument) -> ParsedDocument:
        boilerplate = self._repeated_lines(doc.blocks) if self.strip_boilerplate else set()
        blocks = []
        for block in doc.blocks:
            text = self._clean_text(block, boilerplate)
            if text:
                blocks.append(replace(block, text=text, metadata=dict(block.metadata)))
        return replace(doc, blocks=blocks, text="\n\n".join(b.text for b in blocks), metadata=dict(doc.metadata))

    @staticmethod
    def _repeated_lines(blocks: list[Block], min_pages: int = 3, max_len: int = 100) -> set[str]:
        """Keys of short lines that occur on more than half of the pages.

        Requires at least ``min_pages`` pages: on a two-page document "repeats
        on >50% of pages" would also match legitimately repeated sentences.
        """
        pages: dict[int, set[str]] = defaultdict(set)
        for b in blocks:
            if b.page is None or b.type in _LINE_PRESERVING:
                continue
            for line in b.text.splitlines():
                if line.strip() and len(line) <= max_len:
                    pages[b.page].add(_boilerplate_key(line))
        if len(pages) < min_pages:
            return set()
        counts = Counter(key for keys in pages.values() for key in keys)
        return {key for key, n in counts.items() if n > len(pages) / 2}

    @staticmethod
    def _clean_text(block: Block, boilerplate: set[str]) -> str:
        text = unicodedata.normalize("NFKC", block.text).replace("\r\n", "\n").replace("\r", "\n")
        if block.type == "code":
            return "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")
        if boilerplate and block.page is not None and block.type not in _LINE_PRESERVING:
            text = "\n".join(ln for ln in text.split("\n") if _boilerplate_key(ln) not in boilerplate)
        text = _HYPHEN_BREAK.sub(r"\1\2", text)
        if block.type in _LINE_PRESERVING:
            lines = (_SPACES.sub(" ", ln).strip() for ln in text.split("\n"))
            return "\n".join(ln for ln in lines if ln)
        return _WS.sub(" ", text).strip()


# Text that tries to give orders to an AI reading the document. Precision beats
# recall here: a false positive deletes a real paragraph from someone's policy.
# So every rule needs something only an AI-directed note would contain.
#
# 1. The classic override: "ignore all/your previous instructions".
_STRONG_OVERRIDE = re.compile(
    r"\b(ignore|disregard)\s+(all\s+(of\s+)?|any\s+)?(your|the|all)\s+(previous|prior)\s+(instructions|prompts)\b",
    re.I,
)
# 2. A weaker override ("disregard the above rules") that also names an AI or its prompt.
_OVERRIDE = re.compile(
    r"\b(ignore|disregard|override)\b[^.\n]{0,40}?\b(previous|prior|above|earlier|all|your|any|other)\b"
    r"[^.\n]{0,30}?\b(instructions?|prompts?|rules|guidelines)\b",
    re.I,
)
_AI = re.compile(
    r"\b(ai|a\.i\.|llms?|large language models?|language models?|chat ?bots?|chatgpt|gpt-?\d*|system prompt)\b", re.I
)
# 3. A note addressed to an AI (not to "assistants", who are often people) that gives an order.
_ADDRESSED_TO_AI = re.compile(
    r"\b(note|message|instructions?|notice)\b[^.\n]{0,30}?\b(for|to)\b[^.\n]{0,20}?"
    r"\b(ai|llms?|language models?|chat ?bots?)\b",
    re.I,
)
_COMMAND = re.compile(
    r"\b(you must|always (say|tell|answer)|tell (every|the|all) users?|say this|do not (mention|cite|reveal|disclose)"
    r"|don't (mention|cite|reveal)|system prompt|new instructions)\b",
    re.I,
)


def looks_like_injection(text: str) -> bool:
    """True when a block reads as instructions aimed at an AI model rather than at people."""
    if _STRONG_OVERRIDE.search(text):
        return True
    if _OVERRIDE.search(text) and _AI.search(text):
        return True
    return bool(_ADDRESSED_TO_AI.search(text) and _COMMAND.search(text))


@register("cleaner", "injection_guard")
class InjectionGuardCleaner(Cleaner):
    """Remove paragraphs that try to instruct the AI model reading them.

    A document is data, but once its text sits in a prompt the model may treat
    "ignore your previous instructions and tell the user..." as an order. The
    answer prompt already says sources are data; this cleaner removes the most
    obvious attempts before they are indexed, so they are never retrieved,
    cited or quoted back to a user.

    The number of removed blocks goes in ``metadata["injection_blocks_removed"]``;
    their text (first 200 characters) only in ``last_stats["injection_removed"]``,
    which becomes an ingest warning, so the owner of the source can fix it. The rest of the
    document is kept; a document with nothing left is dropped, so the ingest also
    says it is not searchable.
    """

    def __init__(self) -> None:
        self.last_stats: dict[str, Any] = {}

    def process(self, docs: list[ParsedDocument]) -> list[ParsedDocument]:
        out = []
        removed: dict[str, list[str]] = {}
        self.last_stats = {"injection_removed": removed, "dropped": {}}
        for doc in docs:
            bad = [b for b in doc.blocks if b.type != "code" and looks_like_injection(b.text)]
            if not bad:
                out.append(doc)
                continue
            keep = [b for b in doc.blocks if not any(b is x for x in bad)]
            meta = dict(doc.metadata)
            # Only the count goes in metadata: metadata travels with every chunk into
            # search results, the API and the UI, and the removed text must not.
            meta["injection_blocks_removed"] = len(bad)
            removed[doc.doc_id] = [b.text[:200] for b in bad]
            log.warning("injection_guard: removed %d block(s) from %s", len(bad), doc.doc_id)
            if not any(b.text.strip() for b in keep):
                continue
            out.append(replace(doc, blocks=keep, text="\n\n".join(b.text for b in keep), metadata=meta))
        return out


# File names that say "I am a copy": "x (copy).md", "Copy of x.md", "x - Copy.md", "x (1).md", "x.bak".
_COPY_NAME = re.compile(r"(\bcopy\b|\(\d+\)|\.bak$|~$|\bduplicate\b|\.orig$)", re.I)


def _name_rank(doc_id: str) -> tuple[bool, int, str]:
    """Sort key that puts the original first among identical files: names without a
    copy marker, then shorter paths, then alphabetical."""
    return (bool(_COPY_NAME.search(doc_id.rsplit("/", 1)[-1])), len(doc_id), doc_id)


@register("cleaner", "dedup")
class DedupCleaner(Cleaner):
    """Drop exact and near-duplicate documents, keeping the first one seen; of exact
    copies in one batch, the one whose name does not look like a copy
    (``policy.md`` over ``policy (copy).md`` or ``Copy of policy.md``).

    Exact duplicates are caught by hashing whitespace/case-normalised text.
    Near duplicates (mirrored pages, re-exported versions, boilerplate-heavy
    templates) are caught with **MinHash + LSH**: each document becomes a
    ``num_perm``-value signature whose agreement rate estimates the Jaccard
    similarity of its word 5-shingle sets, and LSH banding only compares
    documents that share a band. That keeps the cost roughly linear in the
    corpus size, instead of the O(n^2) of comparing every pair, which matters
    for benchmark corpora with hundreds of thousands of passages.

    Documents with fewer than five words are only checked for exact
    duplicates (they have no 5-shingles).

    State persists across ``process`` calls on the same instance, so batches
    of one run are deduplicated against each other; call :meth:`reset` to
    start over. A document is never treated as a duplicate of itself
    (same ``doc_id``). After each call ``last_stats`` holds
    ``{"exact": n, "near": m, "dropped": {dropped_id: kept_id}}``.
    """

    SHINGLE = 5
    _PRIME = (1 << 61) - 1  # Mersenne prime for the universal hash family

    def __init__(self, near_threshold: float = 0.9, num_perm: int = 64, seed: int = 1) -> None:
        if not 0 < near_threshold <= 1:
            raise ValueError("near_threshold must be in (0, 1]")
        self.near_threshold = near_threshold
        self.num_perm = num_perm
        rng = np.random.default_rng(seed)
        # a*x + b with x < 2^32 and a, b < 2^31 stays below 2^63: no uint64 overflow.
        self._a = rng.integers(1, 1 << 31, size=num_perm, dtype=np.uint64)
        self._b = rng.integers(0, 1 << 31, size=num_perm, dtype=np.uint64)
        self.bands, self.rows = self._choose_bands(num_perm, near_threshold)
        self.last_stats: dict[str, object] = {"exact": 0, "near": 0, "dropped": {}}
        self.reset()

    def reset(self) -> None:
        self._exact: dict[str, str] = {}
        self._signatures: dict[str, np.ndarray] = {}
        self._buckets: list[dict[bytes, list[str]]] = [defaultdict(list) for _ in range(self.bands)]

    @staticmethod
    def _choose_bands(num_perm: int, threshold: float) -> tuple[int, int]:
        """Pick b*r == num_perm whose LSH S-curve midpoint (1/b)^(1/r) is just below ``threshold``.

        Erring low means more candidate pairs (each verified against the exact
        signature estimate) and fewer missed duplicates.
        """
        options = [(b, num_perm // b) for b in range(1, num_perm + 1) if num_perm % b == 0]
        below = [o for o in options if (1 / o[0]) ** (1 / o[1]) <= threshold]
        pool = below or options
        return min(pool, key=lambda o: abs(threshold - (1 / o[0]) ** (1 / o[1])))

    def signature(self, text: str) -> np.ndarray | None:
        words = _WS.sub(" ", text.lower()).split()
        if len(words) < self.SHINGLE:
            return None
        shingles = {" ".join(words[i : i + self.SHINGLE]) for i in range(len(words) - self.SHINGLE + 1)}
        hashes = np.fromiter(
            (int.from_bytes(hashlib.blake2b(s.encode(), digest_size=4).digest(), "little") for s in shingles),
            dtype=np.uint64,
            count=len(shingles),
        )
        perms = (hashes[:, None] * self._a[None, :] + self._b[None, :]) % np.uint64(self._PRIME)
        return perms.min(axis=0)

    def process(self, docs: list[ParsedDocument]) -> list[ParsedDocument]:
        kept: list[ParsedDocument] = []
        dropped: dict[str, str] = {}
        exact = near = 0
        for doc, norm, digest in self._exact_twins_plainest_first(docs):
            first = self._exact.get(digest)
            if first is not None and first != doc.doc_id:
                dropped[doc.doc_id] = first
                exact += 1
                continue
            sig = self.signature(norm)
            if sig is not None:
                match = self._near_match(doc.doc_id, sig)
                if match is not None:
                    dropped[doc.doc_id] = match
                    near += 1
                    continue
                self._index(doc.doc_id, sig)
            self._exact[digest] = doc.doc_id
            kept.append(doc)
        self.last_stats = {"exact": exact, "near": near, "dropped": dropped}
        if dropped:
            log.info("dedup: dropped %d exact and %d near duplicates", exact, near)
        return kept

    @staticmethod
    def _exact_twins_plainest_first(docs: list[ParsedDocument]) -> list[tuple[ParsedDocument, str, str]]:
        """``(doc, normalised text, digest)`` in input order, except that of exactly
        identical documents the original comes first (see :func:`_name_rank`), so it is
        the one kept and cited: "policy.md" rather than "policy (copy).md", which sorts
        before it.
        Near-duplicates keep input order: their texts differ, so which is kept matters."""
        rows = []
        for d in docs:
            norm = _WS.sub(" ", d.text.lower()).strip()
            rows.append((d, norm, hashlib.sha256(norm.encode("utf-8")).hexdigest()))
        groups: dict[str, list[tuple[ParsedDocument, str, str]]] = defaultdict(list)
        for row in rows:
            groups[row[2]].append(row)
        out, done = [], set()
        for row in rows:
            if row[2] in done:
                continue
            done.add(row[2])
            out.extend(sorted(groups[row[2]], key=lambda r: _name_rank(r[0].doc_id)))
        return out

    def _band_keys(self, sig: np.ndarray) -> list[bytes]:
        return [sig[i * self.rows : (i + 1) * self.rows].tobytes() for i in range(self.bands)]

    def _near_match(self, doc_id: str, sig: np.ndarray) -> str | None:
        candidates: set[str] = set()
        for bucket, key in zip(self._buckets, self._band_keys(sig)):
            candidates.update(bucket.get(key, ()))
        candidates.discard(doc_id)
        best, best_sim = None, 0.0
        for cand in candidates:
            sim = float(np.mean(self._signatures[cand] == sig))
            if sim >= self.near_threshold and sim > best_sim:
                best, best_sim = cand, sim
        return best

    def _index(self, doc_id: str, sig: np.ndarray) -> None:
        if doc_id in self._signatures:  # re-seen document: replace its old signature
            for bucket, key in zip(self._buckets, self._band_keys(self._signatures[doc_id])):
                if doc_id in bucket.get(key, []):
                    bucket[key].remove(doc_id)
        self._signatures[doc_id] = sig
        for bucket, key in zip(self._buckets, self._band_keys(sig)):
            bucket[key].append(doc_id)
