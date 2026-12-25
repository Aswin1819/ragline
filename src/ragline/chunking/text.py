"""Text-splitting primitives shared by the chunkers.

Every helper here works on *spans* - ``(start, end)`` character offsets into
the original string - rather than on copied substrings. That gives two things
for free:

* exact ``char_start`` / ``char_end`` metadata for every chunk (useful for
  highlighting a citation in the source document), and
* a guarantee that chunk text is always a verbatim slice of the input, so
  splitting never silently rewrites whitespace or drops characters.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Sequence

Span = tuple[int, int]

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


def trim_span(text: str, start: int, end: int) -> Span:
    """Shrink ``(start, end)`` so the slice has no leading/trailing whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def sliding_windows(start: int, end: int, size: int, overlap: int) -> list[Span]:
    """Fixed windows of ``size`` over ``[start, end)``, each overlapping the previous by ``overlap``."""
    if end <= start:
        return []
    step = size - overlap
    out: list[Span] = []
    pos = start
    while True:
        stop = min(pos + size, end)
        out.append((pos, stop))
        if stop >= end:
            return out
        pos += step


def recursive_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int = 0,
    separators: Sequence[str] = DEFAULT_SEPARATORS,
) -> list[Span]:
    """LangChain-style recursive character splitting, returned as trimmed spans.

    Try the coarsest separator first (paragraphs), and only fall back to finer
    ones (lines, sentences, words) for pieces that are still too large. Small
    adjacent pieces are then greedily merged back up to ``chunk_size`` with up
    to ``chunk_overlap`` characters carried over between neighbours.

    The separator stays attached to the end of the piece it terminates
    ("First sentence. " | "Second..."), so concatenating pieces reproduces
    the original text exactly. The empty separator ``""`` means "cut anywhere"
    and is the only way a word gets split; omit it from ``separators`` to
    allow oversized pieces instead of mid-word cuts.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")
    raw = _split(text, 0, len(text), list(separators), chunk_size, chunk_overlap)
    out: list[Span] = []
    for s, e in raw:
        s, e = trim_span(text, s, e)
        if e > s:
            out.append((s, e))
    return out


def _split(text: str, start: int, end: int, separators: list[str], size: int, overlap: int) -> list[Span]:
    sep, finer = _pick_separator(text, start, end, separators)
    if sep == "":
        return sliding_windows(start, end, size, overlap)

    out: list[Span] = []
    small: list[Span] = []
    for s, e in _split_keep_separator(text, start, end, sep):
        if e - s <= size:
            small.append((s, e))
            continue
        if small:
            out.extend(_merge(small, size, overlap))
            small = []
        # Too big even on its own: recurse with finer separators, or keep it
        # whole when the caller ruled out finer (e.g. mid-word) cuts.
        out.extend(_split(text, s, e, finer, size, overlap) if finer else [(s, e)])
    if small:
        out.extend(_merge(small, size, overlap))
    return out


def _pick_separator(text: str, start: int, end: int, separators: list[str]) -> tuple[str, list[str]]:
    for i, sep in enumerate(separators):
        if sep == "" or text.find(sep, start, end) != -1:
            return sep, separators[i + 1 :]
    # None of the separators occur and "" was not offered: the span is atomic.
    return separators[-1] if separators else "", []


def _split_keep_separator(text: str, start: int, end: int, sep: str) -> list[Span]:
    pieces: list[Span] = []
    pos = start
    while True:
        hit = text.find(sep, pos, end)
        if hit == -1:
            break
        cut = hit + len(sep)
        pieces.append((pos, cut))
        pos = cut
    if pos < end:
        pieces.append((pos, end))
    return pieces


def _merge(pieces: list[Span], size: int, overlap: int) -> list[Span]:
    """Greedily pack adjacent pieces into spans of at most ``size`` chars.

    When a span is emitted, pieces are dropped from its front until what
    remains fits in ``overlap`` - that tail becomes the start of the next span.
    Pieces are contiguous, so a span's length is simply ``last.end - first.start``.
    """
    out: list[Span] = []
    window: deque[Span] = deque()
    for s, e in pieces:
        if window and (e - window[0][0]) > size:
            out.append((window[0][0], window[-1][1]))
            while window and ((window[-1][1] - window[0][0]) > overlap or (e - window[0][0]) > size):
                window.popleft()
        window.append((s, e))
    if window:
        out.append((window[0][0], window[-1][1]))
    return out


# --- sentences ---------------------------------------------------------------

# Abbreviations whose trailing period does not end a sentence.
_ABBREVIATIONS = frozenset("e.g i.e etc vs mr mrs ms dr prof sr jr st no fig figs eq approx cf al inc ltd co".split())
# A sentence ends at terminal punctuation (plus closing quotes/brackets)
# followed by whitespace, or at a line break. Line breaks are hard boundaries
# because in real documents they separate list items, headings and table rows.
_BOUNDARY = re.compile(r"([.!?]+[\"'\u201d\u2019)\]]*)\s+|\n\s*")


def split_sentences(text: str) -> list[Span]:
    """Split ``text`` into sentence spans with a small, dependency-free heuristic.

    Good enough for chunk boundaries (where an occasional wrong split costs
    little) without pulling in nltk/spaCy. It avoids splitting after common
    abbreviations ("e.g.", "Dr.") and before a lowercase continuation.
    """
    spans: list[Span] = []
    cursor = 0
    for m in _BOUNDARY.finditer(text):
        punct = m.group(1)
        if punct:
            if _is_false_stop(text, m.start(), m.end(), punct):
                continue
            stop = m.start() + len(punct)
        else:
            stop = m.start()
        s, e = trim_span(text, cursor, stop)
        if e > s:
            spans.append((s, e))
        cursor = m.end()
    s, e = trim_span(text, cursor, len(text))
    if e > s:
        spans.append((s, e))
    return spans


def _is_false_stop(text: str, punct_start: int, next_start: int, punct: str) -> bool:
    if punct.startswith("."):
        word_start = punct_start
        while word_start > 0 and (text[word_start - 1].isalnum() or text[word_start - 1] == "."):
            word_start -= 1
        word = text[word_start:punct_start].lower()
        if word in _ABBREVIATIONS or (len(word) == 1 and word.isalpha()):
            return True  # "e.g.", "Dr.", initials like "J."
    return next_start < len(text) and text[next_start].islower()
