"""Chunk enrichers: add metadata (and optionally searchable text) to chunks.

Enrichment runs after chunking and before embedding, so anything written into
``chunk.text`` here is embedded and BM25-indexed, while ``chunk.metadata`` is
stored alongside for filtering, display and the inspection UI.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .interfaces import Enricher, LLMClient
from .registry import register
from .retry import with_retries
from .types import Chunk

log = logging.getLogger("ragline.enrich")

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_\-]*[A-Za-z0-9]")
_STOPWORDS = frozenset(
    """
a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had
has have having he her here hers herself him himself his how however i if in into is it its itself
just let may me might more most must my myself no nor not now of off on once only or other our ours
ourselves out over own per same shall she should so some such than that the their theirs them
themselves then there these they this those through to too under until up upon us use used using
very via was we were what when where which while who whom why will with within without would yet
you your yours yourself yourselves one two etc see new
""".split()
)


@register("enricher", "keywords")
class KeywordEnricher(Enricher):
    """Attach the ``top_k`` most frequent non-stopword terms as ``metadata["keywords"]``.

    Why: a free, offline, deterministic signal. Keywords make chunks easier to
    scan in the inspection UI and can drive facet-style metadata filters
    (``{"keywords": "kubernetes"}`` matches list membership).

    Trade-off: it is plain term frequency within the chunk, not TF-IDF. IDF
    would need corpus statistics, and the chunks passed to one ``enrich``
    call are an arbitrary runtime batch - scoring against the batch would make
    a chunk's keywords depend on its neighbours and break the "same input ->
    same output" guarantee incremental indexing relies on. Ties are broken by
    first occurrence, so output is stable.
    """

    def __init__(self, top_k: int = 8) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self.top_k = top_k

    def enrich(self, chunks: list[Chunk]) -> list[Chunk]:
        for chunk in chunks:
            chunk.metadata["keywords"] = self.keywords(chunk.text)
        return chunks

    def keywords(self, text: str) -> list[str]:
        counts: Counter[str] = Counter()
        first_seen: dict[str, int] = {}
        for i, m in enumerate(_WORD.finditer(text)):
            word = m.group(0).lower()
            if len(word) < 3 or word in _STOPWORDS:
                continue
            counts[word] += 1
            first_seen.setdefault(word, i)
        ranked = sorted(counts, key=lambda w: (-counts[w], first_seen[w]))
        return ranked[: self.top_k]


_SYSTEM = (
    "You annotate passages from a document collection to improve search. "
    "Reply with a single JSON object and nothing else."
)


@register("enricher", "llm")
class LLMEnricher(Enricher):
    """Ask an LLM for a one-sentence summary and the questions each chunk answers.

    Why: users ask questions, documents state facts, and the two are often
    phrased very differently. Storing the questions a chunk answers (the
    doc2query / "hypothetical questions" idea) bridges that vocabulary gap;
    with ``append_to_text=True`` the questions are appended to the chunk text
    so they are embedded and BM25-indexed too. The summary is useful for
    display and for compact context in generation.

    Trade-offs: one LLM call per chunk at index time, which dominates ingest
    cost and latency (tracked in ``self.usage``). Generated questions can be
    wrong or generic, and appending them dilutes the chunk's own embedding a
    little. Output depends on the model, so pin the model in config: the
    enricher config is part of the index fingerprint, but provider-side model
    changes are not.

    The ``LLMClient`` is injected by the runtime as ``self.llm`` because
    enrichers are built from config before clients are created.
    """

    def __init__(
        self,
        llm: LLMClient | None = None,
        summary: bool = True,
        questions: int = 3,
        max_chars: int = 4000,
        append_to_text: bool = False,
        concurrency: int = 4,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
    ) -> None:
        if questions < 0:
            raise ValueError("questions must be >= 0")
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self.llm = llm
        self.summary = summary
        self.questions = questions
        self.max_chars = max_chars
        self.append_to_text = append_to_text
        self.concurrency, self.max_retries, self.retry_backoff = max(concurrency, 1), max_retries, retry_backoff
        self.usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def enrich(self, chunks: list[Chunk]) -> list[Chunk]:
        if not self.summary and self.questions == 0:
            return chunks
        if self.llm is None:
            raise RuntimeError(
                "LLMEnricher needs an LLM client: the runtime sets `enricher.llm` "
                "before enriching; when using it directly pass LLMEnricher(llm=...)."
            )
        llm = self.llm

        def call(chunk: Chunk) -> Any:
            try:
                return with_retries(
                    lambda: llm.complete(_SYSTEM, self._prompt(chunk.text), max_tokens=400),
                    self.max_retries,
                    self.retry_backoff,
                    f"enrich {chunk.chunk_id}",
                )
            except Exception as e:  # noqa: BLE001 - enrichment is optional; never fail the ingest for it
                log.error("enrichment failed for %s: %s", chunk.chunk_id, e)
                return e

        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            responses = list(pool.map(call, chunks))
        for chunk, resp in zip(chunks, responses):
            if isinstance(resp, Exception):
                chunk.metadata["enrich_error"] = f"{type(resp).__name__}: {resp}"[:300]
                continue
            self.usage["input_tokens"] += resp.input_tokens
            self.usage["output_tokens"] += resp.output_tokens
            self.usage["calls"] += 1
            summary, questions = parse_enrichment(resp.text)
            if self.summary:
                chunk.metadata["summary"] = summary
            if self.questions:
                questions = questions[: self.questions]
                chunk.metadata["questions"] = questions
                if self.append_to_text and questions:
                    chunk.text = chunk.text.rstrip() + "\n\n" + "\n".join(questions)
        return chunks

    def _prompt(self, text: str) -> str:
        fields: list[str] = []
        if self.summary:
            fields.append('"summary": one sentence stating what the passage is about')
        if self.questions:
            fields.append(
                f'"questions": a list of {self.questions} distinct questions a user might '
                "ask that this passage answers, each answerable from the passage alone"
            )
        passage = text[: self.max_chars]
        return "Return a JSON object with these keys:\n- " + "\n- ".join(fields) + f"\n\nPassage:\n<<<\n{passage}\n>>>"


def parse_enrichment(text: str) -> tuple[str, list[str]]:
    """Extract ``(summary, questions)`` from a model reply, tolerating sloppy output.

    Tries strict JSON first (also inside a ```json fence or surrounded by
    prose); if that fails, falls back to line parsing: a ``summary:`` line,
    and any line ending in "?" (bullets and numbering stripped) as a question.
    Missing parts come back empty rather than raising - one bad reply should
    not abort an ingest of thousands of chunks.
    """
    data = _first_json_object(text)
    if data is not None:
        summary = data.get("summary", "")
        raw_q = data.get("questions", [])
        if isinstance(raw_q, str):
            raw_q = [raw_q]
        parsed = [str(q).strip() for q in raw_q if str(q).strip()] if isinstance(raw_q, list) else []
        return (summary.strip() if isinstance(summary, str) else ""), parsed

    summary = ""
    questions: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip().strip('"')
        if not line:
            continue
        low = line.lower()
        if low.startswith("summary:") and not summary:
            summary = line.split(":", 1)[1].strip()
        elif line.endswith("?"):
            questions.append(re.sub(r"^(?:q\d*|question\s*\d*)\s*[:.]\s*", "", line, flags=re.I))
    return summary, questions


def _first_json_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None
