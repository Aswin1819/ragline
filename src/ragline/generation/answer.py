"""Grounded answer generation with citations and abstention.

Two abstention gates, cheapest first:

1. **Retrieval gate** - if the best context scores below ``min_score`` we
   abstain *without* calling the LLM (saves cost, and a weak top hit is the
   strongest predictor of a hallucinated answer).
2. **Model gate** - the prompt tells the model to reply exactly
   ``I don't know`` when the contexts do not support an answer; we detect it.

Citations are ``[n]`` markers that index into the numbered contexts. Markers
that point outside the context list are dropped and counted in
``usage["invalid_citations"]`` - a cheap hallucination signal.
"""

from __future__ import annotations

import re

from ..interfaces import LLMClient
from ..types import Answer, Citation, ScoredChunk

SYSTEM_PROMPT = """You answer questions using ONLY the numbered sources provided.
Rules:
- Every sentence that states a fact must end with one or more citations like [1] or [2][3], \
referring to the source numbers.
- If the sources do not contain enough information to answer, reply exactly: I don't know \
based on the provided sources.
- Do not use outside knowledge. Be concise (at most 5 sentences)."""

ABSTAIN_RE = re.compile(r"\bI don'?t know\b", re.I)
CITE_RE = re.compile(r"\[(\d+)\]")


def build_prompt(question: str, contexts: list[ScoredChunk], max_chars_per_context: int = 2000) -> str:
    parts = ["Sources:"]
    for i, sc in enumerate(contexts, start=1):
        c = sc.chunk
        title = c.metadata.get("title") or c.metadata.get("heading_path") or c.doc_id
        parts.append(f"[{i}] ({title})\n{c.text[:max_chars_per_context]}\n")
    parts.append(f"Question: {question}")
    return "\n".join(parts)


def generate_answer(
    llm: LLMClient, question: str, contexts: list[ScoredChunk], *, max_tokens: int = 800, min_score: float | None = None
) -> Answer:
    if not contexts:
        return Answer(
            question=question,
            text="I don't know based on the provided sources.",
            abstained=True,
            abstain_reason="no_contexts",
        )
    if min_score is not None and contexts[0].score < min_score:
        return Answer(
            question=question,
            text="I don't know based on the provided sources.",
            abstained=True,
            contexts=contexts,
            abstain_reason=f"top_score {contexts[0].score:.3f} < min_score {min_score}",
        )

    resp = llm.complete(SYSTEM_PROMPT, build_prompt(question, contexts), max_tokens=max_tokens)
    text = resp.text.strip()
    usage = {"model": resp.model, "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens}

    if not text or (ABSTAIN_RE.search(text) and len(text) < 120):
        return Answer(
            question=question,
            text=text or "I don't know based on the provided sources.",
            abstained=True,
            abstain_reason="model_abstained" if text else "empty_or_refused",
            contexts=contexts,
            usage=usage,
        )

    citations, invalid, seen = [], 0, set()
    for m in CITE_RE.finditer(text):
        n = int(m.group(1))
        if not 1 <= n <= len(contexts):
            invalid += 1
            continue
        if n in seen:
            continue
        seen.add(n)
        c = contexts[n - 1].chunk
        citations.append(
            Citation(
                marker=n, chunk_id=c.chunk_id, doc_id=c.doc_id, uri=str(c.metadata.get("uri", "")), quote=c.text[:200]
            )
        )
    usage["invalid_citations"] = invalid
    usage["uncited"] = not citations
    return Answer(question=question, text=text, citations=citations, contexts=contexts, usage=usage)
