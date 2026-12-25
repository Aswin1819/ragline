"""LLM-as-judge for answer quality, with a deterministic offline fallback.

Three scores per answer, each in [0, 1]:

* **faithfulness** - fraction of the answer's factual claims that are supported
  by the retrieved contexts the generator was given. Hallucination detector;
  needs no reference answer.
* **citation accuracy** - fraction of ``[n]`` citations whose cited chunk
  actually supports the sentence carrying the marker. ``None`` when the answer
  has no citations (reported separately as citation coverage).
* **correctness** - agreement with a reference answer (FinanceBench only):
  1 = same facts/numbers, 0.5 = partially right, 0 = wrong or missing.

Design choices
--------------
* **We do the bookkeeping, the judge only rules on atoms.** The answer is split
  into sentences and every ``(sentence, [n])`` pair is extracted in Python; the
  judge returns one verdict per numbered pair and per claim, and we compute the
  ratios ourselves. Asking an LLM for a single holistic "faithfulness: 0.8"
  is noisy and unauditable; per-item verdicts are stable and inspectable.
* **One call per answer**, strict JSON, temperature 0. The parser tolerates code
  fences, prose around the JSON and trailing commas; on a second failure the
  answer falls back to the heuristic and is counted in ``parse_failures``.
* **Offline mode.** With no LLM, or with the ``fake`` LLM, the judge uses
  token-overlap heuristics (support = share of a sentence's content words found
  in the context; correctness = SQuAD-style token F1, forced to 1.0 when every
  number in the reference appears in the answer). These are crude proxies and
  the report labels them ``judge: fake (offline heuristic)`` so they are never
  mistaken for model-graded scores.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from ..interfaces import LLMClient
from ..types import Answer

HEURISTIC_LABEL = "fake (offline heuristic)"

_STOP = set(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "it's",
        "into",
        "than",
        "then",
        "so",
        "such",
        "not",
        "no",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "which",
        "who",
        "whom",
        "what",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "each",
        "both",
        "more",
        "most",
        "other",
        "some",
        "can",
        "could",
        "should",
        "would",
        "will",
        "may",
        "might",
        "must",
        "also",
        "there",
        "their",
        "they",
        "them",
        "we",
        "our",
        "you",
        "your",
        "i",
        "he",
        "she",
        "his",
        "her",
        "about",
        "over",
        "under",
        "per",
        "vs",
    ]
)
_MARKER = re.compile(r"\[(\d+)\]")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n+")
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


@dataclass
class JudgeResult:
    """Scores for one answer. ``None`` = not applicable (no citations / no reference)."""

    faithfulness: float | None
    citation_accuracy: float | None
    correctness: float | None
    n_claims: int = 0
    n_citations: int = 0
    abstained: bool = False
    judge: str = HEURISTIC_LABEL
    parse_failed: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------- helpers ---


def split_sentences(text: str) -> list[str]:
    """Split answer text into sentences (keeps ``[n]`` markers attached)."""
    parts = [p.strip() for p in _SENT_SPLIT.split(text or "")]
    return [p for p in parts if p and _TOKEN.search(p.lower())]


def citation_pairs(text: str) -> list[tuple[str, int]]:
    """Every ``(sentence without markers, marker)`` pair in an answer, in order."""
    pairs: list[tuple[str, int]] = []
    for s in split_sentences(text):
        clean = _MARKER.sub("", s).strip()
        for m in _MARKER.findall(s):
            pairs.append((clean, int(m)))
    return pairs


def content_tokens(text: str) -> list[str]:
    """Lower-cased word/number tokens minus stop words; ``1,577.0`` -> ``1577.0``."""
    t = re.sub(r"(?<=\d),(?=\d{3})", "", (text or "").lower())
    return [w for w in _TOKEN.findall(t) if w not in _STOP]


def _numbers(text: str) -> set[str]:
    t = re.sub(r"(?<=\d),(?=\d{3})", "", text or "")
    out = set()
    for n in re.findall(r"-?\d+(?:\.\d+)?", t):
        try:
            out.add(f"{float(n):g}")
        except ValueError:
            pass
    return out


def overlap_support(sentence: str, context: str) -> float:
    """Share of the sentence's distinct content tokens that occur in ``context``."""
    s = set(content_tokens(sentence))
    if not s:
        return 1.0
    return len(s & set(content_tokens(context))) / len(s)


def token_f1(pred: str, ref: str) -> float:
    """SQuAD-style token F1 between two strings (bag of content tokens)."""
    p, r = content_tokens(pred), content_tokens(ref)
    if not p or not r:
        return 0.0
    common = 0
    rc: dict[str, int] = {}
    for w in r:
        rc[w] = rc.get(w, 0) + 1
    for w in p:
        if rc.get(w, 0) > 0:
            common += 1
            rc[w] -= 1
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from an LLM reply (fences/prose/trailing commas tolerated)."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.IGNORECASE | re.MULTILINE)
    start = t.find("{")
    if start < 0:
        raise ValueError("no JSON object in judge output")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                blob = t[start : i + 1]
                try:
                    obj = json.loads(blob)
                except json.JSONDecodeError:
                    obj = json.loads(re.sub(r",\s*([}\]])", r"\1", blob))
                if not isinstance(obj, dict):
                    raise ValueError("judge output is not a JSON object")
                return obj
    raise ValueError("unterminated JSON object in judge output")


def _as_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v >= 0.5
    return str(v).strip().lower() in {"true", "yes", "supported", "1"}


# ----------------------------------------------------------------- judge ---

SYSTEM = (
    "You are a meticulous evaluator of retrieval-augmented answers. You judge only against the "
    "evidence given to you, never against outside knowledge. Reply with a single JSON object and "
    "nothing else."
)

PROMPT = """Question:
{question}

Retrieved contexts given to the answering model:
{contexts}

Answer to evaluate:
{answer}

Citation pairs (a sentence of the answer and the context it cites):
{pairs}
{reference_block}
Tasks:
1. Break the answer into its atomic factual claims (ignore hedges such as "the context does not say").
   For each claim decide whether the contexts above support it.
2. For each citation pair, decide whether the cited context supports that sentence.
3. {correctness_task}

Return JSON exactly in this shape:
{{"claims": [{{"claim": "...", "supported": true}}],
  "citations": [{{"id": 1, "supported": true}}],
  "correctness": {correctness_shape},
  "reason": "one short sentence"}}"""


class Judge:
    """Scores :class:`~ragline.types.Answer` objects.

    ``llm=None`` or a fake LLM selects the offline heuristic. ``max_context_chars``
    truncates each context in the prompt to bound judge cost.
    """

    def __init__(
        self,
        llm: LLMClient | None = None,
        *,
        heuristic: bool | None = None,
        max_context_chars: int = 1800,
        support_threshold: float = 0.6,
        citation_threshold: float = 0.4,
    ) -> None:
        self.llm = llm
        model = (getattr(llm, "model", "") or "") if llm is not None else ""
        if heuristic is None:
            heuristic = llm is None or "fake" in model.lower() or "fake" in type(llm).__name__.lower()
        self.heuristic = heuristic
        self.label = HEURISTIC_LABEL if heuristic else (model or type(llm).__name__)
        self.max_context_chars = max_context_chars
        self.support_threshold = support_threshold
        self.citation_threshold = citation_threshold
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0, "parse_failures": 0}

    # -- public -----------------------------------------------------------
    def evaluate(self, answer: Answer, reference: str | None = None) -> JudgeResult:
        contexts = [sc.chunk.text for sc in answer.contexts]
        cited = self._cited_texts(answer)
        return self.evaluate_text(answer.question, answer.text, contexts, cited, reference, abstained=answer.abstained)

    def evaluate_text(
        self,
        question: str,
        answer_text: str,
        contexts: Sequence[str],
        cited: dict[int, str] | None = None,
        reference: str | None = None,
        abstained: bool = False,
    ) -> JudgeResult:
        """Lower-level entry: ``cited`` maps marker n -> cited chunk text
        (default: ``contexts[n-1]``)."""
        if cited is None:
            cited = {i + 1: c for i, c in enumerate(contexts)}
        if abstained:
            corr = None if reference is None else (1.0 if _looks_unanswerable(reference) else 0.0)
            return JudgeResult(
                faithfulness=1.0, citation_accuracy=None, correctness=corr, abstained=True, judge=self.label
            )
        if self.heuristic:
            return self._heuristic(answer_text, contexts, cited, reference)
        for _attempt in range(2):
            try:
                return self._llm_judge(question, answer_text, contexts, cited, reference)
            except (ValueError, KeyError, TypeError):
                continue
        self.usage["parse_failures"] += 1
        res = self._heuristic(answer_text, contexts, cited, reference)
        res.parse_failed = True
        res.judge = f"{self.label} (fell back to heuristic)"
        return res

    # -- internals --------------------------------------------------------
    @staticmethod
    def _cited_texts(answer: Answer) -> dict[int, str]:
        by_id = {sc.chunk.chunk_id: sc.chunk.text for sc in answer.contexts}
        out = {i + 1: sc.chunk.text for i, sc in enumerate(answer.contexts)}
        for c in answer.citations:
            if c.chunk_id in by_id:
                out[c.marker] = by_id[c.chunk_id]
        return out

    def _heuristic(
        self, answer_text: str, contexts: Sequence[str], cited: dict[int, str], reference: str | None
    ) -> JudgeResult:
        all_ctx = "\n".join(contexts)
        sents = [_MARKER.sub("", s).strip() for s in split_sentences(answer_text)]
        sents = [s for s in sents if len(content_tokens(s)) >= 2]
        supported = [overlap_support(s, all_ctx) >= self.support_threshold for s in sents]
        faith = (sum(supported) / len(supported)) if supported else (1.0 if not answer_text.strip() else 0.0)
        pairs = citation_pairs(answer_text)
        cit_ok = [overlap_support(s, cited.get(m, "")) >= self.citation_threshold for s, m in pairs]
        corr = None
        if reference is not None:
            ref_nums = _numbers(reference)
            if ref_nums and ref_nums <= _numbers(answer_text):
                corr = 1.0
            else:
                corr = round(token_f1(answer_text, reference), 4)
        return JudgeResult(
            faithfulness=faith,
            citation_accuracy=(sum(cit_ok) / len(cit_ok)) if cit_ok else None,
            correctness=corr,
            n_claims=len(sents),
            n_citations=len(pairs),
            judge=self.label,
        )

    def _llm_judge(
        self, question: str, answer_text: str, contexts: Sequence[str], cited: dict[int, str], reference: str | None
    ) -> JudgeResult:
        assert self.llm is not None
        ctx_block = "\n\n".join(f"[{i + 1}] {c[: self.max_context_chars]}" for i, c in enumerate(contexts)) or "(none)"
        pairs = citation_pairs(answer_text)
        pair_block = (
            "\n".join(
                f"{j + 1}. sentence: {s!r}\n   cites [{m}]: {cited.get(m, '(no such context)')[: self.max_context_chars]!r}"
                for j, (s, m) in enumerate(pairs)
            )
            or "(none)"
        )
        if reference is not None:
            ref_block = f"\nReference answer (ground truth):\n{reference}\n"
            task = (
                "Compare the answer with the reference answer: correctness is 1 if it states the same key "
                "facts/numbers (rounding and units may differ), 0.5 if partially correct or incomplete, "
                "0 if wrong, contradictory or missing."
            )
            shape = "1"
        else:
            ref_block, task, shape = "", "There is no reference answer: set correctness to null.", "null"
        prompt = PROMPT.format(
            question=question,
            contexts=ctx_block,
            answer=answer_text,
            pairs=pair_block,
            reference_block=ref_block,
            correctness_task=task,
            correctness_shape=shape,
        )
        resp = self.llm.complete(SYSTEM, prompt, max_tokens=1200, temperature=0.0)
        self.usage["calls"] += 1
        self.usage["input_tokens"] += resp.input_tokens
        self.usage["output_tokens"] += resp.output_tokens
        obj = parse_json_object(resp.text)

        claims = obj.get("claims") or []
        if not isinstance(claims, list):
            raise ValueError("claims is not a list")
        verdicts = [_as_bool(c.get("supported")) for c in claims if isinstance(c, dict)]
        faith = (sum(verdicts) / len(verdicts)) if verdicts else 1.0

        cit_by_id: dict[int, bool] = {}
        for c in obj.get("citations") or []:
            if isinstance(c, dict) and "id" in c:
                cit_by_id[int(c["id"])] = _as_bool(c.get("supported"))
        cit_ok = [cit_by_id.get(j + 1, False) for j in range(len(pairs))]  # missing verdict = unsupported

        corr: float | None = None
        if reference is not None:
            raw = obj.get("correctness")
            if raw is None:
                raise ValueError("missing correctness")
            corr = min(1.0, max(0.0, float(raw)))
        return JudgeResult(
            faithfulness=faith,
            citation_accuracy=(sum(cit_ok) / len(cit_ok)) if cit_ok else None,
            correctness=corr,
            n_claims=len(verdicts),
            n_citations=len(pairs),
            judge=self.label,
            details={
                "reason": str(obj.get("reason", ""))[:300],
                "unsupported_claims": [
                    c.get("claim") for c in claims if isinstance(c, dict) and not _as_bool(c.get("supported"))
                ][:5],
            },
        )


def _looks_unanswerable(reference: str) -> bool:
    r = reference.lower()
    return any(p in r for p in ("not available", "cannot be determined", "not disclosed", "no information"))


def summarize(results: Sequence[JudgeResult]) -> dict[str, Any]:
    """Mean of each score over the answers where it applies, plus counts."""

    def mean(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 4) if xs else None

    return {
        "faithfulness": mean([r.faithfulness for r in results if r.faithfulness is not None and not r.abstained]),
        "citation_accuracy": mean([r.citation_accuracy for r in results if r.citation_accuracy is not None]),
        "correctness": mean([r.correctness for r in results if r.correctness is not None]),
        "abstain_rate": mean([1.0 if r.abstained else 0.0 for r in results]),
        "citation_coverage": mean([1.0 if r.n_citations > 0 else 0.0 for r in results if not r.abstained]),
        "n": len(results),
        "parse_failures": sum(1 for r in results if r.parse_failed),
    }
