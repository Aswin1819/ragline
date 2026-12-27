"""Citation checks: does the source an answer cites actually say what the sentence says?

Two checks, chosen with ``generation.citation_check`` in the config:

* ``words`` (the default) - free and instant. A sentence is weak when it states a
  number its cited source does not contain, or shares less than
  :data:`~ragline.generation.answer.MIN_OVERLAP` of its content words with it.
* ``nli`` - a small local natural-language-inference model (a cross-encoder
  trained to say whether text A *entails* text B) reads each cited source and
  each sentence that cites it. It understands paraphrase and other languages
  that the word check cannot, and catches a wrong source that happens to share
  words. It needs ``ragline[local]``, downloads the model once (283 MB for the
  default) and adds about 0.5 s of CPU per cited sentence. The number check
  still runs first, because it is exact and NLI models are weak at digits.

Measured on 183 hand-labelled pairs (``examples/scenarios/measure_citation_check.py``):
words found 93% of unsupported citations with 3 false alarms in 73; NLI found
100% but raised 18 false alarms. Hence words is the default (DECISIONS D21).

Both return ``{marker: reason}`` for the citations that look unsupported. A
result is a warning for a person to review, not a verdict.
"""

from __future__ import annotations

import math
import re
from typing import Any

from ..registry import register
from ..types import ScoredChunk
from .answer import citing_sentences, number_problem, word_problem

# Source text splits at sentence ends and at line breaks (bullets, table rows, headings).
_SOURCE_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


@register("citation_check", "words")
class WordCitationCheck:
    """Number check plus word overlap (no model, no cost)."""

    name = "words"

    def check(self, text: str, contexts: list[ScoredChunk]) -> dict[int, str]:
        problems: dict[int, str] = {}
        for claim, markers in citing_sentences(text, len(contexts)):
            sources = " ".join(contexts[m - 1].chunk.text for m in markers)
            reason = number_problem(claim, sources) or word_problem(claim, sources)
            for m in markers if reason else []:
                problems.setdefault(m, reason)
        return problems


@register("citation_check", "nli")
class NliCitationCheck:
    """Number check plus an NLI cross-encoder in place of word overlap.

    NLI models are trained on one- or two-sentence premises; a whole chunk with
    many facts scores "neutral" even when it states the claim (measured: 0.02
    for a correct password-policy citation). So the cited sources are cut into
    windows of 1 to ``window`` consecutive sentences, and a sentence is supported
    when its best window entails it with probability >= ``threshold``. Windows
    run across the cited sources in order, so a claim that joins two sources
    can still be entailed.
    """

    name = "nli"

    def __init__(
        self,
        model: str = "cross-encoder/nli-deberta-v3-xsmall",
        threshold: float = 0.3,  # recall was 1.0 at 0.3, 0.5 and 0.7; 0.3 had the fewest false alarms (D21)
        device: str | None = "cpu",
        window: int = 3,
        max_windows: int = 120,
        numbers: bool = True,
    ) -> None:
        self.model_name = model
        self.threshold, self.device, self.numbers = threshold, device, numbers
        self.window, self.max_windows = window, max_windows
        self._model: Any = None
        self._entail = -1

    def _load(self) -> Any:
        if self._model is None:
            from ..embedding import load_sentence_transformer

            self._model = load_sentence_transformer(self.model_name, self.device, cross_encoder=True)
            config = getattr(self._model, "config", None) or self._model.model.config
            labels = {i: str(name).lower() for i, name in config.id2label.items()}
            self._entail = next((i for i, n in labels.items() if n.startswith("entail")), -1)
            if self._entail < 0:
                raise ValueError(f"{self.model_name} is not an NLI model (labels: {sorted(labels.values())})")
        return self._model

    def entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Probability that each premise entails its hypothesis."""
        if not pairs:
            return []
        model = self._load()
        logits = model.predict(pairs, show_progress_bar=False)
        out = []
        for row in logits:
            row = [float(x) for x in row]
            top = max(row)
            exp = [math.exp(x - top) for x in row]
            out.append(exp[self._entail] / sum(exp))
        return out

    def windows(self, sources: list[str]) -> list[str]:
        """Every run of 1 to ``window`` consecutive sentences (one sentence scores best for a
        simple claim; a claim that joins neighbouring sentences needs two or three)."""
        sentences = [s.strip() for src in sources for s in _SOURCE_SENTENCE.split(src) if len(s.strip()) > 2]
        if not sentences:
            return [""]
        spans = [
            " ".join(sentences[i : i + n])
            for n in range(1, min(self.window, len(sentences)) + 1)
            for i in range(len(sentences) - n + 1)
        ]
        return spans[: self.max_windows]

    def check(self, text: str, contexts: list[ScoredChunk]) -> dict[int, str]:
        problems: dict[int, str] = {}
        todo: list[tuple[str, list[int]]] = []
        for claim, markers in citing_sentences(text, len(contexts)):
            sources = " ".join(contexts[m - 1].chunk.text for m in markers)
            reason = number_problem(claim, sources) if self.numbers else ""
            if reason:
                for m in markers:
                    problems.setdefault(m, reason)
            else:
                todo.append((claim, markers))
        pairs: list[tuple[str, str]] = []
        spans: list[tuple[int, int]] = []
        for claim, markers in todo:
            start = len(pairs)
            pairs += [(w, claim) for w in self.windows([contexts[m - 1].chunk.text for m in markers])]
            spans.append((start, len(pairs)))
        scores = self.entailment(pairs)
        for (_claim, markers), (a, b) in zip(todo, spans, strict=True):
            best = max(scores[a:b])
            if best < self.threshold:
                for m in markers:
                    problems.setdefault(
                        m, f"the cited source does not seem to state this (entailment {best:.2f} < {self.threshold})"
                    )
        return problems
