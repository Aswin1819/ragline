"""Citation checks: the free word check (default) and the optional NLI check (DECISIONS D21).

The NLI logic is tested with a stand-in for the model; one ``slow`` test runs the
real model and is deselected by default (``pytest -m slow`` runs it).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ragline.errors import ConfigError
from ragline.generation.answer import generate_answer
from ragline.generation.citecheck import NliCitationCheck, WordCitationCheck
from ragline.generation.llm import FakeLLM
from ragline.runtime.pipeline import Pipeline
from ragline.types import Chunk, LLMResponse, ScoredChunk
from tests.conftest import offline_config, write_docs

MEALS_2026 = "Meals are reimbursed up to 75 USD per day when travelling overnight."
HOTEL = "The nightly hotel limit in London is 300 USD."


def ctx(*texts: str) -> list[ScoredChunk]:
    return [ScoredChunk(Chunk(chunk_id=f"d{i}#0", doc_id=f"d{i}", text=t), 1.0) for i, t in enumerate(texts)]


class StubNli(NliCitationCheck):
    """Entailment from a lookup table: (premise start, hypothesis start) -> probability."""

    def __init__(self, table: dict[tuple[str, str], float], **kw) -> None:
        super().__init__(**kw)
        self.table, self.calls = table, []

    def entailment(self, pairs):
        self.calls.append(pairs)
        return [
            next((v for (p, h), v in self.table.items() if pr.startswith(p) and hy.startswith(h)), 0.0)
            for pr, hy in pairs
        ]


def test_nli_flags_a_paraphrase_the_source_does_not_entail() -> None:
    check = StubNli({("Meals", "You can claim 75 USD"): 0.97, ("Meals", "Alcohol"): 0.02})
    text = "You can claim 75 USD a day for food [1]. Alcohol is reimbursed too [1]."
    assert check.check(text, ctx(MEALS_2026)) == {
        1: "the cited source does not seem to state this (entailment 0.02 < 0.3)"
    }


def test_nli_accepts_a_correct_sentence_the_word_check_would_flag() -> None:
    """An English sentence citing a Spanish page shares no words with it."""
    spanish = "Cada empleado a tiempo completo tiene 23 días laborables de vacaciones al año."
    sentence = "Full-time staff get 23 working days of holiday a year [1]."
    assert WordCitationCheck().check(sentence, ctx(spanish))  # words: false alarm
    assert StubNli({("Cada", "Full-time"): 0.91}).check(sentence, ctx(spanish)) == {}


def test_nli_keeps_the_exact_number_check_and_skips_the_model_for_it() -> None:
    check = StubNli({("Meals", "You can claim"): 0.99})
    problems = check.check("You can claim 95 USD a day [1].", ctx(MEALS_2026))
    assert "95" in problems[1] and check.calls == [[]]


def test_nli_reads_sources_in_sentence_windows_across_cited_sources() -> None:
    """A whole chunk scores "neutral"; the claim is judged against windows of 3 sentences,
    and windows run across the cited sources so a claim joining two of them can pass."""
    check = StubNli(
        {("Meals are reimbursed up to 75 USD per day when travelling overnight. The nightly", "Meals"): 0.88}
    )
    text = "Meals are 75 USD a day and London hotels 300 USD a night [1][2]."
    assert check.check(text, ctx(MEALS_2026, HOTEL)) == {}
    long = " ".join(f"Rule {i} applies." for i in range(6))
    windows = check.windows([long])
    assert windows[0] == "Rule 0 applies." and "Rule 0 applies. Rule 1 applies. Rule 2 applies." in windows
    assert len(windows) == 6 + 5 + 4 and check.windows(["One line only"]) == ["One line only"]


def test_nli_threshold_is_configurable() -> None:
    table = {("Meals", "You"): 0.4}
    assert StubNli(table, threshold=0.3).check("You can claim 75 USD a day [1].", ctx(MEALS_2026)) == {}
    assert StubNli(table, threshold=0.5).check("You can claim 75 USD a day [1].", ctx(MEALS_2026))


def test_nli_refuses_a_model_that_is_not_nli(monkeypatch: pytest.MonkeyPatch) -> None:
    class Config:
        id2label = {0: "LABEL_0"}

    class Model:
        config = Config()

    monkeypatch.setattr("ragline.embedding.load_sentence_transformer", lambda *a, **k: Model())
    with pytest.raises(ValueError, match="not an NLI model"):
        NliCitationCheck(model="cross-encoder/ms-marco-MiniLM-L-6-v2").entailment([("a", "b")])


def test_answer_reports_which_check_ran_and_how_long_it_took() -> None:
    class OneAnswer(FakeLLM):
        def complete(self, system, prompt, max_tokens=800):
            return LLMResponse(text="You can claim 75 USD a day [1].", model="fake")

    default = generate_answer(OneAnswer(), "meals?", ctx(MEALS_2026))
    nli = generate_answer(OneAnswer(), "meals?", ctx(MEALS_2026), checker=StubNli({("Meals", "You"): 0.9}))
    assert default.usage["citation_check"]["type"] == "words"
    assert nli.usage["citation_check"]["type"] == "nli" and nli.usage["weak_citations"] == []
    assert nli.usage["citation_check"]["ms"] >= 0


def test_words_stays_the_default_and_nli_settings_are_checked(tmp_path: Path) -> None:
    docs = write_docs(tmp_path / "docs")
    with Pipeline(offline_config(tmp_path, docs)) as p:
        assert p.citation_checker.name == "words"
    gen = {"llm": {"type": "fake"}, "citation_check": {"type": "nli", "treshold": 0.6}}
    with Pipeline(offline_config(tmp_path, docs, generation=gen)) as p, pytest.raises(ConfigError, match="threshold"):
        _ = p.citation_checker
    gen["citation_check"] = {"type": "nli", "threshold": 0.6}
    with Pipeline(offline_config(tmp_path, docs, generation=gen)) as p:
        assert p.citation_checker.name == "nli" and p.citation_checker.threshold == 0.6


@pytest.mark.slow
def test_real_nli_model_separates_supported_from_wrong_source() -> None:
    check = NliCitationCheck()
    assert check.check("You can claim up to 75 USD per day for meals [1].", ctx(MEALS_2026)) == {}
    assert check.check("You can claim up to 75 USD per day for meals [1].", ctx(HOTEL.replace("300", "75")))
