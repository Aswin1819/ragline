"""Offline tests for the keyword and LLM enrichers."""

from __future__ import annotations

import json

import pytest

from ragline import registry
from ragline.enrich import KeywordEnricher, LLMEnricher, parse_enrichment
from ragline.interfaces import LLMClient
from ragline.types import Chunk, LLMResponse


def chunk(text: str, i: int = 0) -> Chunk:
    return Chunk(chunk_id=f"d#{i}", doc_id="d", text=text, index=i, metadata={"lang": "en"})


class FakeLLM(LLMClient):
    model = "fake-1"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, system: str, prompt: str, max_tokens: int = 800, temperature: float = 0.0) -> LLMResponse:
        self.prompts.append(prompt)
        return LLMResponse(text=self.reply, model=self.model, input_tokens=100, output_tokens=20)


CANNED = json.dumps(
    {
        "summary": "Explains how to rotate API keys.",
        "questions": [
            "How do I rotate an API key?",
            "How often should keys rotate?",
            "Who can rotate keys?",
            "An extra question?",
        ],
    }
)


# --- keywords ----------------------------------------------------------------


def test_keywords_rank_by_frequency_skip_stopwords() -> None:
    c = chunk("The kubernetes cluster runs pods. Kubernetes schedules pods on nodes; the cluster scales.")
    KeywordEnricher(top_k=3).enrich([c])
    assert c.metadata["keywords"] == ["kubernetes", "cluster", "pods"]
    assert c.metadata["lang"] == "en"


def test_keywords_deterministic_and_independent_of_batch() -> None:
    text = "alpha beta gamma delta alpha beta"
    alone = KeywordEnricher().enrich([chunk(text)])[0].metadata["keywords"]
    batched = KeywordEnricher().enrich([chunk("unrelated words here", 0), chunk(text, 1)])[1].metadata["keywords"]
    assert alone == batched == ["alpha", "beta", "gamma", "delta"]


# --- llm ---------------------------------------------------------------------


def test_llm_enricher_stores_summary_questions_and_usage() -> None:
    llm = FakeLLM(CANNED)
    enricher = LLMEnricher(questions=3)
    enricher.llm = llm  # injected the way the runtime does it
    chunks = enricher.enrich([chunk("Keys are rotated in Settings.", 0), chunk("Second.", 1)])
    for c in chunks:
        assert c.metadata["summary"] == "Explains how to rotate API keys."
        assert len(c.metadata["questions"]) == 3
        assert c.text in ("Keys are rotated in Settings.", "Second.")  # text untouched by default
    assert enricher.usage == {"input_tokens": 200, "output_tokens": 40, "calls": 2}
    assert "3 distinct questions" in llm.prompts[0]


def test_llm_enricher_append_to_text_and_truncation() -> None:
    llm = FakeLLM(CANNED)
    c = chunk("x" * 50)
    LLMEnricher(llm=llm, questions=2, max_chars=10, append_to_text=True).enrich([c])
    assert c.text == "x" * 50 + "\n\nHow do I rotate an API key?\nHow often should keys rotate?"
    assert "x" * 11 not in llm.prompts[0]


def test_llm_enricher_requires_client() -> None:
    with pytest.raises(RuntimeError, match="LLM client"):
        LLMEnricher().enrich([chunk("text")])


def test_llm_enricher_noop_when_nothing_requested() -> None:
    llm = FakeLLM(CANNED)
    LLMEnricher(llm=llm, summary=False, questions=0).enrich([chunk("text")])
    assert llm.prompts == []


@pytest.mark.parametrize(
    "reply",
    [
        "```json\n" + CANNED + "\n```",
        "Sure! Here it is:\n" + CANNED + "\nHope that helps.",
    ],
)
def test_parse_enrichment_json_variants(reply: str) -> None:
    summary, questions = parse_enrichment(reply)
    assert summary == "Explains how to rotate API keys."
    assert questions[0] == "How do I rotate an API key?"


def test_parse_enrichment_line_fallback() -> None:
    reply = "Summary: Covers key rotation.\nQuestions:\n1. How do I rotate keys?\n- Q2: Why rotate?\nnot a question"
    assert parse_enrichment(reply) == ("Covers key rotation.", ["How do I rotate keys?", "Why rotate?"])


def test_parse_enrichment_garbage_is_empty() -> None:
    assert parse_enrichment("{not json") == ("", [])


def test_enrichers_are_registered() -> None:
    assert {"keywords", "llm"} <= set(registry.available("enricher"))
