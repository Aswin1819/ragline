import json

import pytest

from ragline.bench.judge import (
    HEURISTIC_LABEL,
    Judge,
    citation_pairs,
    parse_json_object,
    split_sentences,
    summarize,
    token_f1,
)
from ragline.interfaces import LLMClient
from ragline.types import Answer, Chunk, Citation, LLMResponse, ScoredChunk

CTX = [
    "Boeing reported total revenues of $66,608 million in 2022, up from $62,286 million in 2021.",
    "The effective tax rate was 0.62% in 2022 compared with -14.76% in 2021.",
]


def _answer(text: str, cites: list[int], abstained: bool = False) -> Answer:
    contexts = [
        ScoredChunk(chunk=Chunk(chunk_id=f"c{i}", doc_id="boeing.pdf", text=t), score=1.0) for i, t in enumerate(CTX)
    ]
    citations = [Citation(marker=m, chunk_id=f"c{m - 1}", doc_id="boeing.pdf") for m in cites]
    return Answer(
        question="What was Boeing's revenue in 2022?",
        text=text,
        citations=citations,
        abstained=abstained,
        contexts=contexts,
    )


class ScriptedLLM(LLMClient):
    model = "claude-test"

    def __init__(self, replies):
        self.replies = list(replies)

    def complete(self, system, prompt, max_tokens=800, temperature=0.0):
        return LLMResponse(text=self.replies.pop(0), model=self.model, input_tokens=100, output_tokens=20)


def test_helpers():
    assert split_sentences("One fact [1]. Two facts [2][1].") == ["One fact [1].", "Two facts [2][1]."]
    assert citation_pairs("A is b [1]. C is d [2][1].") == [("A is b .", 1), ("C is d .", 2), ("C is d .", 1)]
    assert token_f1("revenue was 66608 million", "66,608 million revenue") == pytest.approx(1.0)
    assert parse_json_object('Sure!\n```json\n{"a": [1, 2,],}\n```') == {"a": [1, 2]}
    assert parse_json_object('{"s": "brace } inside"} trailing') == {"s": "brace } inside"}
    with pytest.raises(ValueError):
        parse_json_object("no json here")


def test_heuristic_with_fake_llm_label_and_scores():
    from ragline.registry import create

    judge = Judge(create("llm", "fake"))
    assert judge.heuristic and judge.label == HEURISTIC_LABEL
    good = judge.evaluate(
        _answer("Boeing reported total revenues of $66,608 million in 2022 [1].", [1]), reference="$66,608 million"
    )
    assert good.faithfulness == 1.0 and good.citation_accuracy == 1.0 and good.correctness == 1.0
    # wrong citation (sentence about revenue cites the tax-rate chunk) + unsupported claim
    bad = judge.evaluate(
        _answer(
            "Boeing reported total revenues of $66,608 million in 2022 [2]. "
            "Boeing also acquired Airbus for ninety billion dollars.",
            [2],
        ),
        reference="$66,608 million",
    )
    assert bad.citation_accuracy == 0.0
    assert bad.faithfulness == pytest.approx(0.5)


def test_abstained_answer():
    r = Judge(None).evaluate(_answer("I don't know.", [], abstained=True))
    assert r.abstained and r.faithfulness == 1.0 and r.citation_accuracy is None


def test_llm_judge_parses_per_item_verdicts():
    reply = json.dumps(
        {
            "claims": [{"claim": "rev 66.6B", "supported": True}, {"claim": "x", "supported": False}],
            "citations": [{"id": 1, "supported": True}, {"id": 2, "supported": "no"}],
            "correctness": 0.5,
            "reason": "partial",
        }
    )
    judge = Judge(ScriptedLLM(["```json\n" + reply + "\n```"]))
    assert not judge.heuristic and judge.label == "claude-test"
    r = judge.evaluate(_answer("Revenue was $66.6B [1]. Tax rate was 0.62% [1].", [1]), reference="$66,608 million")
    assert r.faithfulness == 0.5 and r.citation_accuracy == 0.5 and r.correctness == 0.5
    assert judge.usage["calls"] == 1 and judge.usage["input_tokens"] == 100


def test_llm_judge_falls_back_on_garbage():
    judge = Judge(ScriptedLLM(["not json", "still not json"]))
    r = judge.evaluate(_answer("Boeing reported total revenues of $66,608 million in 2022 [1].", [1]))
    assert r.parse_failed and "fell back" in r.judge
    assert judge.usage["parse_failures"] == 1
    s = summarize([r])
    assert s["parse_failures"] == 1 and s["n"] == 1 and s["faithfulness"] == 1.0
