"""LLM clients: Claude (default) and a deterministic fake for offline tests.

Pricing lives here so the cost tracker can turn token usage into dollars.
Prices are USD per million tokens (Anthropic first-party list prices,
checked 2026-12). Override with ``RAGLINE_PRICES_JSON`` if they change.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from ..interfaces import LLMClient
from ..registry import register
from ..types import LLMResponse

PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-6": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "fake": (0.0, 0.0),
}
if os.environ.get("RAGLINE_PRICES_JSON"):
    PRICES_PER_MTOK.update({k: tuple(v) for k, v in json.loads(os.environ["RAGLINE_PRICES_JSON"]).items()})


def llm_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICES_PER_MTOK.get(model, (0.0, 0.0))
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


@register("llm", "claude")
class ClaudeClient(LLMClient):
    """Anthropic Messages API client.

    Credentials resolve the SDK's standard way (``ANTHROPIC_API_KEY``, or an
    ``ant auth login`` profile) - Ragline never takes a key as a parameter.

    Notes on the request shape for current models (Sonnet 5.6 by default):
    thinking cannot be turned off and sampling params (temperature) are
    rejected, so we steer cost with ``effort`` instead. ``fallbacks="default"``
    lets the API re-run a request the safety classifier declines on a fallback
    model, so a borderline document does not silently break a benchmark run.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-5-6",
        effort: str = "low",
        fallbacks: bool = True,
        max_retries: int = 3,
        timeout: float = 120.0,
    ) -> None:
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover
            raise ImportError("ClaudeClient needs `pip install ragline[claude]`") from e
        self.model = model
        self.effort = effort
        self.fallbacks = fallbacks
        self._client = anthropic.Anthropic(max_retries=max_retries, timeout=timeout)

    def complete(self, system: str, prompt: str, max_tokens: int = 800, temperature: float = 0.0) -> LLMResponse:
        # temperature is accepted for interface compatibility but not sent:
        # current Claude models reject sampling parameters.
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max(max_tokens, 1024),  # leave room for (always-on) thinking
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.effort},
        )
        try:
            if self.fallbacks:
                resp = self._client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"}, **kwargs
                )
            else:
                resp = self._client.messages.create(**kwargs)
        except TypeError as e:  # the SDK raises TypeError when no credential source is found
            if "authentication" not in str(e).lower():
                raise
            raise RuntimeError(
                "No Claude credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY "
                "(or use generation.llm.type: fake for offline runs)."
            ) from e
        if getattr(resp, "stop_reason", None) == "refusal":
            text = ""
        else:
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        usage = resp.usage
        return LLMResponse(
            text=text,
            model=getattr(resp, "model", self.model),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )


@register("llm", "fake")
class FakeLLM(LLMClient):
    """Deterministic offline LLM used by tests and keyless benchmark runs.

    Behaviour is just smart enough to exercise the real code paths:

    * Answer prompts (they contain numbered ``[n]`` contexts and a question):
      picks the context sentences with the highest word overlap with the
      question and cites them; abstains with ``I don't know`` when the overlap
      is too small. This makes abstention and citation parsing testable.
    * Anything asking for JSON gets ``{}`` unless ``responses`` maps a
      substring of the prompt to a canned reply.
    Token counts approximate 1 token per 4 characters.
    """

    model = "fake"

    def __init__(self, responses: dict[str, str] | None = None, min_overlap: float = 0.2) -> None:
        self.responses = responses or {}
        self.min_overlap = min_overlap
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, prompt: str, max_tokens: int = 800, temperature: float = 0.0) -> LLMResponse:
        self.calls.append((system, prompt))
        text = self._respond(prompt)
        return LLMResponse(
            text=text, model="fake", input_tokens=(len(system) + len(prompt)) // 4, output_tokens=len(text) // 4
        )

    def _respond(self, prompt: str) -> str:
        for key, reply in self.responses.items():
            if key in prompt:
                return reply
        contexts = re.findall(r"^\[(\d+)\][^\n]*\n(.*?)(?=^\[\d+\]|^</sources>|^Question:|\Z)", prompt, re.S | re.M)
        q = re.search(r"^Question:\s*(.+)$", prompt, re.M)
        if contexts and q:
            qwords = _words(q.group(1))
            best: tuple[float, int, str] = (0.0, 0, "")
            for marker, body in contexts:
                for sent in re.split(r"(?<=[.!?])\s+", body.strip()):
                    w = _words(sent)
                    if not w or not qwords:
                        continue
                    overlap = len(qwords & w) / len(qwords)
                    if overlap > best[0]:
                        best = (overlap, int(marker), sent.strip())
            if best[0] < self.min_overlap:
                return "I don't know based on the provided sources."
            return f"{best[2]} [{best[1]}]"
        if "json" in prompt.lower():
            return "{}"
        return "ok"


_STOP = set(
    (
        "the a an of to in and or is are was were for on with by what which who how why does do did "
        "be as at it this that from"
    ).split()
)


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOP and len(w) > 1}
