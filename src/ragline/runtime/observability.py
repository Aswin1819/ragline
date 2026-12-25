"""Tracing (OpenTelemetry), per-stage metrics and cost tracking.

* Every pipeline stage runs inside an OTel span (``ragline.<stage>``) with
  item counts as attributes. Exporters: ``file`` (JSONL, default - no
  collector needed, inspectable with ``jq``), ``console``, ``otlp`` (send to
  Jaeger/Tempo/Honeycomb via ``OTEL_EXPORTER_OTLP_ENDPOINT``), or ``off``.
* :class:`StageMetrics` keeps cheap in-process counters (items, seconds,
  errors) that are saved with each ingest run and shown in the UI.
* :class:`CostTracker` turns LLM token usage and API embedding calls into
  dollars. Wrapping the clients (:class:`TrackedLLM`, :class:`TrackedEmbedder`)
  means no component has to remember to report its own usage.
"""

from __future__ import annotations

import contextvars
import json
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

from ..generation.llm import llm_cost_usd
from ..interfaces import Embedder, LLMClient
from ..types import LLMResponse


class JsonlSpanExporter(SpanExporter):
    """Append finished spans to a JSONL file, one object per span."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = []
        for s in spans:
            ctx = s.get_span_context()
            if ctx is None:
                continue
            lines.append(
                json.dumps(
                    {
                        "name": s.name,
                        "trace_id": format(ctx.trace_id, "032x"),
                        "span_id": format(ctx.span_id, "016x"),
                        "parent_id": format(s.parent.span_id, "016x") if s.parent else None,
                        "start": s.start_time / 1e9 if s.start_time else None,
                        "duration_ms": (s.end_time - s.start_time) / 1e6 if s.end_time and s.start_time else None,
                        "status": s.status.status_code.name,
                        "attributes": dict(s.attributes or {}),
                    },
                    default=str,
                )
            )
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:  # pragma: no cover
        pass


_providers: dict[str, TracerProvider] = {}


def make_tracer(mode: str, path: Path, service: str = "ragline") -> trace.Tracer:
    """A tracer from a pipeline-private provider.

    We deliberately do not set the *global* provider: an application
    embedding Ragline keeps control of its own OTel setup.
    """
    if mode == "off":
        return trace.NoOpTracer()
    key = f"{mode}:{path}"
    if key not in _providers:
        provider = TracerProvider(resource=Resource.create({"service.name": service}))
        if mode == "file":
            exporter: SpanExporter = JsonlSpanExporter(path)
        elif mode == "console":
            exporter = ConsoleSpanExporter()
        elif mode == "otlp":  # pragma: no cover - needs a collector
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            exporter = OTLPSpanExporter()
        else:
            raise ValueError(f"unknown trace mode {mode!r}")
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        _providers[key] = provider
    return _providers[key].get_tracer("ragline")


class StageMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.data: dict[str, dict[str, float]] = {}

    def add(self, stage: str, items: int = 0, seconds: float = 0.0, errors: int = 0) -> None:
        with self._lock:
            d = self.data.setdefault(stage, {"items": 0, "seconds": 0.0, "errors": 0})
            d["items"] += items
            d["seconds"] = round(d["seconds"] + seconds, 4)
            d["errors"] += errors

    def as_dict(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {k: dict(v) for k, v in self.data.items()}


@contextmanager
def stage_span(
    tracer: trace.Tracer, metrics: StageMetrics | None, stage: str, items: int = 0, **attrs: Any
) -> Iterator[trace.Span]:
    t0 = time.perf_counter()
    with tracer.start_as_current_span(f"ragline.{stage}") as span:
        span.set_attribute("ragline.items", items)
        for k, v in attrs.items():
            if v is not None:
                span.set_attribute(f"ragline.{k}", v if isinstance(v, (str, int, float, bool)) else str(v))
        try:
            yield span
        except Exception as e:
            span.record_exception(e)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
            if metrics:
                metrics.add(stage, items, time.perf_counter() - t0, errors=1)
            raise
    if metrics:
        metrics.add(stage, items, time.perf_counter() - t0)


_scope: contextvars.ContextVar[list[float] | None] = contextvars.ContextVar("ragline_cost_scope", default=None)


class CostTracker:
    """Running totals for a pipeline, plus per-request scopes.

    The totals are shared by every thread. :meth:`scope` measures only the calls
    made in the current context (one API request), so concurrent requests never
    see each other's cost."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    @contextmanager
    def scope(self) -> Iterator[list[float]]:
        """``with cost.scope() as usd: ...`` then ``usd[0]`` is this context's spend."""
        acc = [0.0]
        token = _scope.set(acc)
        try:
            yield acc
        finally:
            _scope.reset(token)

    @staticmethod
    def _charge_scope(usd: float) -> None:
        acc = _scope.get()
        if acc is not None:
            acc[0] += usd

    def reset(self) -> None:
        with getattr(self, "_lock", threading.Lock()):
            self.usd = 0.0
            self.llm_calls = 0
            self.llm_input_tokens = 0
            self.llm_output_tokens = 0
            self.embed_texts = 0
            self.embed_chars = 0
            self.by_model: dict[str, float] = {}

    def add_llm(self, model: str, input_tokens: int, output_tokens: int) -> None:
        cost = llm_cost_usd(model, input_tokens, output_tokens)
        self._charge_scope(cost)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += input_tokens
            self.llm_output_tokens += output_tokens
            self.usd += cost
            self.by_model[model] = self.by_model.get(model, 0.0) + cost

    def add_embed(self, model: str, n_texts: int, n_chars: int, price_per_mtok: float = 0.0) -> None:
        cost = (n_chars / 4) * price_per_mtok / 1_000_000  # ~4 chars/token estimate
        self._charge_scope(cost)
        with self._lock:
            self.embed_texts += n_texts
            self.embed_chars += n_chars
            self.usd += cost
            if cost:
                self.by_model[model] = self.by_model.get(model, 0.0) + cost

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "usd": round(self.usd, 6),
                "llm_calls": self.llm_calls,
                "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens,
                "embed_texts": self.embed_texts,
                "embed_chars": self.embed_chars,
                "by_model": {k: round(v, 6) for k, v in self.by_model.items()},
            }


class TrackedLLM(LLMClient):
    """Wraps any LLMClient: records cost and a span per call."""

    def __init__(self, inner: LLMClient, cost: CostTracker, tracer: trace.Tracer) -> None:
        self.inner, self.cost, self.tracer = inner, cost, tracer
        self.model = inner.model

    def complete(self, system: str, prompt: str, max_tokens: int = 800, temperature: float = 0.0) -> LLMResponse:
        with self.tracer.start_as_current_span("ragline.llm") as span:
            resp = self.inner.complete(system, prompt, max_tokens=max_tokens, temperature=temperature)
            span.set_attribute("llm.model", resp.model)
            span.set_attribute("llm.input_tokens", resp.input_tokens)
            span.set_attribute("llm.output_tokens", resp.output_tokens)
        self.cost.add_llm(resp.model, resp.input_tokens, resp.output_tokens)
        return resp


class TrackedEmbedder(Embedder):
    def __init__(self, inner: Embedder, cost: CostTracker) -> None:
        self.inner, self.cost = inner, cost
        self.name, self.dim = inner.name, inner.dim
        self.price = float(getattr(inner, "price_per_mtok", 0.0))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.cost.add_embed(self.name, len(texts), sum(len(t) for t in texts), self.price)
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> np.ndarray:
        self.cost.add_embed(self.name, 1, len(text), self.price)
        return self.inner.embed_query(text)
