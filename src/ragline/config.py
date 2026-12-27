"""Declarative pipeline configuration (YAML or Python).

A config names one component per stage as ``{type: <registry name>, ...params}``.
``${ENV_VAR}`` and ``${ENV_VAR:-default}`` are expanded in YAML strings.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .errors import ConfigError


class Component(BaseModel):
    """``type`` picks the registered implementation; everything else is passed as kwargs."""

    model_config = ConfigDict(extra="allow")
    type: str

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


# 2: hidden HTML elements are dropped and the injection_guard cleaner joined the defaults.
INDEX_FORMAT_VERSION = 2


class _Strict(BaseModel):
    """Unknown keys are errors: a typo such as ``source:`` for ``sources:`` must not
    silently become an empty list (which would delete every live document)."""

    model_config = ConfigDict(extra="forbid")


class RetrievalConfig(_Strict):
    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    k: int = 10
    candidates: int = 50  # per-retriever depth before fusion / rerank
    rrf_k: int = 60
    filters: dict[str, Any] = Field(default_factory=dict)


class RerankConfig(BaseModel):
    enabled: bool = True
    type: str = "cross-encoder"
    top_n: int = 30  # how many fused candidates are rescored
    model_config = ConfigDict(extra="allow")

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class GenerationConfig(_Strict):
    llm: Component = Field(default_factory=lambda: Component(type="claude"))
    max_contexts: int = 6
    max_tokens: int = 800
    # Abstain without calling the LLM when the best context scores below this
    # (on the reranker's scale if reranking is on, else on RRF/dense scale).
    min_score: float | None = None
    # Strict mode for teams that may only act on sourced statements (legal, compliance):
    # an answer with no valid [n] citation, or with a marker that points at no source,
    # becomes an abstention instead of being shown.
    require_citations: bool = False
    # How citations are checked against their sources: "words" (free, the default) or
    # "nli" (a local entailment model; see ragline.generation.citecheck and DECISIONS D21).
    citation_check: Component = Field(default_factory=lambda: Component(type="words"))


class RuntimeConfig(_Strict):
    batch_size: int = 64
    concurrency: int = 4
    max_retries: int = 3
    retry_backoff: float = 0.5
    # An ingest that would delete more than this share of the live documents is
    # not activated without --allow-mass-delete (guards against empty listings).
    max_delete_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    # Files larger than this are skipped (reported as failed) instead of stalling the
    # run: a 130 MB log took over 10 minutes and 2.7 GB of memory before it was stopped.
    max_doc_mb: float = Field(default=50.0, gt=0)
    trace: Literal["off", "console", "file", "otlp"] = "file"
    trace_path: str = "${state_dir}/traces.jsonl"


class PipelineConfig(_Strict):
    name: str = "default"
    state_dir: str = ".ragline"
    sources: list[Component] = Field(default_factory=list)
    parser: Component = Field(default_factory=lambda: Component(type="auto"))
    cleaners: list[Component] = Field(
        default_factory=lambda: [
            Component(type="normalize"),
            Component(type="injection_guard"),
            Component(type="dedup"),
        ]
    )
    chunker: Component = Field(
        default_factory=lambda: Component.model_validate({"type": "recursive", "chunk_size": 800, "chunk_overlap": 100})
    )
    enrichers: list[Component] = Field(default_factory=list)
    embedder: Component = Field(
        default_factory=lambda: Component.model_validate(
            {"type": "sentence-transformers", "model": "sentence-transformers/all-MiniLM-L6-v2"}
        )
    )
    store: Component = Field(default_factory=lambda: Component(type="local"))
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    rerank: RerankConfig = Field(default_factory=RerankConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    def index_fingerprint(self) -> str:
        """Hash of everything that changes chunk contents or vectors.

        If it changes, every document must be re-chunked/re-embedded: the
        incremental indexer treats a fingerprint change as "all docs changed".
        """
        relevant = {
            # Bumped only when built-in parser/cleaner/chunker output changes, so a
            # release that doesn't touch them never forces a full (costly) re-index.
            "index_format": INDEX_FORMAT_VERSION,
            "parser": self.parser.model_dump(),
            "cleaners": [c.model_dump() for c in self.cleaners],
            "chunker": self.chunker.model_dump(),
            "enrichers": [e.model_dump() for e in self.enrichers],
            "embedder": self.embedder.model_dump(),
        }
        blob = json.dumps(relevant, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def resolve_path(self, p: str) -> Path:
        return Path(p.replace("${state_dir}", self.state_dir))


_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(obj: Any) -> Any:
    if isinstance(obj, str):

        def sub(m: re.Match[str]) -> str:
            name, default = m.group(1), m.group(2)
            if name == "state_dir":  # resolved later, relative to the config
                return m.group(0)
            return os.environ.get(name, default if default is not None else "")

        return _ENV.sub(sub, obj)
    if isinstance(obj, list):
        return [_expand(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    return obj


def _known_keys(loc: tuple[Any, ...]) -> list[str]:
    """Setting names allowed at ``loc`` (the path of a key), or [] if they are not fixed."""
    model: type[BaseModel] | None = PipelineConfig
    for part in loc:
        field = model.model_fields.get(str(part)) if model else None
        ann = field.annotation if field else None
        model = ann if isinstance(ann, type) and issubclass(ann, BaseModel) else None
    return list(model.model_fields) if model else []


def _explain(err: ValidationError, path: Path | None) -> str:
    """One readable line per problem, with a "did you mean" for misspelt keys."""
    where = path.name if path else "config"
    lines = []
    for e in err.errors():
        loc = ".".join(str(x) for x in e["loc"])
        if e["type"] == "extra_forbidden":
            known = _known_keys(tuple(e["loc"][:-1]))
            close = difflib.get_close_matches(str(e["loc"][-1]), known, n=1)
            if close:
                hint = f"; did you mean '{close[0]}'?"
            else:
                hint = f"; allowed here: {', '.join(known)}" if known else ""
            lines.append(f"unknown setting '{loc}'{hint}")
        else:
            lines.append(f"{loc}: {e['msg']}")
    return f"{where}: " + "; ".join(lines)


def load_config(path: str | Path | None = None, **overrides: Any) -> PipelineConfig:
    """Load YAML (or return defaults when path is None). Relative paths in
    ``state_dir`` and in source ``path`` params resolve against the config file."""
    data: dict[str, Any] = {}
    base = Path.cwd()
    if path is not None:
        path = Path(path)
        base = path.resolve().parent
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as e:
            mark = getattr(e, "problem_mark", None)
            where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
            raise ConfigError(f"{path.name} is not valid YAML{where}: {getattr(e, 'problem', None) or e}") from e
        if not isinstance(data, dict):
            raise ConfigError(
                f"{path.name} must be a mapping of settings (name:, sources:, ...), not {type(data).__name__}"
            )
    data = _expand(data)
    data.update(overrides)
    try:
        cfg = PipelineConfig.model_validate(data)
    except ValidationError as e:
        raise ConfigError(_explain(e, path)) from e
    if not Path(cfg.state_dir).is_absolute():
        cfg.state_dir = str((base / cfg.state_dir).resolve())
    for src in cfg.sources:
        extra = src.model_extra or {}
        p = extra.get("path")
        if isinstance(p, str) and not Path(p).is_absolute() and "://" not in p:
            extra["path"] = str((base / p).resolve())
    return cfg
