"""Stage interfaces. Every pluggable component implements one of these.

They are deliberately small: one or two methods each. The runtime
(:mod:`ragline.runtime.pipeline`) owns batching, concurrency, retries,
tracing and incremental bookkeeping, so components stay simple and testable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import numpy as np

from .types import Chunk, LLMResponse, ParsedDocument, RawDocument, ScoredChunk


class Connector(ABC):
    """Yields raw documents from a source.

    A *full* listing is required each run: in a normal ingest, any previously
    indexed doc_id that no connector yields is treated as deleted. (A run limited
    to some connectors never deletes.) A connector that cannot list completely
    (network error) should raise, not yield a partial listing.
    """

    name: str = "connector"

    @abstractmethod
    def iter_documents(self) -> Iterator[RawDocument]: ...


class Parser(ABC):
    @abstractmethod
    def parse(self, raw: RawDocument) -> ParsedDocument: ...


class Cleaner(ABC):
    """Per-document cleanup. ``process`` may drop documents (return fewer)."""

    @abstractmethod
    def process(self, docs: list[ParsedDocument]) -> list[ParsedDocument]: ...


class Chunker(ABC):
    """Splits a parsed document into chunks. Must be deterministic: incremental
    indexing assumes the same input always yields the same chunks.

    Dependency injection: a chunker with an ``embedder`` attribute set to ``None``
    (e.g. a semantic chunker) gets the pipeline's embedder before chunking."""

    @abstractmethod
    def chunk(self, doc: ParsedDocument) -> list[Chunk]: ...


class Enricher(ABC):
    """Adds metadata (and optionally extra searchable text) to chunks.

    Return the chunks to index: the same list mutated in place, or a new list
    (filtered, or with extra chunks). An enricher with an ``llm`` attribute set to
    ``None`` gets the pipeline's LLM client before enriching."""

    @abstractmethod
    def enrich(self, chunks: list[Chunk]) -> list[Chunk]: ...


class Embedder(ABC):
    name: str = "embedder"
    dim: int = 0

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return float32 array (n, dim), L2-normalised."""

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        """Return candidates re-sorted, with ``scores['rerank']`` set and ``score`` updated."""


class LLMClient(ABC):
    model: str = ""

    @abstractmethod
    def complete(self, system: str, prompt: str, max_tokens: int = 800, temperature: float = 0.0) -> LLMResponse: ...


class VectorStore(ABC):
    """Versioned chunk store.

    Writes always go to a *staging* version; readers only see the *active*
    version. ``activate`` flips the pointer atomically, so queries never see a
    half-built index. Unchanged documents are carried into a new version with
    ``copy_docs`` (vectors included - no re-embedding).
    """

    # --- versions -------------------------------------------------------
    @abstractmethod
    def create_version(self, dim: int, fingerprint: str, note: str = "") -> str: ...

    @abstractmethod
    def activate(self, version: str) -> None: ...

    @abstractmethod
    def active_version(self) -> str | None: ...

    @abstractmethod
    def list_versions(self) -> list[dict[str, Any]]: ...

    @abstractmethod
    def drop_version(self, version: str) -> None: ...

    # --- writes (to a given version) -----------------------------------
    @abstractmethod
    def upsert_document(
        self,
        version: str,
        doc_id: str,
        uri: str,
        content_hash: str,
        source: str,
        metadata: dict[str, Any],
        chunks: list[Chunk],
    ) -> None:
        """Replace all chunks of ``doc_id`` in ``version``. Chunks carry embeddings."""

    @abstractmethod
    def copy_docs(self, src_version: str, dst_version: str, doc_ids: Iterable[str]) -> int: ...

    # --- reads ----------------------------------------------------------
    @abstractmethod
    def documents(self, version: str | None = None) -> list[dict[str, Any]]:
        """[{doc_id, uri, content_hash, source, metadata, n_chunks}]"""

    @abstractmethod
    def chunks(
        self, version: str | None = None, doc_id: str | None = None, with_embeddings: bool = False
    ) -> list[Chunk]: ...

    @abstractmethod
    def search(
        self, query_vec: np.ndarray, k: int, filters: dict[str, Any] | None = None, version: str | None = None
    ) -> list[ScoredChunk]: ...

    # --- embedding cache (keyed by embedder name + chunk text hash) -----
    @abstractmethod
    def cache_get(self, model: str, text_hashes: Sequence[str]) -> dict[str, list[float]]: ...

    @abstractmethod
    def cache_put(self, model: str, items: dict[str, list[float]]) -> None: ...

    # --- run bookkeeping (resumable ingest) -----------------------------
    @abstractmethod
    def save_run(self, run: dict[str, Any]) -> None: ...

    @abstractmethod
    def load_runs(self) -> list[dict[str, Any]]: ...

    def close(self) -> None:  # noqa: B027 - optional hook, deliberately not abstract
        pass


FILTER_OPS = frozenset({"$eq", "$ne", "$in", "$nin", "$gt", "$gte", "$lt", "$lte"})


def validate_filters(filters: dict[str, Any] | None) -> None:
    """Reject filters that would silently match everything (a typo'd operator) or crash."""
    from .errors import ConfigError

    for key, cond in (filters or {}).items():
        if not isinstance(cond, dict):
            continue
        for op, arg in cond.items():
            if op not in FILTER_OPS:
                raise ConfigError(
                    f"filter on {key!r}: unknown operator {op!r}; use one of {', '.join(sorted(FILTER_OPS))}"
                )
            if op in ("$in", "$nin") and not isinstance(arg, (list, tuple, set)):
                raise ConfigError(f"filter on {key!r}: {op} needs a list, got {type(arg).__name__}")


def match_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    """Shared metadata filter semantics used by every store and BM25.

    ``{"lang": "en"}`` equality; ``{"year": {"$gte": 2020}}``; ``{"tag": {"$in": [...]}}``;
    also ``$eq``, ``$ne``, ``$nin``, ``$lt``, ``$lte``, ``$gt``. A key missing from metadata
    never matches. Call :func:`validate_filters` first: unknown operators are errors.
    """
    if not filters:
        return True
    for key, cond in filters.items():
        if key not in metadata:
            return False
        val = metadata[key]
        if isinstance(cond, dict):
            for op, arg in cond.items():
                if op == "$eq" and val != arg:
                    return False
                if op == "$in" and val not in arg:
                    return False
                if op == "$nin" and val in arg:
                    return False
                if op == "$ne" and val == arg:
                    return False
                try:
                    if op == "$gt" and not val > arg:
                        return False
                    if op == "$gte" and not val >= arg:
                        return False
                    if op == "$lt" and not val < arg:
                        return False
                    if op == "$lte" and not val <= arg:
                        return False
                except TypeError:
                    return False
        elif isinstance(val, list):
            if cond not in val:
                return False
        elif val != cond:
            return False
    return True
