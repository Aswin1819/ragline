"""The pipeline runtime: builds components from config and runs ingest / query.

Ingest is **incremental and versioned**:

1. Every connector lists its documents; each raw document gets a content hash.
2. Compared with the *active* index version:
   unchanged hash -> the doc's chunks+vectors are *copied* into the new version
   (no parsing, no embedding); new/changed -> parsed, cleaned, chunked,
   enriched, embedded; missing from the listing -> deleted (not copied).
3. Embeddings are also cached by ``(embedder, sha256(chunk text))``, so an
   edited document only re-embeds the chunks whose text actually changed.
4. All writes go to a *staging* version; ``activate`` swaps it in atomically.
   Queries keep hitting the old version until the swap, and a failed run
   never leaves a half-built index live.
5. Progress is checkpointed per batch. ``ingest(resume=True)`` re-opens the
   last unfinished run's staging version and skips documents already in it.

If the index fingerprint (parser/cleaners/chunker/enrichers/embedder config)
changes, nothing can be copied: every doc is reprocessed (the embedding cache
still helps when only, say, the chunk overlap changed).
"""

from __future__ import annotations

import difflib
import functools
import hashlib
import inspect
import json
import logging
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from .. import registry
from ..config import Component, PipelineConfig, load_config
from ..errors import ConfigError, ConflictError, NotFoundError
from ..generation.answer import generate_answer
from ..interfaces import (
    Chunker,
    Cleaner,
    Connector,
    Embedder,
    Enricher,
    LLMClient,
    Parser,
    Reranker,
    VectorStore,
    validate_filters,
)
from ..parsing.base import ParseError
from ..retrieval.retriever import RetrievalResult, Retriever
from ..retry import with_retries
from ..types import Answer, Chunk, ParsedDocument, RawDocument, ScoredChunk
from .lock import ingest_lock
from .observability import CostTracker, StageMetrics, TrackedEmbedder, TrackedLLM, make_tracer, stage_span

log = logging.getLogger("ragline")
T = TypeVar("T")


def _batched(it: Iterator[T], n: int) -> Iterator[list[T]]:
    batch: list[T] = []
    for x in it:
        batch.append(x)
        if len(batch) >= n:
            yield batch
            batch = []
    if batch:
        yield batch


@dataclass
class IngestReport:
    run_id: str
    version: str
    status: str = "running"
    activated: bool = False
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    fingerprint: str = ""
    resumed: bool = False
    counts: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(
            [
                "seen",
                "added",
                "updated",
                "unchanged",
                "deleted",
                "failed",
                "dropped",
                "chunks_embedded",
                "chunks_reused",
                "chunks_total",
            ],
            0,
        )
    )
    stages: dict[str, dict[str, float]] = field(default_factory=dict)
    cost: dict[str, Any] = field(default_factory=dict)
    errors: list[dict[str, str]] = field(default_factory=list)
    # Documents that were indexed (or dropped) but need a person to look: scanned pages
    # without text, files that came out empty, paragraphs removed as prompt injection.
    warnings: list[dict[str, str]] = field(default_factory=list)
    # Documents a cleaner dropped: doc_id -> [content_hash, kept_doc_id or ""]. Lets the
    # next run keep an unchanged duplicate dropped without re-parsing it.
    dropped: dict[str, list[str]] = field(default_factory=dict)
    embedder: str = ""  # embedding-cache key of the embedder that built the version

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _snippet(text: str, limit: int = 120) -> str:
    """``text`` cut at a word boundary near ``limit`` characters, with an ellipsis if cut."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"


def _page_list(pages: list[int], limit: int = 12) -> str:
    shown = ", ".join(str(p) for p in pages[:limit])
    return shown + (f" and {len(pages) - limit} more" if len(pages) > limit else "")


def _build(kind: str, comp: Component, cfg: PipelineConfig) -> Any:
    params = {
        k: (v.replace("${state_dir}", cfg.state_dir) if isinstance(v, str) else v) for k, v in comp.params.items()
    }
    cls = registry.get(kind, comp.type)
    # Components that keep files (stores, caches) get the pipeline's state dir.
    sig = inspect.signature(cls.__init__)
    if "state_dir" in sig.parameters:
        params.setdefault("state_dir", cfg.state_dir)
    takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    accepted = [n for n, p in sig.parameters.items() if n != "self" and p.kind is not inspect.Parameter.VAR_KEYWORD]
    unknown = [k for k in params if k not in accepted]
    if unknown and not takes_any:
        hints = [
            f"'{k}'" + (f" (did you mean '{m[0]}'?)" if (m := difflib.get_close_matches(k, accepted, 1)) else "")
            for k in unknown
        ]
        raise ConfigError(
            f"{kind} '{comp.type}' does not take {', '.join(hints)}. It takes: {', '.join(accepted) or 'no settings'}."
        )
    return cls(**params)


class Pipeline:
    """Python API. ``Pipeline.from_config("ragline.yaml")`` or ``Pipeline(PipelineConfig(...))``.

    Injected components (embedder/llm/reranker/store) override the config so a
    benchmark grid can share one loaded model across many pipelines.
    """

    def __init__(
        self,
        cfg: PipelineConfig,
        embedder: Embedder | None = None,
        llm: LLMClient | None = None,
        reranker: Reranker | None = None,
        store: VectorStore | None = None,
    ) -> None:
        self.cfg = cfg
        Path(cfg.state_dir).mkdir(parents=True, exist_ok=True)
        self.cost = CostTracker()
        self.tracer = make_tracer(cfg.runtime.trace, cfg.resolve_path(cfg.runtime.trace_path))
        self._embedder = TrackedEmbedder(embedder, self.cost) if embedder else None
        self._llm = TrackedLLM(llm, self.cost, self.tracer) if llm else None
        self._citation_checker: Any = None
        self._reranker = reranker
        self.store: VectorStore = store or _build("store", cfg.store, cfg)
        self._retriever: Retriever | None = None
        self._checked_version: str | None = None

    @classmethod
    def from_config(cls, path: str | Path | None = None, **overrides: Any) -> Pipeline:
        return cls(load_config(path, **overrides))

    # ------------------------------------------------------------ lazy components
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = TrackedEmbedder(_build("embedder", self.cfg.embedder, self.cfg), self.cost)
        return self._embedder

    @property
    def citation_checker(self) -> Any:
        if self._citation_checker is None:
            import ragline.generation.citecheck  # noqa: F401  (registers the checks)

            self._citation_checker = _build("citation_check", self.cfg.generation.citation_check, self.cfg)
        return self._citation_checker

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            from ..generation.claude_code import resolve_llm_spec

            comp = Component(**resolve_llm_spec(self.cfg.generation.llm.model_dump()))
            self._llm = TrackedLLM(_build("llm", comp, self.cfg), self.cost, self.tracer)
        return self._llm

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            rc = self.cfg.rerank
            self._reranker = registry.create("reranker", rc.type, **rc.params)
        return self._reranker

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(self.store, self.embedder)
            self._checked_version = None
        return self._retriever

    def connectors(self) -> list[Connector]:
        return [_build("connector", c, self.cfg) for c in self.cfg.sources]

    # ------------------------------------------------------------ ingest
    def ingest(
        self,
        connectors: list[Connector] | None = None,
        resume: bool = False,
        activate: bool = True,
        full: bool = False,
        allow_mass_delete: bool = False,
    ) -> IngestReport:
        """Run an incremental ingest while holding the index's ingest lock
        (see :mod:`ragline.runtime.lock`); a second ingest raises ConflictError.

        Arguments as for :meth:`_ingest`."""
        with ingest_lock(self.cfg.state_dir):
            return self._ingest(connectors, resume, activate, full, allow_mass_delete)

    def _ingest(
        self,
        connectors: list[Connector] | None = None,
        resume: bool = False,
        activate: bool = True,
        full: bool = False,
        allow_mass_delete: bool = False,
    ) -> IngestReport:
        """Run an incremental ingest. ``full=True`` reprocesses every document
        (use after changing parser/chunker *code*, which the fingerprint can't see);
        the embedding cache still avoids re-embedding identical chunk texts.

        ``connectors`` limits the run to some sources: every document it does not
        list is carried over unchanged (a partial run never deletes; run without
        ``connectors`` to propagate deletions). A run that would delete
        more than ``runtime.max_delete_fraction`` of the live index (an empty
        listing, a renamed folder, a site that is down) is not activated unless
        ``allow_mass_delete`` is set; its version stays staged for inspection."""
        cfg, rt = self.cfg, self.cfg.runtime
        subset = connectors is not None
        fp = cfg.index_fingerprint()
        metrics = StageMetrics()
        self.cost.reset()
        connectors = connectors if connectors is not None else self.connectors()
        if not connectors:
            raise ConfigError("no sources configured: add at least one entry under `sources:`")
        parser: Parser = _build("parser", cfg.parser, cfg)
        cleaners: list[Cleaner] = [_build("cleaner", c, cfg) for c in cfg.cleaners]
        chunker: Chunker = _build("chunker", cfg.chunker, cfg)
        enrichers: list[Enricher] = [_build("enricher", e, cfg) for e in cfg.enrichers]
        # dependency injection for components that need models
        if hasattr(chunker, "embedder") and chunker.embedder is None:
            chunker.embedder = self.embedder
        for e in enrichers:
            if hasattr(e, "llm") and e.llm is None:
                e.llm = self.llm

        active = self.store.active_version()
        active_info = next((v for v in self.store.list_versions() if v["version"] == active), None)
        prev = {d["doc_id"]: d for d in self.store.documents(active)} if active else {}
        reusable = bool(active_info and active_info["fingerprint"] == fp) and not full

        report: IngestReport | None = None
        if resume:
            report = self._find_resumable(fp)
        if report is None:
            version = self.store.create_version(self.embedder.dim, fp, note=f"ingest {cfg.name}")
            report = IngestReport(
                run_id=uuid.uuid4().hex[:12], version=version, fingerprint=fp, embedder=self._embed_cache_key()
            )
        staged = {d["doc_id"]: d["content_hash"] for d in self.store.documents(report.version)}
        prev_dropped = self._dropped_in(active) if reusable else {}
        deferred: list[tuple[RawDocument, str, str]] = []  # (raw, source, kept_id) of earlier drops
        counts = report.counts

        def save() -> None:
            report.stages = metrics.as_dict()
            report.cost = self.cost.snapshot()
            self.store.save_run(report.as_dict())

        save()
        seen: set[str] = set()
        to_copy: list[str] = []
        with self.tracer.start_as_current_span("ragline.ingest") as root:
            root.set_attribute("ragline.version", report.version)
            root.set_attribute("ragline.resumed", report.resumed)
            try:
                for conn in connectors:
                    stream = self._listed(conn, metrics)
                    for batch in _batched(stream, rt.batch_size):
                        work: list[tuple[RawDocument, str]] = []
                        for raw in batch:
                            if raw.doc_id in seen:
                                continue  # same id from two sources: first one wins
                            seen.add(raw.doc_id)
                            counts["seen"] += 1
                            h = raw.content_hash
                            if staged.get(raw.doc_id) == h:
                                continue  # already done by the run we are resuming
                            p = prev.get(raw.doc_id)
                            was_dropped = prev_dropped.get(raw.doc_id)
                            if was_dropped and was_dropped[0] == h:
                                deferred.append((raw, conn.name, was_dropped[1]))
                            elif reusable and p and p["content_hash"] == h:
                                to_copy.append(raw.doc_id)
                                counts["unchanged"] += 1
                            else:
                                work.append((raw, conn.name))
                                counts["updated" if p else "added"] += 1
                        if work:
                            self._process_batch(
                                work, parser, cleaners, chunker, enrichers, report, metrics, prev, reusable
                            )
                        save()  # checkpoint: resumable from here
                if deferred:  # earlier drops: still dropped if their kept twin is unchanged
                    unchanged = set(to_copy)
                    redo: list[tuple[RawDocument, str]] = []
                    for raw, source, kept in deferred:
                        if not kept or kept in unchanged:
                            report.dropped[raw.doc_id] = [raw.content_hash, kept]
                            counts["dropped"] += 1
                        else:
                            redo.append((raw, source))
                            counts["updated"] += 1
                    for part in _batched(iter(redo), rt.batch_size):
                        self._process_batch(part, parser, cleaners, chunker, enrichers, report, metrics, prev, reusable)
                    save()
                if subset:  # a partial run can't tell "deleted" from "another source's": keep them
                    for doc_id in prev:
                        if doc_id not in seen:
                            seen.add(doc_id)
                            if reusable and doc_id not in staged:
                                to_copy.append(doc_id)
                                counts["unchanged"] += 1
                if to_copy:
                    with stage_span(self.tracer, metrics, "copy_unchanged", len(to_copy)):
                        self.store.copy_docs(active, report.version, to_copy)  # type: ignore[arg-type]
                counts["deleted"] = len(set(prev) - seen)
                if activate and prev and not allow_mass_delete:
                    share = counts["deleted"] / len(prev)
                    if share > rt.max_delete_fraction:
                        raise ConflictError(
                            f"this run would delete {counts['deleted']} of {len(prev)} live documents "
                            f"({share:.0%}, limit {rt.max_delete_fraction:.0%}). Check the sources; if the "
                            f"deletions are intended, re-run with --allow-mass-delete. "
                            f"The new version {report.version} was kept staged and not activated."
                        )
                counts["chunks_total"] = sum(d["n_chunks"] for d in self.store.documents(report.version))
                if activate:
                    with stage_span(self.tracer, metrics, "activate", 1):
                        self.store.activate(report.version)
                    report.activated = True
                    self._retriever = None  # BM25 cache is per version; force rebuild
                report.status = "done"
                self._drop_stale_staging(keep=report.version)
            except BaseException as e:
                report.status = "failed"
                report.errors.append({"doc_id": "*", "error": f"{type(e).__name__}: {e}"})
                raise
            finally:
                report.finished_at = time.time()
                save()
        return report

    def _listed(self, conn: Connector, metrics: StageMetrics) -> Iterator[RawDocument]:
        t0 = time.perf_counter()
        n = 0
        for raw in conn.iter_documents():
            n += 1
            yield raw
        metrics.add("load", n, time.perf_counter() - t0)

    def _dropped_in(self, version: str | None) -> dict[str, list[str]]:
        """Drops recorded by the run that built ``version`` (carried forward run to run)."""
        if not version:
            return {}
        run = next(
            (r for r in self.store.load_runs() if r.get("version") == version and r.get("status") == "done"), None
        )
        return dict(run.get("dropped") or {}) if run else {}

    def _find_resumable(self, fp: str) -> IngestReport | None:
        versions = {v["version"]: v for v in self.store.list_versions()}
        for run in self.store.load_runs():
            v = versions.get(run.get("version"))
            if (
                run.get("status") in ("running", "failed")
                and v
                and v["status"] == "staging"
                and run.get("fingerprint") == fp
            ):
                rep = IngestReport(**{k: run[k] for k in IngestReport.__dataclass_fields__ if k in run})
                rep.status, rep.resumed, rep.errors = "running", True, []
                rep.counts = dict.fromkeys(rep.counts, 0)
                log.info("resuming run %s into %s", rep.run_id, rep.version)
                return rep
        return None

    def _process_batch(
        self,
        work: list[tuple[RawDocument, str]],
        parser: Parser,
        cleaners: list[Cleaner],
        chunker: Chunker,
        enrichers: list[Enricher],
        report: IngestReport,
        metrics: StageMetrics,
        prev: dict[str, dict],
        reusable: bool,
    ) -> None:
        rt = self.cfg.runtime
        counts = report.counts
        source_of = {raw.doc_id: src for raw, src in work}
        hash_of = {raw.doc_id: raw.content_hash for raw, _ in work}

        limit = int(rt.max_doc_mb * 1024 * 1024)

        def parse_one(raw: RawDocument) -> ParsedDocument | None:
            try:
                if len(raw.data) > limit:
                    raise ParseError(
                        f"{raw.doc_id}: {len(raw.data) / 2**20:.0f} MB is over the {rt.max_doc_mb:g} MB limit "
                        f"(runtime.max_doc_mb); split the file or raise the limit"
                    )
                doc = with_retries(
                    lambda: parser.parse(raw), rt.max_retries, rt.retry_backoff, f"parse {raw.doc_id}", (ParseError,)
                )
                doc.content_hash = raw.content_hash
                doc.metadata.setdefault("source", source_of[raw.doc_id])
                return doc
            except Exception as e:  # noqa: BLE001 - one bad file must not kill the run
                counts["failed"] += 1
                report.errors.append({"doc_id": raw.doc_id, "error": f"{type(e).__name__}: {e}"})
                log.error("parse failed for %s: %s", raw.doc_id, e)
                return None

        with stage_span(self.tracer, metrics, "parse", len(work)):
            with ThreadPoolExecutor(max_workers=max(rt.concurrency, 1)) as pool:
                docs = [d for d in pool.map(parse_one, [raw for raw, _ in work]) if d is not None]
        failed_ids = {raw.doc_id for raw, _ in work} - {d.doc_id for d in docs}
        # Keep the last good version of a doc whose new revision failed to parse.
        keep_old = [i for i in failed_ids if reusable and i in prev]
        if keep_old:
            self.store.copy_docs(self.store.active_version(), report.version, keep_old)  # type: ignore[arg-type]

        for d in docs:
            if d.metadata.get("hidden_injections_removed"):
                n_hidden = d.metadata["hidden_injections_removed"]
                report.warnings.append(
                    {
                        "doc_id": d.doc_id,
                        "warning": f"removed {n_hidden} hidden HTML element(s) that give instructions to AI "
                        "assistants (possible prompt injection)",
                    }
                )
            missing = d.metadata.get("ocr_needed_pages")
            if missing:
                n = d.metadata.get("pages") or "?"
                why = d.metadata.get("ocr_error") or "OCR found no text"
                report.warnings.append(
                    {
                        "doc_id": d.doc_id,
                        "warning": f"{len(missing)} of {n} pages have no text layer (scanned?) and were not "
                        f"OCR'd: pages {_page_list(missing)} ({why}). See 'OCR for scanned files' in the README.",
                    }
                )

        with stage_span(self.tracer, metrics, "clean", len(docs)):
            before = len(docs)
            for c in cleaners:
                ids_in = {d.doc_id: d.content_hash for d in docs}
                docs = c.process(docs)
                kept_ids = {d.doc_id for d in docs}
                stats = getattr(c, "last_stats", None) or {}
                twins = stats.get("dropped", {})
                for doc_id, removed in (stats.get("injection_removed") or {}).items():
                    report.warnings.append(
                        {
                            "doc_id": doc_id,
                            "warning": f"removed {len(removed)} paragraph(s) that give instructions to AI assistants "
                            f'(possible prompt injection): "{_snippet(removed[0])}"',
                        }
                    )
                for doc_id, content_hash in ids_in.items():
                    if doc_id not in kept_ids:
                        report.dropped[doc_id] = [content_hash, twins.get(doc_id, "")]
                        if not twins.get(doc_id):
                            report.warnings.append(
                                {"doc_id": doc_id, "warning": "no usable text after cleaning, so it is not searchable"}
                            )
            counts["dropped"] += before - len(docs)

        with stage_span(self.tracer, metrics, "chunk", len(docs)) as span:
            per_doc: dict[str, list[Chunk]] = {}
            for d in docs:
                chunks = chunker.chunk(d)
                for ch in chunks:
                    ch.metadata.setdefault("source", d.metadata.get("source"))
                    ch.metadata.setdefault("uri", d.uri)
                per_doc[d.doc_id] = chunks
            all_chunks = [c for cs in per_doc.values() for c in cs]
            span.set_attribute("ragline.chunks", len(all_chunks))

        for e in enrichers:
            with stage_span(self.tracer, metrics, f"enrich.{type(e).__name__}", len(all_chunks)):
                all_chunks = e.enrich(all_chunks)  # may mutate in place, filter or add chunks
        if enrichers:
            regrouped: dict[str, list[Chunk]] = {doc_id: [] for doc_id in per_doc}
            for ch in all_chunks:
                regrouped.setdefault(ch.doc_id, []).append(ch)
            per_doc = regrouped

        with stage_span(self.tracer, metrics, "embed", len(all_chunks)) as span:
            reused = self._embed(all_chunks)
            counts["chunks_reused"] += reused
            counts["chunks_embedded"] += len(all_chunks) - reused
            span.set_attribute("ragline.cache_hits", reused)

        with stage_span(self.tracer, metrics, "index", len(per_doc)):
            for d in docs:
                self.store.upsert_document(
                    report.version,
                    d.doc_id,
                    d.uri,
                    hash_of[d.doc_id],
                    source_of[d.doc_id],
                    d.metadata,
                    per_doc[d.doc_id],
                )

    def _embed_cache_key(self) -> str:
        """Embedding-cache namespace: the model name plus a hash of every embedder
        parameter (prefixes, sequence length, endpoint...), so changing any of them
        can never reuse vectors computed under the old settings."""
        params = json.dumps(self.cfg.embedder.model_dump(), sort_keys=True, default=str)
        return f"{self.embedder.name}#{hashlib.sha256(params.encode()).hexdigest()[:12]}"

    def activate(self, version: str) -> None:
        """Make ``version`` live (rollback, or publishing a ``--no-activate`` run).

        Only finished versions qualify: one that was live before, or a staging
        version whose ingest run completed. A failed or still-running run's
        staging version is refused, so a half-built index can never go live."""
        info = next((v for v in self.store.list_versions() if v["version"] == version), None)
        if info is None:
            raise NotFoundError(f"unknown version {version!r}; see `ragline versions`")
        if info["status"] == "staging":
            run = next((r for r in self.store.load_runs() if r.get("version") == version), None)
            if not run or run.get("status") != "done":
                state = run.get("status", "unknown") if run else "unknown"
                raise ConflictError(
                    f"version {version} comes from an ingest that is {state}; only finished versions can be activated"
                )
        self.store.activate(version)
        self._retriever = None

    def _check_index_embedder(self) -> None:
        """Dense search needs query vectors from the embedder that built the index.
        After an embedder change, refuse until re-ingested instead of failing with a
        shape error (different dimension) or returning silent nonsense (same one)."""
        active = self.store.active_version()
        if not active or self._checked_version == active:
            return
        info = next((v for v in self.store.list_versions() if v["version"] == active), None)
        run = next((x for x in self.store.load_runs() if x.get("version") == active), None)
        built_with = (run or {}).get("embedder", "")
        if info and info.get("dim") and info["dim"] != self.embedder.dim:
            raise ConflictError(
                f"the active index ({active}) holds {info['dim']}-d vectors but the configured embedder makes "
                f"{self.embedder.dim}-d ones; run `ragline ingest` to rebuild it, or use mode bm25"
            )
        if built_with and built_with != self._embed_cache_key():
            raise ConflictError(
                f"the active index ({active}) was built with a different embedder configuration "
                f"({built_with.split('#')[0]}); run `ragline ingest` to rebuild it, or use mode bm25"
            )
        self._checked_version = active

    def _drop_stale_staging(self, keep: str) -> None:
        """After a successful ingest, drop staging versions left by failed runs
        (superseded) and all but the newest finished-but-unpublished one."""
        runs = {r.get("version"): r.get("status") for r in self.store.load_runs()}
        staging = [v for v in self.store.list_versions() if v["status"] == "staging" and v["version"] != keep]
        unpublished = 0
        for v in staging:  # newest first
            status = runs.get(v["version"])
            if status == "failed":
                self.store.drop_version(v["version"])
            elif status == "done":
                unpublished += 1
                if unpublished > 1:
                    self.store.drop_version(v["version"])

    def _embed(self, chunks: list[Chunk]) -> int:
        """Fill ``chunk.embedding``; returns how many came from the cache."""
        if not chunks:
            return 0
        rt, model = self.cfg.runtime, self._embed_cache_key()
        hashes = [c.text_hash for c in chunks]
        cached = self.store.cache_get(model, list(set(hashes)))
        missing = sorted({h for h in hashes if h not in cached})
        text_of = {c.text_hash: c.text for c in chunks}
        fresh: dict[str, list[float]] = {}
        for i in range(0, len(missing), rt.batch_size):
            part = missing[i : i + rt.batch_size]
            vecs = with_retries(
                functools.partial(self.embedder.embed_documents, [text_of[h] for h in part]),
                rt.max_retries,
                rt.retry_backoff,
                "embed batch",
            )
            fresh.update({h: v.tolist() for h, v in zip(part, vecs)})
        if fresh:
            self.store.cache_put(model, fresh)
        cached.update(fresh)
        reused = 0
        for c, h in zip(chunks, hashes):
            c.embedding = cached[h]
            reused += h not in fresh
        return reused

    # ------------------------------------------------------------ query
    def retrieve_detailed(
        self,
        query: str,
        k: int | None = None,
        mode: str | None = None,
        rerank: bool | None = None,
        filters: dict[str, Any] | None = None,
        candidates: int | None = None,
    ) -> RetrievalResult:
        r = self.cfg.retrieval
        do_rerank = self.cfg.rerank.enabled if rerank is None else rerank
        mode = mode or r.mode
        if mode not in ("dense", "bm25", "hybrid"):
            raise ConfigError(f"unknown retrieval mode {mode!r}; use dense, bm25 or hybrid")
        merged_filters = {**r.filters, **(filters or {})}
        validate_filters(merged_filters)
        if mode != "bm25":
            self._check_index_embedder()
        if do_rerank:
            self.retriever.reranker = self.reranker
        with stage_span(self.tracer, None, "retrieve", 1, mode=mode, rerank=do_rerank, query_len=len(query)):
            return self.retriever.retrieve(
                query,
                k=k or r.k,
                mode=mode,
                candidates=candidates or r.candidates,
                rrf_k=r.rrf_k,
                filters=merged_filters,
                rerank=do_rerank,
                rerank_top_n=self.cfg.rerank.top_n,
            )

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        mode: str | None = None,
        rerank: bool | None = None,
        filters: dict[str, Any] | None = None,
        candidates: int | None = None,
    ) -> list[ScoredChunk]:
        return self.retrieve_detailed(query, k, mode, rerank, filters, candidates).results

    def answer(
        self,
        query: str,
        k: int | None = None,
        mode: str | None = None,
        rerank: bool | None = None,
        filters: dict[str, Any] | None = None,
    ) -> Answer:
        g = self.cfg.generation
        with self.cost.scope() as usd:
            res = self.retrieve_detailed(query, k or g.max_contexts, mode, rerank, filters)
            with stage_span(self.tracer, None, "generate", len(res.results)):
                ans = generate_answer(
                    self.llm,
                    query,
                    res.results[: g.max_contexts],
                    max_tokens=g.max_tokens,
                    min_score=g.min_score,
                    require_citations=g.require_citations,
                    checker=self.citation_checker,
                )
        ans.usage["usd"] = round(usd[0], 6)
        ans.usage["retrieval_ms"] = res.timings_ms
        return ans

    def stats(self) -> dict[str, Any]:
        versions = self.store.list_versions()
        active = self.store.active_version()
        cur = next((v for v in versions if v["version"] == active), None)
        return {
            "active_version": active,
            "versions": versions,
            "n_docs": cur["n_docs"] if cur else 0,
            "n_chunks": cur["n_chunks"] if cur else 0,
            "fingerprint": self.cfg.index_fingerprint(),
            "config": self.cfg.model_dump(),
            "runs": self.store.load_runs()[:20],
        }

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> Pipeline:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
