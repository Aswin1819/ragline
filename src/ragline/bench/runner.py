"""Grid benchmark runner: datasets x chunkers x retrieval modes x rerank.

How a run works
---------------
1. Load each dataset (download on first use, deterministic subsampling).
2. For every chunker, ingest the dataset **once** into its own state dir
   ``bench/cache/<dataset>-<corpus hash>/<chunker>/``. Ingest is incremental,
   so re-running the benchmark re-uses the index (and the embedding cache)
   unless the corpus subset, parser, chunker or embedder changed.
3. Against that one index, evaluate every retrieval cell
   ``mode in {dense, bm25, hybrid}`` x ``rerank in {off, on}``. All pipelines
   share one loaded embedder, reranker and LLM, so a 3x3x2 grid loads each
   model exactly once.
4. Per query: retrieve ``depth`` chunks (default 30), map them to judged
   units (documents for BEIR, evidence pages for FinanceBench - see
   :mod:`.metrics`), compute recall@5/10, nDCG@10, MRR@10, precision@k; time
   the call with ``perf_counter``. The first ``warmup`` queries of each cell
   run untimed so lazy initialisation (BM25 index build, model warm-up) does
   not pollute p95.
5. Answer quality (slow, possibly paid): only on ``answers.n_queries`` seeded
   queries and only for selected cells - by default the best retrieval cell
   (highest nDCG@10) and the dense/no-rerank baseline with the same chunker.
   Each answer is scored by :class:`~ragline.bench.judge.Judge`.
6. Write ``bench/results/<name>.json`` (served by the API at ``/api/bench``)
   and render ``bench/RESULTS.md``.

Real vs fake components
-----------------------
The config chooses each component. ``LLM_PROVIDER`` picks how a ``claude``
LLM or judge is served: ``anthropic`` (API key), ``claude_code`` (the local
Claude Code CLI and the user's subscription login) or ``fake``. When the chosen
transport is unavailable (no key, CLI not signed in) the run falls back to the
``fake`` LLM *and the results say so* (``components.*.fallback``) - a missing
credential must never silently turn into "Claude-graded" numbers.

Real LLM calls are capped per run by ``answers.max_llm_calls`` (default 50):
``n_queries`` is lowered to fit the cap, and a hard counter stops answer
evaluation if retries would exceed it. ``--answers-only`` re-runs just the
answer stage against an existing results file, so real-LLM numbers can be
added without repeating hours of retrieval evaluation.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from . import metrics as M
from .datasets import Dataset, apply_max_queries, load_beir_folder, load_dataset
from .judge import Judge, summarize

# ------------------------------------------------------------------ config ---


class DatasetSpec(BaseModel):
    """One dataset entry. Unknown keys go to the loader (e.g. ``max_corpus_docs``, ``max_docs``)."""

    model_config = ConfigDict(extra="allow")
    name: str
    path: str | None = None  # a local BEIR-layout folder instead of a download
    max_queries: int | None = None
    chunkers: list[str] | None = None  # subset of BenchConfig.chunkers (default: all)

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class AnswerSpec(BaseModel):
    enabled: bool = True
    n_queries: int = 10
    # "auto" = best retrieval cell + dense/no-rerank baseline; or explicit cells:
    # [{chunker: recursive, mode: hybrid, rerank: true}, ...]
    cells: str | list[dict[str, Any]] = "auto"
    datasets: list[str] | None = None  # default: all
    max_contexts: int = 6
    max_llm_calls: int | None = 50  # cap on real (non-fake) LLM calls per run, answers + judge + probes


class BenchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = "bench"
    seed: int = 13
    data_dir: str = "../../data"
    cache_dir: str = "../cache"
    results_dir: str = "../results"
    report_path: str | None = "../RESULTS.md"
    datasets: list[DatasetSpec]
    chunkers: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: {"recursive": {"type": "recursive", "chunk_size": 800, "chunk_overlap": 100}}
    )
    modes: list[str] = Field(default_factory=lambda: ["dense", "bm25", "hybrid"])
    rerank: list[bool] = Field(default_factory=lambda: [False, True])
    embedder: dict[str, Any] = Field(
        default_factory=lambda: {"type": "sentence-transformers", "model": "sentence-transformers/all-MiniLM-L6-v2"}
    )
    reranker: dict[str, Any] = Field(
        default_factory=lambda: {"type": "cross-encoder", "model": "cross-encoder/ms-marco-MiniLM-L-6-v2"}
    )
    llm: dict[str, Any] = Field(default_factory=lambda: {"type": "fake"})
    judge_llm: dict[str, Any] | None = None  # default: same as llm
    parser: dict[str, Any] = Field(default_factory=lambda: {"type": "auto"})
    cleaners: list[dict[str, Any]] = Field(default_factory=lambda: [{"type": "normalize"}])
    depth: int = 30  # chunks retrieved per query (>= metric cutoff, see metrics.chunks_to_docs)
    candidates: int = 50  # per-retriever depth before fusion/rerank
    rerank_top_n: int = 30  # fused candidates rescored by the cross-encoder
    warmup: int = 2
    batch_size: int = 64
    answers: AnswerSpec = Field(default_factory=AnswerSpec)


def load_bench_config(path: str | Path) -> tuple[BenchConfig, Path]:
    """Parse a bench YAML; returns the config and the directory relative paths resolve against."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return BenchConfig.model_validate(data), path.resolve().parent


def _resolve(base: Path, p: str) -> Path:
    q = Path(os.path.expandvars(p)).expanduser()
    return q if q.is_absolute() else (base / q).resolve()


# ------------------------------------------------------------- components ---


@dataclass
class Components:
    embedder: Any
    reranker: Any
    llm: Any
    judge_llm: Any
    info: dict[str, Any] = field(default_factory=dict)


class LLMBudgetExceeded(RuntimeError):
    """Raised by :class:`BudgetedLLM` once a run has used its real-LLM call budget."""


class BudgetedLLM:
    """Wraps a real LLM and counts calls against a budget shared by answers and judge."""

    def __init__(self, inner: Any, budget: dict[str, int]) -> None:
        self.inner = inner
        self.budget = budget
        self.model = getattr(inner, "model", "?")

    def complete(self, *args: Any, **kwargs: Any) -> Any:
        if self.budget["used"] >= self.budget["max"]:
            raise LLMBudgetExceeded(f"real-LLM call budget of {self.budget['max']} used up")
        self.budget["used"] += 1
        return self.inner.complete(*args, **kwargs)


_PROBE_SYSTEM = "You are a connectivity check. Reply with exactly: OK"


def _make_llm(
    spec: dict[str, Any],
    role: str,
    info: dict[str, Any],
    budget: dict[str, int] | None = None,
    probed: dict[str, str] | None = None,
) -> Any:
    from ..generation.claude_code import ClaudeCodeError, resolve_llm_spec
    from ..registry import create

    requested = dict(spec)
    spec = resolve_llm_spec(spec)
    kind = spec.pop("type")
    entry: dict[str, Any] = {**requested, "provider": kind}

    def fallback(reason: str) -> Any:
        entry["fallback"] = f"fake ({reason})"
        info[role] = entry
        return create("llm", "fake")

    if kind == "fake":
        if requested.get("type") != "fake":
            return fallback("LLM_PROVIDER=fake")
        info[role] = entry
        return create("llm", "fake")
    if kind == "claude" and not os.environ.get("ANTHROPIC_API_KEY"):
        return fallback("ANTHROPIC_API_KEY not set")
    try:
        obj = create("llm", kind, **spec)
    except ClaudeCodeError as e:
        return fallback(str(e))
    if budget is not None:
        obj = BudgetedLLM(obj, budget)
    if kind == "claude-code":
        # one cheap call proves the CLI login works before the run depends on it
        key = kind  # one login serves every model
        if probed is not None and key in probed:
            err = probed[key]
        else:
            try:
                obj.complete(_PROBE_SYSTEM, "ping", max_tokens=5)
                err = ""
            except ClaudeCodeError as e:
                err = str(e)
            if probed is not None:
                probed[key] = err
        if err:
            return fallback(f"Claude Code unavailable: {err[:200]}")
    entry["model"] = getattr(obj, "model", spec.get("model", kind))
    info[role] = entry
    return obj


def build_components(cfg: BenchConfig, need_rerank: bool, need_llm: bool) -> Components:
    """Instantiate each model once for the whole grid."""
    from ..registry import create

    info: dict[str, Any] = {}
    e = dict(cfg.embedder)
    embedder = create("embedder", e.pop("type"), **e)
    info["embedder"] = {**cfg.embedder, "dim": getattr(embedder, "dim", None)}
    reranker = None
    if need_rerank:
        r = dict(cfg.reranker)
        reranker = create("reranker", r.pop("type"), **r)
        info["reranker"] = dict(cfg.reranker)
    llm = judge_llm = None
    if need_llm:
        budget = {"used": 0, "max": cfg.answers.max_llm_calls or 10**9}
        probed: dict[str, str] = {}
        llm = _make_llm(cfg.llm, "llm", info, budget, probed)
        judge_llm = _make_llm(cfg.judge_llm or cfg.llm, "judge_llm", info, budget, probed)
        info["llm_budget"] = budget
    return Components(embedder, reranker, llm, judge_llm, info)


def _is_real(llm: Any) -> bool:
    return llm is not None and "fake" not in str(getattr(llm, "model", "fake")).lower()


def _fit_answer_budget(cfg: BenchConfig, comps: Components, n_cells: int, log: Any) -> None:
    """Lower ``answers.n_queries`` so answers + judge calls fit the real-LLM budget."""
    budget = comps.info.get("llm_budget")
    if not budget or not cfg.answers.max_llm_calls or not n_cells:
        return
    per_q = int(_is_real(comps.llm)) + int(_is_real(comps.judge_llm))
    if not per_q:
        return
    left = budget["max"] - budget["used"]
    fit = max(1, left // (per_q * n_cells))
    if fit < cfg.answers.n_queries:
        log(
            f"[bench] answers: {cfg.answers.n_queries} -> {fit} queries per cell to stay within "
            f"{cfg.answers.max_llm_calls} real LLM calls ({n_cells} cells, {per_q} call(s) per query)"
        )
        cfg.answers.n_queries = fit


def _pipeline_config(cfg: BenchConfig, ds: Dataset, chunker_name: str, state_dir: Path) -> Any:
    from ..config import PipelineConfig

    return PipelineConfig.model_validate(
        {
            "name": f"bench-{ds.name}-{chunker_name}",
            "state_dir": str(state_dir),
            "sources": [ds.source],
            "parser": cfg.parser,
            "cleaners": cfg.cleaners,
            "chunker": cfg.chunkers[chunker_name],
            "embedder": cfg.embedder,
            "store": {"type": "local", "path": str(state_dir / "index.sqlite")},
            "retrieval": {"mode": "dense", "k": cfg.depth, "candidates": cfg.candidates},
            "rerank": {"enabled": False, "top_n": cfg.rerank_top_n, **cfg.reranker},
            "generation": {"llm": {"type": "fake"}, "max_contexts": cfg.answers.max_contexts},  # LLM is injected
            "runtime": {"trace": "off", "batch_size": cfg.batch_size},
        }
    )


def _portable(source: dict[str, Any]) -> dict[str, Any]:
    """The source spec without machine-specific path prefixes.

    Moving ``data/`` (or reaching it through a junction) must not change the
    cache key, or every index is rebuilt from scratch. The last three path parts
    (e.g. ``beir/scifact/corpus.jsonl``) still tell datasets apart.
    """
    out = dict(source)
    for k, v in source.items():
        if isinstance(v, str) and k.endswith("path"):
            out[k] = "/".join(v.replace("\\", "/").rstrip("/").split("/")[-3:])
    return out


def _corpus_key(ds: Dataset, cfg: BenchConfig) -> str:
    blob = json.dumps(
        {"source": _portable(ds.source), "parser": cfg.parser, "cleaners": cfg.cleaners, "embedder": cfg.embedder},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:10]


# ---------------------------------------------------------------- scoring ---


def _rank_units(hits: list[Any], level: str) -> list[set[str]]:
    """Ranked items for the metrics: deduped docs (doc level) or chunks->pages (page level)."""
    if level == "doc":
        return [{d} for d in M.chunks_to_docs([h.chunk.doc_id for h in hits])]
    return [M.chunk_units(h.chunk.doc_id, h.chunk.metadata, "page") for h in hits]


def _cell_label(chunker: str, mode: str, rerank: bool) -> str:
    return f"{chunker} / {mode}{' + rerank' if rerank else ''}"


def _env(comp_info: dict[str, Any]) -> dict[str, Any]:
    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "ci": bool(os.environ.get("CI")),
        "anthropic_key": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "llm_provider": os.environ.get("LLM_PROVIDER") or "auto",
    }
    try:
        import torch

        env["torch"] = torch.__version__
        env["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        env["device"] = "cpu"
    try:
        from importlib.metadata import version

        env["ragline"] = version("ragline")
    except Exception:
        pass
    env["components"] = comp_info
    return env


# ----------------------------------------------------------------- runner ---


def _load(spec: DatasetSpec, cfg: BenchConfig, base: Path) -> Dataset:
    data_dir = _resolve(base, cfg.data_dir)
    if spec.path:
        ds = load_beir_folder(
            _resolve(base, spec.path), name=spec.name, max_queries=spec.max_queries, seed=cfg.seed, **spec.params
        )
    elif spec.name == "financebench":
        ds = load_dataset("financebench", data_dir=data_dir, **spec.params)
        ds = apply_max_queries(ds, spec.max_queries, cfg.seed)
    else:
        ds = load_dataset(spec.name, seed=cfg.seed, data_dir=data_dir, max_queries=spec.max_queries, **spec.params)
    return ds


def run_bench(cfg: BenchConfig, base: Path, only: list[str] | None = None, log: Any = print) -> dict[str, Any]:
    """Run the grid and return the results dict (see module docstring)."""
    from ..runtime.pipeline import Pipeline

    specs = [s for s in cfg.datasets if not only or s.name in only]
    if not specs:
        raise ValueError(f"no datasets selected (only={only}); configured: {[s.name for s in cfg.datasets]}")
    for s in specs:
        for c in s.chunkers or []:
            if c not in cfg.chunkers:
                raise ValueError(f"dataset {s.name}: unknown chunker {c!r}")
    comps = build_components(cfg, need_rerank=any(cfg.rerank), need_llm=cfg.answers.enabled)
    judge = Judge(comps.judge_llm) if cfg.answers.enabled else None
    cache_dir = _resolve(base, cfg.cache_dir)
    if judge is not None:
        per_ds = len(cfg.answers.cells) if isinstance(cfg.answers.cells, list) else 2
        n_ans = sum(1 for s in specs if cfg.answers.datasets is None or s.name in cfg.answers.datasets)
        _fit_answer_budget(cfg, comps, per_ds * n_ans, log)

    results: dict[str, Any] = {
        "name": cfg.name,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "env": _env(comps.info),
        "config": cfg.model_dump(),
        "datasets": {},
        "ingest": [],
        "rows": [],
        "answers": [],
        "judge": judge.label if judge else None,
    }
    t_run = time.perf_counter()
    for spec in specs:
        log(f"[bench] === dataset {spec.name} ===")
        ds = _load(spec, cfg, base)
        meta = dict(ds.meta)
        meta.update(n_queries=len(ds.queries), relevance=ds.relevance)
        results["datasets"][ds.name] = meta
        key = _corpus_key(ds, cfg)
        chunkers = spec.chunkers or list(cfg.chunkers)
        qids = list(ds.queries)
        ds_rows: list[dict[str, Any]] = []
        for ch in chunkers:
            state = cache_dir / f"{ds.name}-{key}" / ch
            pcfg = _pipeline_config(cfg, ds, ch, state)
            p = Pipeline(pcfg, embedder=comps.embedder, llm=comps.llm, reranker=comps.reranker)
            try:
                t0 = time.perf_counter()
                rep = p.ingest()
                ingest_s = time.perf_counter() - t0
                st = p.stats()
                results["ingest"].append(
                    {
                        "dataset": ds.name,
                        "chunker": ch,
                        "seconds": round(ingest_s, 2),
                        "status": rep.status,
                        "counts": rep.counts,
                        "n_docs": st["n_docs"],
                        "n_chunks": st["n_chunks"],
                        "stages": rep.stages,
                        "state_dir": state.relative_to(cache_dir).as_posix(),
                    }
                )
                log(
                    f"[bench] {ds.name}/{ch}: ingest {rep.status} in {ingest_s:.1f}s - "
                    f"{st['n_docs']} docs, {st['n_chunks']} chunks ({rep.counts.get('chunks_embedded', 0)} embedded)"
                )
                level = ds.relevance
                if level == "page":
                    probe = p.retrieve(ds.queries[qids[0]], k=5, mode="bm25", rerank=False)
                    if probe and not any(M.page_range(h.chunk.metadata) for h in probe):
                        level = "doc"  # chunker/parser lost page info: score at document level
                        log(f"[bench] {ds.name}/{ch}: chunks carry no page numbers -> doc-level relevance")
                qrels = ds.qrels if level == ds.relevance else {q: M.doc_level_qrels(r) for q, r in ds.qrels.items()}
                for mode in cfg.modes:
                    for rr in cfg.rerank:
                        row = _eval_cell(p, ds, qids, qrels, level, ch, mode, rr, cfg)
                        row["n_chunks"] = st["n_chunks"]
                        ds_rows.append(row)
                        log(
                            f"[bench] {ds.name} | {_cell_label(ch, mode, rr):32s} nDCG@10={row['ndcg@10']:.3f} "
                            f"R@10={row['recall@10']:.3f} p50={row['p50_ms']:.1f}ms p95={row['p95_ms']:.1f}ms"
                        )
            finally:
                p.close()
        results["rows"].extend(ds_rows)

        if judge is not None and (cfg.answers.datasets is None or ds.name in cfg.answers.datasets):
            for cell in _answer_cells(cfg, ds_rows):
                ch = cell["chunker"]
                pcfg = _pipeline_config(cfg, ds, ch, cache_dir / f"{ds.name}-{key}" / ch)
                p = Pipeline(pcfg, embedder=comps.embedder, llm=comps.llm, reranker=comps.reranker)
                try:
                    results["answers"].append(_eval_answers(p, ds, cell, judge, cfg, log))
                finally:
                    p.close()
    results["elapsed_s"] = round(time.perf_counter() - t_run, 1)
    if judge is not None:
        results["judge_usage"] = dict(judge.usage)
    return results


def run_answers_only(
    cfg: BenchConfig, base: Path, previous: dict[str, Any], only: list[str] | None = None, log: Any = print
) -> dict[str, Any]:
    """Re-run only the answer stage, reusing the retrieval rows of an earlier results file.

    Indexes are reopened from the bench cache (an incremental ingest makes
    sure they exist and are current). Answer records, the judge label, the LLM
    components and the judge usage are replaced; retrieval rows are kept.
    """
    from ..runtime.pipeline import Pipeline

    if not cfg.answers.enabled:
        raise ValueError("answers.enabled is false in this config")
    prev_ds = set(previous.get("datasets", {}))
    specs = [
        s
        for s in cfg.datasets
        if (not only or s.name in only)
        and s.name in prev_ds
        and (cfg.answers.datasets is None or s.name in cfg.answers.datasets)
    ]
    if not specs:
        raise ValueError("no dataset is both selected and present in the previous results")
    comps = build_components(cfg, need_rerank=True, need_llm=True)
    judge = Judge(comps.judge_llm)
    n_cells = sum(
        len(_answer_cells(cfg, [r for r in previous.get("rows", []) if r.get("dataset") == s.name])) for s in specs
    )
    _fit_answer_budget(cfg, comps, n_cells, log)
    cache_dir = _resolve(base, cfg.cache_dir)
    t_run = time.perf_counter()
    new_answers: list[dict[str, Any]] = []
    for spec in specs:
        log(f"[bench] === answers only: {spec.name} ===")
        ds = _load(spec, cfg, base)
        key = _corpus_key(ds, cfg)
        rows = [r for r in previous.get("rows", []) if r.get("dataset") == ds.name]
        for cell in _answer_cells(cfg, rows):
            ch = cell["chunker"]
            p = Pipeline(
                _pipeline_config(cfg, ds, ch, cache_dir / f"{ds.name}-{key}" / ch),
                embedder=comps.embedder,
                llm=comps.llm,
                reranker=comps.reranker,
            )
            try:
                p.ingest()  # no-op when the cached index is current
                new_answers.append(_eval_answers(p, ds, cell, judge, cfg, log))
            finally:
                p.close()
    done = {s.name for s in specs}
    out = dict(previous)
    out["answers"] = [a for a in previous.get("answers", []) if a.get("dataset") not in done] + new_answers
    out["judge"] = judge.label
    out["judge_usage"] = dict(judge.usage)
    env = dict(previous.get("env", {}))
    env["components"] = {
        **env.get("components", {}),
        **{k: v for k, v in comps.info.items() if k in ("llm", "judge_llm", "llm_budget")},
    }
    env["llm_provider"] = os.environ.get("LLM_PROVIDER") or "auto"
    out["env"] = env
    out["answers_run"] = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "elapsed_s": round(time.perf_counter() - t_run, 1),
        "datasets": sorted(done),
        "llm_calls": comps.info.get("llm_budget", {}).get("used"),
    }
    return out


def _eval_cell(
    p: Any,
    ds: Dataset,
    qids: list[str],
    qrels: dict[str, dict[str, int]],
    level: str,
    chunker: str,
    mode: str,
    rerank: bool,
    cfg: BenchConfig,
) -> dict[str, Any]:
    for q in qids[: cfg.warmup]:  # untimed warm-up
        p.retrieve(ds.queries[q], k=cfg.depth, mode=mode, rerank=rerank, candidates=cfg.candidates)
    p.cost.reset()
    per_q: list[dict[str, float]] = []
    lat: list[float] = []
    stage_ms: dict[str, float] = {}
    for q in qids:
        t0 = time.perf_counter()
        res = p.retrieve_detailed(ds.queries[q], k=cfg.depth, mode=mode, rerank=rerank, candidates=cfg.candidates)
        lat.append((time.perf_counter() - t0) * 1000)
        for s, v in (res.timings_ms or {}).items():
            stage_ms[s] = stage_ms.get(s, 0.0) + float(v)
        per_q.append(M.evaluate_query(_rank_units(res.results, level), qrels[q], ks=(5, 10)))
    agg = M.mean_metrics(per_q)
    cost = p.cost.snapshot()
    n = len(qids)
    return {
        "dataset": ds.name,
        "chunker": chunker,
        "mode": mode,
        "rerank": rerank,
        **{k: round(v, 4) for k, v in agg.items()},
        **{k: round(v, 2) for k, v in M.latency_summary(lat).items()},
        "stage_ms": {s: round(v / max(n, 1), 2) for s, v in stage_ms.items()},
        "usd_per_query": round(cost["usd"] / max(n, 1), 6),
        "n_queries": n,
        "relevance": level,
    }


def _answer_cells(cfg: BenchConfig, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    if isinstance(cfg.answers.cells, list):
        return [
            {"chunker": c["chunker"], "mode": c["mode"], "rerank": bool(c.get("rerank", False)), "why": "configured"}
            for c in cfg.answers.cells
        ]
    best = max(rows, key=lambda r: (r["ndcg@10"], r["recall@10"], -r["p50_ms"]))
    cells = [{"chunker": best["chunker"], "mode": best["mode"], "rerank": best["rerank"], "why": "best nDCG@10"}]
    base = next((r for r in rows if r["chunker"] == best["chunker"] and r["mode"] == "dense" and not r["rerank"]), None)
    if base is not None and (base["mode"], base["rerank"]) != (best["mode"], best["rerank"]):
        cells.append({"chunker": base["chunker"], "mode": "dense", "rerank": False, "why": "dense baseline"})
    return cells


def _eval_answers(
    p: Any, ds: Dataset, cell: dict[str, Any], judge: Judge, cfg: BenchConfig, log: Any
) -> dict[str, Any]:
    qids = sorted(ds.queries)
    n = min(cfg.answers.n_queries, len(qids))
    picked = sorted(random.Random(cfg.seed + 7).sample(qids, n))
    usage_before = dict(judge.usage)
    p.cost.reset()
    items: list[dict[str, Any]] = []
    jres = []
    lat: list[float] = []
    budget_hit = False
    for q in picked:
        t0 = time.perf_counter()
        try:
            ans = p.answer(ds.queries[q], mode=cell["mode"], rerank=cell["rerank"])
            ms = (time.perf_counter() - t0) * 1000
            jr = judge.evaluate(ans, reference=ds.answers.get(q))
            lat.append(ms)
        except LLMBudgetExceeded as e:
            log(f"[bench] {ds.name} answers: stopping early - {e}")
            budget_hit = True
            break
        jres.append(jr)
        items.append(
            {
                "qid": q,
                "question": ds.queries[q],
                "answer": ans.text,
                "abstained": ans.abstained,
                "reference": ds.answers.get(q),
                "citations": [{"marker": c.marker, "doc_id": c.doc_id, "chunk_id": c.chunk_id} for c in ans.citations],
                "scores": {
                    "faithfulness": jr.faithfulness,
                    "citation_accuracy": jr.citation_accuracy,
                    "correctness": jr.correctness,
                },
                "latency_ms": round(lat[-1], 1),
                "usd": ans.usage.get("usd", 0.0),
            }
        )
    gen_cost = p.cost.snapshot()
    judge_usd = 0.0
    if not judge.heuristic:
        try:
            from ..runtime.observability import llm_cost_usd

            judge_usd = llm_cost_usd(
                judge.label,
                judge.usage["input_tokens"] - usage_before["input_tokens"],
                judge.usage["output_tokens"] - usage_before["output_tokens"],
            )
        except Exception:
            judge_usd = 0.0
    summary = summarize(jres)
    log(
        f"[bench] {ds.name} answers | {_cell_label(cell['chunker'], cell['mode'], cell['rerank'])} "
        f"({cell['why']}): faithfulness={summary['faithfulness']} citation_acc={summary['citation_accuracy']} "
        f"correctness={summary['correctness']} [{judge.label}]"
    )
    return {
        "dataset": ds.name,
        **cell,
        "judge": judge.label,
        "llm": getattr(p.llm, "model", "?"),
        **summary,
        **{k: round(v, 1) for k, v in M.latency_summary(lat).items()},
        "usd_per_query": round(gen_cost["usd"] / max(n, 1), 6),
        "judge_usd_per_query": round(judge_usd / max(n, 1), 6),
        "n_answered": len(items),
        "budget_exhausted": budget_hit,
        "items": items,
    }


# -------------------------------------------------------------------- CLI ---


def merge_results(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Fold a partial (``--only``) run into an earlier results file.

    Datasets in ``new`` replace their rows/answers/ingest records in ``old``;
    other datasets are kept. Lets a memory- or time-constrained machine run the
    grid one dataset at a time and still get one report.
    """
    fresh = set(new.get("datasets", {}))
    merged = dict(new)
    merged["datasets"] = {
        **{k: v for k, v in old.get("datasets", {}).items() if k not in fresh},
        **new.get("datasets", {}),
    }
    for key in ("rows", "answers", "ingest"):
        merged[key] = [r for r in old.get(key, []) if r.get("dataset") not in fresh] + new.get(key, [])
    merged["elapsed_s"] = round(old.get("elapsed_s", 0) + new.get("elapsed_s", 0), 1)
    return merged


def bench_main(
    config_path: str, only: list[str] | None = None, report: bool = True, answers_only: bool = False
) -> Path:
    """Run a bench config, write ``<results_dir>/<name>.json`` (and RESULTS.md); return the JSON path."""
    cfg, base = load_bench_config(config_path)
    out_dir = _resolve(base, cfg.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{cfg.name}.json"
    if answers_only:
        if not out.exists():
            raise FileNotFoundError(f"--answers-only needs an earlier run's results at {out}")
        results = run_answers_only(cfg, base, json.loads(out.read_text(encoding="utf-8")), only=only)
    else:
        results = run_bench(cfg, base, only=only)
    if only and out.exists() and not answers_only:
        results = merge_results(json.loads(out.read_text(encoding="utf-8")), results)
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"[bench] wrote {out}")
    if report and cfg.report_path:
        from .report import write_report

        md = write_report(results, _resolve(base, cfg.report_path))
        print(f"[bench] wrote {md}")
    return out
