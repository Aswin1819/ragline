"""Render ``bench/RESULTS.md`` from a results JSON, and the CI quality gate.

The report is generated *only* from the numbers in the results file - every
finding sentence is computed, not hand-written - so it can be regenerated for
any run and never drifts from the data. Findings compare like with like:

* **best vs baseline** - best cell by nDCG@10 vs dense retrieval without
  reranking, using the same chunker as the best cell.
* **retrieval mode** - hybrid / BM25 vs dense, averaged over chunkers, rerank off.
* **reranking** - mean change in nDCG@10 and in p50 latency when the
  cross-encoder is switched on, averaged over (chunker, mode) pairs.
* **chunking** - spread of recall@10 across chunkers at the dataset's best
  (mode, rerank) setting.
* **answer quality** - judged scores of the best cell vs the baseline.

Differences below ``NOISE`` (0.005) are described as "no meaningful
difference": with a few hundred queries smaller deltas are within noise.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

NOISE = 0.005
METRIC_COLS = [
    ("ndcg@10", "nDCG@10"),
    ("recall@5", "R@5"),
    ("recall@10", "R@10"),
    ("mrr@10", "MRR@10"),
    ("precision@5", "P@5"),
]
PRETTY = {"scifact": "SciFact", "fiqa": "FiQA", "financebench": "FinanceBench"}


def _name(ds: str) -> str:
    return PRETTY.get(ds, ds)


def _cell(r: dict[str, Any]) -> str:
    return f"{r['chunker']} / {r['mode']}{' + rerank' if r['rerank'] else ''}"


def _f(x: Any, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x)


def _delta(a: float, b: float) -> str:
    d = b - a
    rel = f", {d / a * 100:+.0f}%" if a > 0 else ""
    return f"{d:+.3f}{rel}"


# --------------------------------------------------------------- findings ---


def _rank_key(r: dict[str, Any]) -> tuple[float, float, float]:
    """Best = highest nDCG@10, then recall@10, then the faster cell (ties are common on easy sets)."""
    return (r["ndcg@10"], r["recall@10"], -r.get("p50_ms", 0.0))


def _rows(results: dict[str, Any], ds: str) -> list[dict[str, Any]]:
    return [r for r in results.get("rows", []) if r["dataset"] == ds]


def findings(results: dict[str, Any]) -> list[str]:
    """Plain-English observations computed from the results."""
    out: list[str] = []
    datasets = list(results.get("datasets", {}))
    for ds in datasets:
        rows = _rows(results, ds)
        if not rows:
            continue
        n = _name(ds)
        best = max(rows, key=_rank_key)
        base = next(
            (r for r in rows if r["chunker"] == best["chunker"] and r["mode"] == "dense" and not r["rerank"]), None
        )
        if base is not None and base is not best:
            d = best["ndcg@10"] - base["ndcg@10"]
            verb = "beat" if d > NOISE else ("matched" if abs(d) <= NOISE else "trailed")
            out.append(
                f"**{n}:** {best['mode']}{' + rerank' if best['rerank'] else ''} ({best['chunker']} chunks) "
                f"{verb} plain dense retrieval by {d:+.3f} nDCG@10 ({base['ndcg@10']:.3f} → "
                f"{best['ndcg@10']:.3f}); recall@10 {base['recall@10']:.3f} → {best['recall@10']:.3f}."
            )
        elif base is best:
            out.append(
                f"**{n}:** plain dense retrieval ({best['chunker']} chunks) was already the best cell "
                f"(nDCG@10 {best['ndcg@10']:.3f})."
            )

        # retrieval modes, rerank off
        def mode_mean(mode: str, rows: list[dict[str, Any]] = rows, key: str = "ndcg@10") -> float | None:
            xs = [r[key] for r in rows if r["mode"] == mode and not r["rerank"]]
            return mean(xs) if xs else None

        dense, bm25, hybrid = mode_mean("dense"), mode_mean("bm25"), mode_mean("hybrid")
        if dense is not None and bm25 is not None:
            winner = "BM25" if bm25 > dense + NOISE else ("dense" if dense > bm25 + NOISE else "neither")
            txt = (
                f"lexical BM25 vs dense embeddings: {bm25:.3f} vs {dense:.3f} nDCG@10 "
                f"({'no meaningful difference' if winner == 'neither' else winner + ' wins'})"
            )
            if hybrid is not None:
                txt += (
                    f"; hybrid RRF fusion scores {hybrid:.3f}, "
                    f"{_delta(max(dense, bm25), hybrid)} vs the better single retriever"
                )
            out.append(f"**{n}:** {txt} (rerank off, mean over chunkers).")

        # reranking effect
        pairs = []
        for r in rows:
            if r["rerank"]:
                off = next(
                    (o for o in rows if not o["rerank"] and o["chunker"] == r["chunker"] and o["mode"] == r["mode"]),
                    None,
                )
                if off:
                    pairs.append((off, r))
        if pairs:
            dn = mean(on["ndcg@10"] - off["ndcg@10"] for off, on in pairs)
            dl = mean(on["p50_ms"] - off["p50_ms"] for off, on in pairs)
            on_ms = mean(on["p50_ms"] for _, on in pairs)
            off_ms = mean(off["p50_ms"] for off, _ in pairs)
            effect = "improved" if dn > NOISE else "hurt" if dn < -NOISE else "did not meaningfully change"
            out.append(
                f"**{n}:** cross-encoder reranking {effect} nDCG@10 ({dn:+.3f} on average) at a cost of "
                f"{dl:+.0f} ms p50 latency per query ({off_ms:.0f} ms → {on_ms:.0f} ms)."
            )

        # chunking effect at the best (mode, rerank)
        same = [r for r in rows if r["mode"] == best["mode"] and r["rerank"] == best["rerank"]]
        if len({r["chunker"] for r in same}) > 1:
            hi = max(same, key=lambda r: r["recall@10"])
            lo = min(same, key=lambda r: r["recall@10"])
            d = hi["recall@10"] - lo["recall@10"]
            if d > NOISE:
                out.append(
                    f"**{n}:** chunking matters: {hi['chunker']} chunks reach recall@10 {hi['recall@10']:.3f} "
                    f"vs {lo['recall@10']:.3f} for {lo['chunker']} ({d:+.3f}) with {_cell(best).split(' / ')[1]}"
                    f" ({hi.get('n_chunks', '?')} vs {lo.get('n_chunks', '?')} chunks)."
                )
            else:
                out.append(
                    f"**{n}:** chunker choice made no meaningful difference to recall@10 "
                    f"(spread {d:.3f}) at {_cell(best).split(' / ')[1]}."
                )

    # answer quality
    for ans_ds in sorted({a["dataset"] for a in results.get("answers", [])}):
        cells: list[dict[str, Any]] = [a for a in results["answers"] if a["dataset"] == ans_ds]
        a_best = next((a for a in cells if a["why"] == "best nDCG@10"), None)
        a_base = next((a for a in cells if a["why"] == "dense baseline"), None)
        judge = cells[0]["judge"]
        if a_best and a_base:
            parts = []
            for key, label in (
                ("faithfulness", "faithfulness"),
                ("citation_accuracy", "citation accuracy"),
                ("correctness", "correctness"),
            ):
                if a_best.get(key) is not None and a_base.get(key) is not None:
                    parts.append(f"{label} {a_base[key]:.2f} → {a_best[key]:.2f}")
            if parts:
                out.append(
                    f"**{_name(ans_ds)} answers** (n={a_best['n']}, judge: {judge}): best retrieval cell vs "
                    f"dense baseline - " + ", ".join(parts) + "."
                )
    return out


# ----------------------------------------------------------------- render ---


def _components_section(results: dict[str, Any]) -> list[str]:
    comps = results.get("env", {}).get("components", {})
    lines = ["## What was real and what was faked", "", "| Component | Used | Real model / API? |", "|---|---|---|"]
    emb = comps.get("embedder", {})
    lines.append(
        f"| Embedder | `{emb.get('type')}` {emb.get('model', '')} | "
        f"{'no - hashing embedder, offline' if emb.get('type') == 'fake' else 'yes, local model on ' + results.get('env', {}).get('device', 'cpu')} |"
    )
    rr = comps.get("reranker")
    if rr:
        lines.append(
            f"| Reranker | `{rr.get('type')}` {rr.get('model', '')} | "
            f"{'no - fake reranker' if rr.get('type') == 'fake' else 'yes, local cross-encoder'} |"
        )
    for role, label in (("llm", "Answer LLM"), ("judge_llm", "Judge")):
        c = comps.get(role)
        if not c:
            continue
        if c.get("fallback"):
            used = f"`{c['type']}` requested → **{c['fallback']}**"
            real = "no"
        else:
            model = c.get("model", "")
            used = f"`{c['type']}`" + (f" {model}" if model and model != c["type"] else "")
            provider = c.get("provider", c["type"])
            real = (
                "no - deterministic offline stub"
                if provider == "fake"
                else "yes, Claude via the local Claude Code CLI (subscription login, no API key)"
                if provider == "claude-code"
                else "yes, Anthropic API"
            )
        lines.append(f"| {label} | {used} | {real} |")
    lines.append("")
    run = results.get("answers_run")
    if run:
        lines.append(
            f"Answer quality was re-run on its own on {run.get('created_at')} "
            f"(`--answers-only`, {run.get('llm_calls')} LLM calls); the retrieval tables come from the "
            "main run."
        )
        lines.append("")
    j = results.get("judge")
    if j:
        lines.append(
            f"Answer-quality scores were produced by **judge: {j}**."
            + (
                " These are token-overlap heuristics, useful only as a smoke test - not model-graded quality."
                if "heuristic" in j
                else ""
            )
        )
        lines.append("")
    lines.append(
        "Retrieval metrics (nDCG, recall, MRR) are exact computations against the datasets' "
        "human relevance judgements and never depend on an LLM."
    )
    return lines


def render_report(results: dict[str, Any]) -> str:
    env = results.get("env", {})
    L: list[str] = [
        f"# Ragline benchmark results — `{results.get('name')}`",
        "",
        f"_Generated from `bench/results/{results.get('name')}.json` on {results.get('created_at')} "
        f"(run took {results.get('elapsed_s', '?')} s). Regenerate with `ragline bench`._",
        "",
    ]

    # summary of best configs
    L += [
        "## Best configuration per dataset",
        "",
        "| Dataset | Best config | nDCG@10 | R@10 | p50 ms | vs dense baseline |",
        "|---|---|---|---|---|---|",
    ]
    for ds in results.get("datasets", {}):
        rows = _rows(results, ds)
        if not rows:
            continue
        best = max(rows, key=_rank_key)
        base = next(
            (r for r in rows if r["chunker"] == best["chunker"] and r["mode"] == "dense" and not r["rerank"]), None
        )
        vs = "(is the baseline)" if base is best else (_delta(base["ndcg@10"], best["ndcg@10"]) if base else "–")
        L.append(
            f"| {_name(ds)} | **{_cell(best)}** | {best['ndcg@10']:.3f} | {best['recall@10']:.3f} | "
            f"{best['p50_ms']:.1f} | {vs} |"
        )
    L.append("")

    f = findings(results)
    if f:
        L += ["## Findings", ""] + [f"- {x}" for x in f] + [""]

    # per-dataset tables
    for ds, meta in results.get("datasets", {}).items():
        rows = sorted(_rows(results, ds), key=_rank_key, reverse=True)
        if not rows:
            continue
        best = rows[0]
        L += [f"## {_name(ds)}", ""]
        L.append(_dataset_blurb(ds, meta, rows))
        L.append("")
        head = "| Config | " + " | ".join(h for _, h in METRIC_COLS) + " | p50 ms | p95 ms | $/query |"
        L += [head, "|" + "---|" * (len(METRIC_COLS) + 4)]
        for r in rows:
            vals = [_f(r.get(k)) for k, _ in METRIC_COLS]
            if r is best:
                vals = [f"**{v}**" for v in vals]
            name = f"**{_cell(r)}** ★" if r is best else _cell(r)
            L.append(
                f"| {name} | " + " | ".join(vals) + f" | {_f(r['p50_ms'], 1)} | {_f(r['p95_ms'], 1)} | "
                f"{r['usd_per_query']:.5f} |"
            )
        L.append("")
        ing = [i for i in results.get("ingest", []) if i["dataset"] == ds]
        if ing:
            L.append(
                "Index per chunker: "
                + "; ".join(f"`{i['chunker']}` {i['n_docs']} docs → {i['n_chunks']} chunks" for i in ing)
                + "."
            )
            L.append("")

    # answers
    if results.get("answers"):
        L += [
            "## Answer quality",
            "",
            "| Dataset | Config | Why | Judge | Faithfulness | Citation acc. | Correctness | Abstain | p50 ms | $/query (gen) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for a in results["answers"]:
            L.append(
                f"| {_name(a['dataset'])} | {_cell(a)} | {a['why']} | {a['judge']} | {_f(a.get('faithfulness'), 2)} | "
                f"{_f(a.get('citation_accuracy'), 2)} | {_f(a.get('correctness'), 2)} | "
                f"{_f(a.get('abstain_rate'), 2)} | {_f(a.get('p50_ms'), 0)} | {a.get('usd_per_query', 0):.4f} |"
            )
        L += [
            "",
            f"Each cell answered n={results['answers'][0]['n']} seeded queries. Faithfulness = share of "
            "claims supported by the retrieved contexts; citation accuracy = share of `[n]` markers whose chunk "
            "supports the sentence; correctness = agreement with the reference answer (FinanceBench only).",
            "",
        ]
        n = results["answers"][0]["n"]
        if n < 10:
            L += [
                f"With n={n} queries per cell (the LLM call budget), one query moves a score by up to "
                f"{1 / n:.2f}: read these as a sanity check that real answers are grounded and cited, "
                "not as a ranking of configurations.",
                "",
            ]
        llm = results.get("env", {}).get("components", {}).get("llm", {})
        if llm.get("provider") == "claude-code" and not llm.get("fallback"):
            L += [
                "$/query shows 0 because Claude Code calls are covered by the subscription login, "
                "not billed per token; the Anthropic API path records real token cost here.",
                "",
            ]

    # environment
    L += [
        "## Environment",
        "",
        f"- Machine: {env.get('processor')} ({env.get('cpu_count')} logical CPUs), {env.get('platform')}, "
        f"device: {env.get('device', 'cpu')}{', CI runner' if env.get('ci') else ''}",
        f"- Python {env.get('python')}"
        + (f", torch {env['torch']}" if env.get("torch") else "")
        + (f", ragline {env['ragline']}" if env.get("ragline") else ""),
        "- Latency is wall-clock per `retrieve()` call (query embedding + search + fusion + rerank), single "
        "process, sequential queries, after warm-up queries; p50/p95 over all queries of the cell.",
        "- Cost per query is what `p.cost` tracked for that cell (local models cost $0).",
        "",
    ]
    cfg = results.get("config", {})
    if cfg:
        L += [
            f"- Grid: chunkers {list(cfg.get('chunkers', {}))} × modes {cfg.get('modes')} × rerank "
            f"{cfg.get('rerank')}; depth {cfg.get('depth')} chunks/query, {cfg.get('candidates')} candidates "
            f"per retriever, rerank top-{cfg.get('rerank_top_n')}.",
            "",
        ]
    L += _components_section(results)
    L += [
        "",
        "## Caveats",
        "",
        "- Subsampled corpora contain every relevant document plus random distractors, which is easier than "
        "the full corpus: compare configurations *within* this report, not with published full-BEIR numbers.",
        "- FinanceBench relevance is page-level: a chunk counts when it comes from the right filing and its page "
        "range overlaps an evidence page. Bigger chunks span more pages, which slightly favours them.",
        "- One run per cell; latency depends on the machine and is indicative only.",
        "",
    ]
    return "\n".join(L)


def _dataset_blurb(ds: str, meta: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    parts = [f"Source: {meta.get('source', '?')}."]
    qt, qu = meta.get("queries_total"), meta.get("queries_used", meta.get("n_queries"))
    parts.append(
        f"Queries: {qu} of {qt}"
        + (f" (seeded sample, seed {meta['seed']})" if qt and qu and qu < qt and "seed" in meta else "")
        + "."
    )
    if ds == "financebench":
        parts.append(
            f"Corpus: {meta.get('corpus_used')} of {meta.get('corpus_total')} filings "
            f"({', '.join(meta.get('docs', []))}; {meta.get('pdf_mb')} MB of PDF), selected "
            f"{meta.get('selection')}."
        )
    elif meta.get("corpus_subsampled"):
        parts.append(
            f"Corpus: {meta['corpus_used']:,} of {meta['corpus_total']:,} documents = all "
            f"{meta['corpus_relevant']:,} relevant to the kept queries + {meta['corpus_distractors']:,} "
            f"seeded random distractors."
        )
    else:
        parts.append(
            f"Corpus: full ({meta.get('corpus_total', '?'):,} documents)."
            if isinstance(meta.get("corpus_total"), int)
            else "Corpus: full."
        )
    levels = {r.get("relevance") for r in rows}
    if "page" in levels:
        parts.append("Relevance: page-level (chunk page range ∩ evidence pages).")
    elif meta.get("relevance") == "page":
        parts.append(
            "Relevance: **document-level** (chunks carried no page numbers, so page-level scoring was not possible)."
        )
    else:
        parts.append("Relevance: document-level (chunks → documents by best chunk).")
    return " ".join(parts)


def write_report(results: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(results), encoding="utf-8")
    return path


# ------------------------------------------------------------------- gate ---


def check_gate(results: dict[str, Any], thresholds: dict[str, Any]) -> list[str]:
    """Return human-readable failures (empty list = pass).

    ``thresholds`` format (``bench/thresholds.yaml``)::

        datasets:
          scifact:
            best_min: {ndcg@10: 0.60}            # best cell must reach this
            cells:
              - {chunker: recursive, mode: hybrid, rerank: false,
                 min: {ndcg@10: 0.55, recall@10: 0.70}, max: {p95_ms: 3000}}
        answers_min: {faithfulness: 0.5}        # optional, every judged cell

    A configured dataset or cell missing from the results is a failure, so the
    gate cannot pass by accidentally running less.
    """
    failures: list[str] = []
    rows = results.get("rows", [])
    for ds, spec in (thresholds.get("datasets") or {}).items():
        drows = [r for r in rows if r["dataset"] == ds]
        if not drows:
            failures.append(f"{ds}: no results")
            continue
        for metric, lo in (spec.get("best_min") or {}).items():
            best = max(r.get(metric, float("-inf")) for r in drows)
            if best < lo:
                failures.append(f"{ds}: best {metric} {best:.4f} < {lo}")
        for cell in spec.get("cells") or []:
            match = [
                r
                for r in drows
                if r["chunker"] == cell["chunker"]
                and r["mode"] == cell["mode"]
                and bool(r["rerank"]) == bool(cell.get("rerank", False))
            ]
            label = f"{ds} [{_cell({**cell, 'rerank': bool(cell.get('rerank', False))})}]"
            if not match:
                failures.append(f"{label}: cell missing from results")
                continue
            r = match[0]
            for metric, lo in (cell.get("min") or {}).items():
                if r.get(metric) is None or r[metric] < lo:
                    failures.append(f"{label}: {metric} {r.get(metric)} < {lo}")
            for metric, hi in (cell.get("max") or {}).items():
                if r.get(metric) is None or r[metric] > hi:
                    failures.append(f"{label}: {metric} {r.get(metric)} > {hi}")
    for metric, lo in (thresholds.get("answers_min") or {}).items():
        for a in results.get("answers", []):
            v = a.get(metric)
            if v is not None and v < lo:
                failures.append(f"answers {a['dataset']} [{_cell(a)}]: {metric} {v} < {lo}")
    return failures


def gate_main(results_path: str | Path, thresholds_path: str | Path) -> int:
    """CLI helper: print gate outcome; return process exit code (0 pass, 1 fail)."""
    results = json.loads(Path(results_path).read_text(encoding="utf-8"))
    thresholds = yaml.safe_load(Path(thresholds_path).read_text(encoding="utf-8")) or {}
    failures = check_gate(results, thresholds)
    if failures:
        print(f"[gate] FAIL ({len(failures)} problem(s)) for {results_path}:")
        for f in failures:
            print(f"[gate]   - {f}")
        return 1
    n = sum(
        len(s.get("cells") or []) + len(s.get("best_min") or {}) for s in (thresholds.get("datasets") or {}).values()
    )
    print(f"[gate] PASS: {n} check(s) against {thresholds_path}")
    return 0
