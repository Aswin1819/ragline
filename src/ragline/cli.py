"""``ragline`` command line: init | ingest | query | answer | eval | bench | serve | ui | versions | rollback."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from .errors import ConfigError, RaglineError

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
    help="Ragline - a declarative, incremental, measurable RAG pipeline engine.",
)
console = Console()
CFG = typer.Option("ragline.yaml", "--config", "-c", help="Pipeline config (YAML).")

SAMPLE_CONFIG = """\
# Ragline pipeline config. Every stage is {type: <registered name>, ...params}.
name: my-docs
state_dir: .ragline            # index, embedding cache, traces (relative to this file)

sources:
  - type: local
    path: ./docs               # PDF, HTML, Markdown, DOCX, TXT
    glob: "**/*"

parser: {type: auto, ocr: true, pdf_tables: true}
cleaners:
  - {type: normalize}
  - {type: injection_guard}       # drops paragraphs that give orders to AI assistants (warns)
  - {type: dedup, near_threshold: 0.9}
chunker: {type: structure, max_chars: 1200, min_chars: 200}
enrichers: []                  # e.g. [{type: keywords}] or [{type: llm, questions: 3}]
embedder: {type: sentence-transformers, model: sentence-transformers/all-MiniLM-L6-v2}
store: {type: local}           # or {type: pgvector, dsn: "${RAGLINE_PG_DSN}"}

retrieval: {mode: hybrid, k: 10, candidates: 50, rrf_k: 60}
rerank: {enabled: true, type: cross-encoder, model: cross-encoder/ms-marco-MiniLM-L-6-v2, top_n: 30}
generation:
  llm: {type: claude, model: claude-sonnet-5-6, effort: low}
  max_contexts: 6
  min_score: -2.0              # abstain without calling the LLM if the best rerank logit is below this

runtime: {batch_size: 64, concurrency: 4, max_retries: 3, trace: file}
"""


def _pipeline(config: str):
    from .runtime.pipeline import Pipeline

    path = Path(config)
    if not path.exists():
        raise typer.BadParameter(f"{config} not found - create one with `ragline init`", param_hint="--config")
    return Pipeline.from_config(path)


def _parse_filters(filters: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in filters:
        if "=" not in f:
            raise typer.BadParameter(f"filter must be key=value or key=<json>, got {f!r}")
        k, v = f.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(message)s")
    # Quiet the Hugging Face hub's Windows-symlink and progress-bar noise in CLI output.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    if not verbose:  # public models need no token; hide the hub's "unauthenticated requests" nag
        os.environ.setdefault("HF_HUB_VERBOSITY", "error")
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        for name in ("huggingface_hub", "sentence_transformers", "transformers"):
            logging.getLogger(name).setLevel(logging.ERROR)


@app.command()
def init(directory: Path = typer.Argument(Path("."))) -> None:
    """Write a starter ragline.yaml."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "ragline.yaml"
    if target.exists():
        raise typer.BadParameter(f"{target} already exists")
    target.write_text(SAMPLE_CONFIG, encoding="utf-8")
    console.print(f"wrote {target}")


@app.command()
def ingest(
    config: str = CFG,
    resume: bool = typer.Option(False, help="Continue the last unfinished run."),
    no_activate: bool = typer.Option(False, help="Build the new version but don't swap it in."),
    full: bool = typer.Option(False, help="Reprocess every document, even unchanged ones."),
    allow_mass_delete: bool = typer.Option(
        False, help="Activate even if the run deletes more than runtime.max_delete_fraction of the live documents."
    ),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Incrementally (re)index all sources into a new version and atomically activate it."""
    with _pipeline(config) as p:
        rep = p.ingest(resume=resume, activate=not no_activate, full=full, allow_mass_delete=allow_mass_delete)
    if as_json:
        print(json.dumps(rep.as_dict(), indent=2, default=str))
        return
    c = rep.counts
    console.print(
        f"[bold]run {rep.run_id}[/] -> version [cyan]{rep.version}[/] "
        f"({'activated' if rep.activated else 'staged'}{', resumed' if rep.resumed else ''})"
    )
    console.print(
        f"docs: seen {c['seen']}  added {c['added']}  updated {c['updated']}  unchanged {c['unchanged']}  "
        f"deleted {c['deleted']}  failed {c['failed']}  dropped {c['dropped']}"
    )
    console.print(
        f"chunks: total {c['chunks_total']}  embedded {c['chunks_embedded']}  reused-from-cache {c['chunks_reused']}"
    )
    t = Table("stage", "items", "seconds", "errors", title="per-stage metrics")
    for name, m in rep.stages.items():
        t.add_row(name, str(int(m["items"])), f"{m['seconds']:.2f}", str(int(m["errors"])))
    console.print(t)
    console.print(f"cost: ${rep.cost.get('usd', 0):.4f}")
    for e in rep.errors[:10]:
        console.print(f"[red]error[/] {e['doc_id']}: {e['error']}")
    for w in rep.warnings[:10]:
        console.print(f"[yellow]warning[/] {w['doc_id']}: {w['warning']}")
    for doc_id, (_, twin) in list(rep.dropped.items())[:10]:
        if twin:
            console.print(f"[dim]skipped {doc_id}: duplicate of {twin}[/]")


@app.command()
def query(
    text: str,
    config: str = CFG,
    k: int = typer.Option(5, "-k"),
    mode: str | None = typer.Option(None, help="dense | bm25 | hybrid"),
    rerank: bool | None = typer.Option(None, "--rerank/--no-rerank"),
    filter: list[str] = typer.Option([], "--filter", "-f", help="key=value (repeatable)"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Retrieve chunks (no LLM)."""
    with _pipeline(config) as p:
        res = p.retrieve_detailed(text, k=k, mode=mode, rerank=rerank, filters=_parse_filters(filter))
    if as_json:
        print(
            json.dumps(
                [
                    {
                        "chunk_id": r.chunk.chunk_id,
                        "doc_id": r.chunk.doc_id,
                        "score": r.score,
                        "scores": r.scores,
                        "text": r.chunk.text,
                    }
                    for r in res.results
                ],
                indent=2,
            )
        )
        return
    for i, r in enumerate(res.results, 1):
        scores = "  ".join(f"{k}={v:.3f}" for k, v in r.scores.items())
        console.print(f"[bold]{i}.[/] [cyan]{r.chunk.chunk_id}[/]  {scores}")
        console.print("   " + r.chunk.text[:300].replace("\n", " "))
    console.print(f"[dim]timings ms: {json.dumps({k: round(v, 1) for k, v in res.timings_ms.items()})}[/]")


@app.command()
def answer(
    question: str,
    config: str = CFG,
    k: int = typer.Option(6, "-k"),
    mode: str | None = typer.Option(None),
    rerank: bool | None = typer.Option(None, "--rerank/--no-rerank"),
    llm: str | None = typer.Option(None, help="Override generation.llm.type, e.g. 'fake' for offline."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Retrieve, then answer with citations (Claude by default) - or abstain."""
    with _pipeline(config) as p:
        if llm:
            from .config import Component

            p.cfg.generation.llm = Component(type=llm)  # drop provider-specific params
        try:
            a = p.answer(question, k=k, mode=mode, rerank=rerank)
        except RaglineError:
            raise  # bad config or arguments: printed by main() like any other user error
        except Exception as e:  # the LLM call itself (credentials, timeout, network, rate limit)
            msg = str(e) if isinstance(e, RuntimeError) else f"answer generation failed: {type(e).__name__}: {e}"
            console.print(f"[red]{msg}[/]")
            raise typer.Exit(2) from e
    if as_json:
        from .api.app import answer_json

        print(json.dumps(answer_json(a), indent=2, default=str))
        return
    console.print(("[yellow]ABSTAINED[/] " + a.abstain_reason + "\n") if a.abstained else "", end="")
    console.print(a.text)
    for c in a.citations:
        console.print(f"  [{c.marker}] {c.chunk_id}")
    usage = {k: ({n: round(x, 1) for n, x in v.items()} if isinstance(v, dict) else v) for k, v in a.usage.items()}
    console.print(f"[dim]{json.dumps(usage, default=str)}[/]")


@app.command("eval")
def eval_cmd(
    queries: Path = typer.Argument(..., help="JSONL: {query, relevant: [doc_id,...]}"),
    config: str = CFG,
    k: int = typer.Option(10, "-k"),
    modes: str = typer.Option("dense,bm25,hybrid"),
    rerank: bool = typer.Option(True),
) -> None:
    """Evaluate retrieval on your own labelled queries (recall@k, nDCG@10, MRR) for each mode."""
    from .bench.metrics import chunks_to_docs, evaluate_query, mean_metrics

    rows = [json.loads(line) for line in queries.read_text(encoding="utf-8").splitlines() if line.strip()]
    # A question with no relevant document ("must refuse") has nothing to retrieve: scoring it
    # would count as a miss and pull every mode's recall down by the same amount.
    skipped = sum(1 for r in rows if not r.get("relevant"))
    rows = [r for r in rows if r.get("relevant")]
    if not rows:
        raise ConfigError(f"{queries.name}: no question lists a relevant document")
    if skipped:
        console.print(f"[dim]skipped {skipped} question(s) with no relevant document (refusal checks)[/]")
    qrels = {str(i): {d: 1 for d in r["relevant"]} for i, r in enumerate(rows)}
    t = Table("mode", "rerank", f"recall@{k}", "ndcg@10", f"mrr@{k}", "p50 ms")
    with _pipeline(config) as p:
        for mode in modes.split(","):
            for rr in [False, True] if rerank else [False]:
                per_q, lat = [], []
                for i, r in enumerate(rows):
                    # over-fetch chunks, then rank documents by their best chunk
                    res = p.retrieve_detailed(r["query"], k=max(k, 10) * 3, mode=mode, rerank=rr)
                    ranking = chunks_to_docs([sc.chunk.doc_id for sc in res.results])
                    per_q.append(evaluate_query(ranking, qrels[str(i)], ks=(k,)))
                    lat.append(res.timings_ms["total"])
                m = mean_metrics(per_q)
                lat.sort()
                t.add_row(
                    mode,
                    str(rr),
                    f"{m[f'recall@{k}']:.3f}",
                    f"{m['ndcg@10']:.3f}",
                    f"{m[f'mrr@{k}']:.3f}",
                    f"{lat[len(lat) // 2]:.0f}",
                )
    console.print(t)


@app.command()
def bench(
    config: Path = typer.Argument(Path("bench/configs/full.yaml")),
    only: list[str] = typer.Option([], help="Restrict to these datasets."),
    gate: Path | None = typer.Option(None, help="Thresholds YAML: exit 1 if the results miss them."),
    results: Path | None = typer.Option(None, help="With --gate: check this results JSON instead of running."),
    answers_only: bool = typer.Option(
        False, "--answers-only", help="Re-run only answers + judge against the existing results."
    ),
) -> None:
    """Run the benchmark grid (chunkers x retrieval modes x rerank) and write bench/RESULTS.md."""
    from .bench.report import gate_main
    from .bench.runner import bench_main

    out = results if (gate and results) else bench_main(str(config), only=only or None, answers_only=answers_only)
    console.print(f"results: {out}")
    if gate:
        raise typer.Exit(gate_main(str(out), str(gate)))


@app.command()
def serve(config: str = CFG, host: str = "127.0.0.1", port: int = 8107) -> None:
    """Run the FastAPI service (UI also available at /ui)."""
    import uvicorn

    from .api.app import create_app

    uvicorn.run(create_app(_pipeline(config), close_on_shutdown=True), host=host, port=port)


@app.command()
def ui(host: str = "127.0.0.1", port: int = 3107, api: str = "http://127.0.0.1:8107") -> None:
    """Serve the inspection UI on its own port, talking to the API at --api."""
    import uvicorn

    from .api.app import create_ui_app

    uvicorn.run(create_ui_app(api), host=host, port=port)


@app.command()
def versions(config: str = CFG) -> None:
    """List index versions."""
    with _pipeline(config) as p:
        # The id is what `ragline rollback` takes, so it is never cut; long notes and
        # fingerprints give way instead (a narrow terminal used to show "v20261226-112…").
        t = Table("version", "status", "docs", "chunks", "fingerprint", "note")
        t.columns[0].no_wrap = True
        t.columns[0].min_width = 23
        t.columns[4].max_width = 12
        for v in p.store.list_versions():
            t.add_row(
                v["version"], v["status"], str(v["n_docs"]), str(v["n_chunks"]), v["fingerprint"], v["note"] or ""
            )
        console.print(t)


@app.command()
def components() -> None:
    """List every registered component per stage (built-ins and installed plugins)."""
    from . import registry

    t = Table("stage", "types you can use in a config")
    for kind in sorted(registry._BUILTIN_MODULES):
        try:
            names = registry.available(kind)
        except ImportError as e:  # a built-in module needs an optional extra
            names = [f"(needs an extra: {e.name or e})"]
        t.add_row(kind, ", ".join(names))
    console.print(t)


@app.command()
def rollback(version: str, config: str = CFG) -> None:
    """Atomically activate a retained earlier version, or a finished --no-activate run."""
    with _pipeline(config) as p:
        p.activate(version)
    console.print(f"active version is now {version}")


# Errors a user can fix (missing extra, bad config, no credentials): one line, no traceback.
# Set RAGLINE_DEBUG=1 to see the full traceback.
_USER_ERRORS: tuple[type[BaseException], ...] = (RaglineError, ImportError, FileNotFoundError, ValueError, RuntimeError)


def main() -> None:
    """Console-script entry point (``ragline``)."""
    if os.environ.get("RAGLINE_DEBUG"):
        app()
        return
    try:
        rv = app(standalone_mode=False)  # returns the exit code of typer.Exit
    except typer.Exit as e:  # a RuntimeError subclass: check it first
        raise SystemExit(e.exit_code) from None
    except typer.Abort:
        console.print("[red]aborted[/]")
        raise SystemExit(130) from None
    except Exception as e:
        if hasattr(e, "show") and hasattr(e, "exit_code"):  # click usage errors (typer bundles click)
            e.show()
            raise SystemExit(e.exit_code) from None
        if not isinstance(e, _USER_ERRORS):
            raise
        console.print(f"[red]error:[/] {e}")
        console.print("[dim]Run with RAGLINE_DEBUG=1 for the full traceback.[/]")
        raise SystemExit(1) from None
    if isinstance(rv, int) and rv:
        raise SystemExit(rv)


if __name__ == "__main__":  # pragma: no cover
    main()
