# Ragline

**A declarative, incremental, measurable RAG pipeline engine.**

Ragline is not a chatbot. It is the plumbing underneath one: a YAML-configured
pipeline that turns documents (folders, websites, S3, REST APIs) into a versioned
retrieval index, keeps that index fresh incrementally, and **proves** its
retrieval quality with a built-in benchmark harness on public datasets.

```
sources ─► parse ─► clean/dedup ─► chunk ─► enrich ─► embed ─► index (versioned) ─► retrieve ─► rerank ─► answer
local       PDF+tables  normalize      fixed     keywords  local ST     local SQLite      dense       cross-     Claude, with
web/sitemap HTML        MinHash dedup  recursive LLM       API          pgvector          BM25        encoder    [n] citations
S3          Markdown                   structure summaries (pluggable)  (pluggable)       hybrid/RRF             and abstention
REST        DOCX, OCR                  semantic  questions                                + filters
```

## Why it exists

Every enterprise RAG project rebuilds the same pipeline, then discovers three
problems in production: re-indexing everything on every change is slow and
expensive, nobody can say whether a config change made retrieval better or
worse, and when an answer is wrong nobody can see *why* the retriever surfaced
what it did. Ragline makes those three things first-class:

| Problem | Ragline |
|---|---|
| Re-indexing cost | Content hashing + embedding cache: only changed docs are reparsed, only changed chunks re-embedded; deletes propagate. |
| Unsafe updates | Every ingest builds a **new index version**; activation is an atomic pointer swap; rollback is one command; crashed runs `--resume`. |
| "Is it better?" | `ragline bench` grids chunkers × retrieval modes × reranker on SciFact, FiQA and FinanceBench PDFs; recall@k, nDCG@10, MRR, faithfulness, citation accuracy, latency, $/query; CI quality gate. |
| "Why this answer?" | Inspection UI: documents → chunks → per-stage scores (dense / BM25 / RRF / rerank) side by side across configs. OpenTelemetry spans for every stage. |

## Benchmark results (CPU laptop, real models, real datasets)

| Dataset | Best setting | nDCG@10 | Plain dense | p50 latency |
|---|---|---|---|---|
| SciFact (300 q, 5,183 docs) | recursive-512, hybrid + rerank | **0.704** | 0.693 | 797 ms |
| FiQA (300 q, 14,986-doc subsample) | recursive-512, dense + rerank | **0.505** | 0.496 | 788 ms |
| FinanceBench (30 q, 6 PDF filings, page-level) | structure-1200, hybrid + rerank | **0.394** | 0.310 | 3,164 ms |

- Dense beat BM25 on every dataset. Hybrid (RRF) without a reranker was level with dense or worse; it paid off on the financial PDFs with structure-aware chunks and the reranker (+27% nDCG@10).
- The cross-encoder reranker helped every dataset (+0.02 to +0.06 nDCG@10 on average) and cost 0.35 to 3.4 s per query on CPU.
- Structure-aware chunking found the evidence page in the top ten for 59% of FinanceBench questions, against 42 to 43% for recursive and semantic chunks.
- A one-line document name at the top of each chunk (`context: "{name}"`, for example "BOEING 2022 10K") raised FinanceBench to 0.424 nDCG@10 and 64% recall@10, from 0.394 and 59%. Questions name the company; the page that answers them usually doesn't. Retrieval only, no LLM calls: [study](bench/results/financebench-pages.md).

- Real Claude answers (Sonnet 5.6, judged by Opus 5.6, through the local Claude Code login) were grounded: faithfulness 0.83 to 1.00 and citation accuracy 0.83 to 1.00 across the six answer cells. FinanceBench correctness was 0.38: the right figure is often not on the retrieved pages. Only 4 questions per cell fit in the 50-call budget, so treat these as a sanity check.

Embedder, reranker, datasets, relevance labels, the answer model and the judge were all real. Answer scores were added with `LLM_PROVIDER=claude_code ragline bench bench/configs/full.yaml --answers-only` (49 LLM calls) without re-running retrieval. Full tables: [bench/RESULTS.md](bench/RESULTS.md).

## Inspection UI

`ragline serve` also serves the UI at `/ui`; `ragline ui` runs it on its own port (3107). Light and dark themes, keyboard
navigation, and a layout that works on a phone.

| Retrieval lab: one query, several settings side by side | Benchmarks: every cell of the grid, per dataset |
|---|---|
| ![Retrieval lab comparing dense, BM25 and hybrid + rerank](docs/images/ui-retrieval-lab.png) | ![Benchmark charts per dataset](docs/images/ui-benchmarks.png) |
| **Ask: answers with clickable citations (dark theme)** | **Overview: versions, config and ingest runs** |
| ![Answer with numbered citations](docs/images/ui-answer-dark.png) | ![Index overview](docs/images/ui-overview.png) |

## Quickstart (no Docker, no API key)

```bash
python -m venv .venv && . .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[local,claude]"

ragline ingest -c examples/quickstart.yaml                # indexes 6 pages of the Python tutorial
ragline query "how do I handle an exception" -c examples/quickstart.yaml
ragline serve -c examples/quickstart.yaml &               # API on :8107
ragline ui                                                # inspection UI on http://localhost:3107
```

Answers with citations need Claude. `LLM_PROVIDER` picks how a `type: claude` LLM is reached:

| `LLM_PROVIDER` | Transport | Credentials |
|---|---|---|
| `claude_code` | the local Claude Code CLI (`claude -p`, one turn, no tools) | your Claude Code login (`claude auth login`, or `CLAUDE_CODE_OAUTH_TOKEN`) |
| `anthropic` | the Anthropic Messages API | `ant auth login` or `ANTHROPIC_API_KEY` |
| `fake` | deterministic offline stub | none |

Unset, Ragline uses the API when `ANTHROPIC_API_KEY` is set, otherwise Claude Code if `claude` is installed.
The Claude Code path strips `ANTHROPIC_API_KEY` from the subprocess, so it can never bill an API key.

```bash
LLM_PROVIDER=claude_code ragline answer "What does the else clause on a loop do?" -c examples/quickstart.yaml
# production path:
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
LLM_PROVIDER=anthropic ragline answer "What does the else clause on a loop do?" -c examples/quickstart.yaml
```

### Switching to the API transport (faster answers)

The Claude Code path starts a new `claude` process for every answer. In the scenario runs that
took 6 to 50 seconds per answer, most of it process start-up, so it suits development, not a
service. For production, use the Messages API directly. Nothing in the YAML changes
(`llm: {type: claude, model: ...}` works with both):

1. Get credentials: `ant auth login` (browser sign-in, no key to handle), or create an API key in
   the Claude Console and set it **in the environment only**, never in a config file or in git:
   `export ANTHROPIC_API_KEY=...` (PowerShell: `$env:ANTHROPIC_API_KEY = "..."`).
2. Install the client: `pip install -e ".[claude]"`.
3. Pick the transport: `export LLM_PROVIDER=anthropic`. With `ANTHROPIC_API_KEY` set and
   `LLM_PROVIDER` unset, Ragline already picks the API.
4. Check it: `ragline answer "..." -c your.yaml --json` shows `"model": "claude-sonnet-5-6"`
   (the Claude Code path shows `claude-code:claude-sonnet-5-6`) and the time per answer.

`ragline serve` and the Docker image read the same variables, so the API and UI switch too.
API answers are billed to the key's organisation; the `usd` field in each answer shows the cost.

### Citation checks

Every answer's citations are checked against their sources, and a doubtful one is flagged
(`supported: false`, shown as "check this citation" in the UI). The default `words` check is free.
`citation_check: {type: nli}` uses a local entailment model instead (`pip install -e ".[local]"`,
283 MB download, about 0.5 s of CPU per cited sentence). Measured on 183 hand-labelled pairs:

| Check | Finds wrong citations | Flags correct ones by mistake | Time per sentence |
|---|---|---|---|
| `words` (default) | 93% | 3 of 73 | 0.1 ms |
| `nli` | 100% | 18 of 73 | ~0.5 s |

Reproduce with `python examples/scenarios/measure_citation_check.py`. Details: DECISIONS D21.

### OCR for scanned files

Scanned PDF pages (no text layer) and images (`.png`, `.jpg`, `.tif`, `.bmp`, `.gif`, `.webp`)
are read with [Tesseract](https://github.com/tesseract-ocr/tesseract):

```bash
pip install -e ".[ocr]"          # pytesseract; PDF pages are rendered with pypdfium2 (no Poppler)
# then install the Tesseract program: apt install tesseract-ocr | brew install tesseract |
# Windows: the UB Mannheim installer (lands in C:\Program Files\Tesseract-OCR, found automatically)
```

Ragline looks for Tesseract in this order: `parser: {type: auto, tesseract_cmd: ...}` in the
config, the `RAGLINE_TESSERACT` environment variable, `tesseract` on `PATH`, then the default
Windows install folder. Set `ocr_lang` (for example `eng+deu`) for other languages. When OCR
cannot run, nothing fails: the ingest warns "N of M pages have no text layer ... were not
OCR'd", with the reason, and the file stays out of the index until you fix it.

### With Postgres + pgvector

```bash
docker compose up --build -d --wait                # db :5507, api :8107, ui :3107 (one image, ragline:local)
curl -X POST -H "X-Ragline: 1" localhost:8107/api/ingest   # ingest examples/pgvector.yaml into pgvector
open http://localhost:3107                         # inspection UI
docker compose down                                # add -v to drop the database and model volumes
```

The Claude Code CLI is not in the image, so inside the container answers need `ANTHROPIC_API_KEY`
(or `RAGLINE_CONTAINER_LLM_PROVIDER=fake` for stub answers). Retrieval and ingest need no key.
Set `RAGLINE_MODELS_DIR` to a host folder to reuse an existing Hugging Face model cache instead of
downloading into the `models` volume.

### Python API

```python
from ragline import Pipeline

p = Pipeline.from_config("examples/quickstart.yaml")
report = p.ingest()  # incremental; returns counts, per-stage metrics, cost
hits = p.retrieve("list comprehension", k=5, mode="hybrid", rerank=True, filters={"source": "web"})
answer = p.answer("How do I define a class?")
print(answer.text, [c.doc_id for c in answer.citations], answer.abstained)
```

## Configuration

One YAML file names a registered component per stage; everything else is a
parameter. `ragline init` writes a commented starter. Secrets are never in
configs: `${ENV_VAR}` is expanded and connectors take env-var *names* for auth.

```yaml
sources:   [{type: local, path: ./docs}, {type: web, sitemap: https://example.com/sitemap.xml}]
parser:    {type: auto, ocr: true}
cleaners:  [{type: normalize}, {type: injection_guard}, {type: dedup, near_threshold: 0.9}]
chunker:   {type: structure, max_chars: 1200}            # fixed | recursive | structure | semantic
enrichers: [{type: llm, questions: 3}]                   # optional
embedder:  {type: sentence-transformers}                 # | openai-compatible | fake
store:     {type: pgvector}                              # | local
retrieval: {mode: hybrid, k: 10, filters: {lang: en}}    # dense | bm25 | hybrid
rerank:    {enabled: true, type: cross-encoder}
generation: {llm: {type: claude, model: claude-sonnet-5-6}, min_score: -2.0, require_citations: false,
             citation_check: {type: words}}            # | nli: local entailment model, see below
runtime:   {batch_size: 64, concurrency: 4, max_retries: 3, max_doc_mb: 50, trace: file}
```

## CLI

| Command | What it does |
|---|---|
| `ragline init` | write a starter `ragline.yaml` |
| `ragline ingest [--resume] [--no-activate]` | incremental ingest into a new version, atomic swap; refuses to activate a run that would delete over half the index (`--allow-mass-delete`) |
| `ragline query "..." [--mode --rerank --filter k=v]` | retrieval only, with per-stage scores and timings |
| `ragline answer "..."` | grounded answer with `[n]` citations, or abstention |
| `ragline eval queries.jsonl` | recall/nDCG/MRR on *your* labelled queries, per mode |
| `ragline bench [config] [--gate thresholds.yaml]` | the benchmark grid; writes `bench/RESULTS.md` |
| `ragline serve` / `ragline ui` | API on 8107 / inspection UI on 3107 |
| `ragline versions` / `ragline rollback <v>` | index version history and rollback (finished versions only) |
| `ragline components` | every registered component per stage, plugins included |

## Architecture

```mermaid
flowchart LR
  subgraph Ingest["ragline ingest (runtime: batching, thread pool, retries, checkpoints)"]
    C[Connectors] --> H{content hash<br/>vs active version}
    H -- unchanged --> CP[copy chunks+vectors]
    H -- new/changed --> P[Parse] --> CL[Clean/Dedup] --> CH[Chunk] --> E[Enrich] --> EM[Embed<br/>+ text-hash cache]
    EM --> S[(staging version)]
    CP --> S
    S -- atomic swap --> A[(active version)]
  end
  subgraph Query
    Q[query] --> D[dense] & B[BM25]
    D & B --> F[RRF fusion] --> R[cross-encoder rerank] --> G[Claude answer<br/>citations / abstain]
  end
  A --> D & B
  Ingest -. OTel spans, stage metrics, cost .-> T[(traces.jsonl / OTLP)]
```

Code map: `interfaces.py` (one ABC per stage) · `registry.py` (plugins) ·
`config.py` · `runtime/pipeline.py` (incremental ingest, query) ·
`runtime/observability.py` (OTel, metrics, cost) · `stores/` · `retrieval/` ·
`generation/` · `bench/` · `api/` · `web/static/` (UI) · `web/` (UI build tooling).

## Benchmarks

See [`bench/RESULTS.md`](bench/RESULTS.md) for the full tables, environment and
findings. Reproduce with `ragline bench bench/configs/full.yaml`.

## Development

```bash
pip install -e ".[dev,local,claude]"
pre-commit install            # ruff, ruff-format, mypy, ESLint and Prettier on every commit
pytest -q                     # offline: fake embedder, reranker and LLM
ruff check . && ruff format --check . && mypy
```

The inspector UI is plain ES modules (no bundler) styled with Tailwind. Its build tooling lives in `web/`; the built
`app.css` and the Inter font are committed inside the package, so `pip install` users never need Node:

```bash
cd web && npm ci
npm run build                 # web/src/input.css -> src/ragline/web/static/app.css
npm run lint && npm run format:check
npm run screenshots           # refresh docs/images/ (needs `ragline serve` and `ragline ui` running)
```

## Docs

- [docs/guide/ragline-guide.pdf](docs/guide/ragline-guide.pdf) - the illustrated learning guide (diagrams, charts, results in plain English)
- [docs/scenarios.md](docs/scenarios.md) - five teams (helpdesk, legal, fintech, platform, content owner) run end to end with real Claude
- [docs/edge-cases.md](docs/edge-cases.md) - every edge case tried: expected, before, fix or decision, regression test
- [LEARNING.md](LEARNING.md) - reading order, how each stage works and why, exercises
- [CUSTOMER_BRIEF.md](CUSTOMER_BRIEF.md) - an enterprise team adopting Ragline
- [DECISIONS.md](DECISIONS.md) - design decisions with trade-offs
- [CONTRIBUTING.md](CONTRIBUTING.md)

MIT licensed.
