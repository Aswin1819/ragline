# Decisions

Decisions that would normally go to a product owner, scored and recorded.
Scale: ++ strong advantage, + advantage, 0 neutral, - drawback.

## D1. Default vector store when Docker/pgvector is unavailable

This Windows machine has no Docker, and its native Postgres 18 has no
pgvector extension (no compiler to build it, and unofficial binaries are not
a trusted source).

| Option | Works here | Feature parity | Dependencies | Bench fidelity |
|---|---|---|---|---|
| **SQLite + NumPy exact search (chosen)** | ++ | ++ (versions, swap, cache, runs) | ++ stdlib + numpy | ++ exact = no ANN noise |
| FAISS / hnswlib | + | - (metadata, versions bolted on) | - native wheels | + |
| Chroma / LanceDB | + | - (own versioning model) | - heavy | + |
| Postgres without pgvector (float8[]) | + | + | - needs a password for the local service | - slow |

`pgvector` stays the production default in `docker-compose.yml` and is
tested in CI against the `pgvector/pgvector` service container; both stores
implement the same `VectorStore` interface and pass the same behaviours.

## D2. Hybrid fusion: Reciprocal Rank Fusion vs weighted score sum

RRF (chosen): no score normalisation, one robust constant (k=60), well-known
in the literature. Weighted sums need per-corpus calibration of BM25 vs cosine
scales. Trade-off: RRF discards score magnitude (a dense hit at 0.95 counts
like one at 0.40 at the same rank).

## D3. Default embedding / rerank models

`all-MiniLM-L6-v2` (384-d) + `ms-marco-MiniLM-L-6-v2` cross-encoder: CPU
friendly (the benchmark grid must run on a laptop), widely used baselines so
numbers are comparable with published BEIR tables. Larger models (bge, e5)
are one config line away (`query_prefix`/`doc_prefix` supported).

## D4. LLM: `claude-sonnet-5-6`, effort `low`, server-side refusal fallback on

Portfolio-wide default model. Grounded QA over provided contexts is not a
reasoning-heavy task, so `effort: low` keeps latency and cost down. Thinking
cannot be disabled on this model and sampling parameters are rejected, so the
client never sends `temperature`. Fallbacks (`fallbacks: "default"`) are on so
a classifier decline on one document does not silently break a run.

## D5. Incremental indexing granularity

Document-level content hash decides *whether* to reprocess a document; a
chunk-text-hash embedding cache decides *what* to re-embed. Alternatives:
chunk-level diffing only (fragile: chunk boundaries shift) or mtime (unreliable
across connectors). Any change to parser/cleaner/chunker/embedder config changes
the index fingerprint and forces reprocessing - correctness over speed.

## D6. Versioned indexes with atomic pointer swap (vs in-place updates)

Readers never see a half-built index, rollback is one call, and a crashed run
leaves a staging version that `--resume` continues. Cost: unchanged docs are
copied per version (cheap row copies, no re-embedding) and storage holds up to
`keep_versions` versions (default 3).

## D7. Benchmark datasets

- **SciFact** (BEIR): small (5k docs), full corpus, short scientific claims - runs
  the entire grid including the semantic chunker on a laptop.
- **FiQA** (BEIR): financial QA, 57k docs. Subsampled deterministically
  (relevant docs for the sampled queries + seeded random distractors) to keep the
  grid tractable on CPU; the subsampling is stated in RESULTS.md because it
  inflates absolute scores versus the published full-corpus numbers.
- **FinanceBench** (open-source sample): real 10-K/10-Q PDFs with tables and
  page-level evidence - the "docs QA with PDFs/tables" set. Subset of the smallest
  PDFs with the most questions, so PDF parsing stays tractable locally.

## D8. Judge for answer quality

Claude-as-judge when credentials exist; otherwise a deterministic offline
heuristic (token overlap for support/citations, token-F1 vs reference) so the
harness always runs. Reports label which judge produced each number - fake
numbers are never presented as LLM-judged.

## D9. Web UI: vanilla JS served by FastAPI (vs Next.js)

No build step, no node_modules, ships inside the wheel, works offline; the UI
is a debugging tool, not a product surface. Next.js would add a second
toolchain for little gain.

**Update (styling).** The UI now follows the shared design system (Tailwind,
CSS-variable tokens, shadcn-style components, Inter, light and dark).

| Option | Install for pip users | Contributor workflow | Fit |
|---|---|---|---|
| **Tailwind CLI in `web/`, compiled `app.css` committed (chosen)** | none: CSS and font are in the wheel | `npm ci && npm run build` only when styles change | 5 |
| Tailwind Play CDN at runtime | none, but needs the network and is not for production | none | 2 |
| Vite + React rewrite | none at runtime | full JS toolchain for every change | 3 |
| Hand-written CSS | none | none, but the design tokens drift from the shared system | 3 |

CI rebuilds the CSS and fails if the committed file is stale, so the compiled
output can't drift from `web/src/input.css`. The JavaScript stays plain ES
modules with a tiny DOM builder (no `innerHTML`), linted by ESLint and
formatted by Prettier.

## D10. Running the full benchmark one dataset at a time

The first full-grid run died with an out-of-memory error inside the reranker:
the machine has 13.7 GB shared with other workloads, and holding three indexes,
two models and BM25 postings at once exhausted the commit limit.

| Option | Pros | Cons |
|---|---|---|
| Shrink the grid (fewer chunkers/datasets) | One command | Loses the comparisons the benchmark exists for |
| Smaller rerank batches / fewer candidates | Keeps one process | Changes the thing being measured |
| **One process per dataset (`--only`), merge results** | Same grid, same settings; memory freed between datasets; a crash loses one dataset, not all | Three commands; needed a merge step |

Picked per-dataset runs. `ragline bench --only <dataset>` now merges into an
existing results file (`merge_results`), and RESULTS.md is re-rendered from the
merged file. Torch threads were capped at 4 (`OMP_NUM_THREADS`) to keep the
machine responsive.

## D11. LLM transport for local runs: the Claude Code CLI

The user asked for local runs to use their own Claude Code login (their
subscription) instead of an API key; the API key path stays for production.

| Option | Pros | Cons |
|---|---|---|
| **`claude -p` subprocess** (`--output-format json`, one turn, no tools) | No new dependency; same login the user already has; easy to mock in tests | One process per call (~seconds of overhead); output is text, so JSON must be validated |
| `claude-agent-sdk` Python package | Typed messages | Another dependency, and it drives the same CLI underneath |
| Anthropic SDK with an OAuth token | One code path | Not a supported way to use a subscription login |

Picked the subprocess. `LLM_PROVIDER=claude_code|anthropic|fake` selects the
transport for `type: claude`; unset, it is the API when `ANTHROPIC_API_KEY` is
set, else Claude Code. The subprocess drops `ANTHROPIC_API_KEY` (cannot bill a
key) and `CLAUDECODE` (nested-launch guard), runs in an empty temp dir with no
tools, MCP servers, settings or saved session, and treats `is_error: true` as a
failure with the CLI's message. The judge keeps its JSON-in-prompt contract
with schema checks and one retry, then a labelled heuristic fallback.
Subscription usage is capped at 50 real LLM calls per benchmark run
(`answers.max_llm_calls`), and `--answers-only` adds answer scores without
repeating retrieval.

## D12. Guard rails for a tool that deletes by omission

An incremental indexer treats "not listed" as "deleted", and a typo or an outage
looks exactly like that. A pre-release review reproduced a one-character config
typo wiping the live index.

| Option | Protects against | Cost | Score |
|---|---|---|---|
| **Strict config (unknown keys are errors) + refuse to activate a run deleting more than `max_delete_fraction` (default 50%) unless `--allow-mass-delete` (chosen)** | typos, empty folders, sites that are down | one flag for real bulk deletions | 5 |
| Soft-delete with a retention window | the same, after the fact | more storage, more states | 3 |
| Only warn | nothing, in a cron job | none | 1 |

The API refuses POSTs without an `X-Ragline: 1` header. A custom header makes
browsers send a CORS preflight, so a web page on another origin can't trigger an
ingest or a version swap on a local API (an `ingest` POST without a body would
otherwise be a "simple" cross-site request). A bearer token is a follow-up for
shared deployments; Compose publishes every port on 127.0.0.1 only.

## D13. Making FinanceBench retrieval page-aware

FinanceBench judges retrieval by evidence page, and its questions name the
company ("What is the FY2022 capital expenditure for Boeing?"). Two opt-in
options on the structure chunker were measured on the same 30 questions and 6
filings, retrieval only (`bench/configs/financebench-pages.yaml`,
[results](bench/results/financebench-pages.md)):

| Option | nDCG@10 best / dense | R@10 best | Citations | Score |
|---|---|---|---|---|
| Baseline (`structure`, 1,200 chars) | 0.394 / 0.310 | 0.594 | 13% of chunks span 2-5 pages | 3 |
| `page_breaks: true` | 0.343 / 0.255 | 0.511 | one page each | 2 |
| **`context: "{name}"` (chosen for filings)** | **0.424 / 0.360** | **0.644** | as baseline | 5 |
| `context` + `page_breaks` (used in `examples/financebench.yaml`) | 0.414 / 0.363 | 0.611 | one page each | 4 |

The document-name line is the real gain: it is cheap (a few tokens per chunk),
needs no LLM, and fixes the failure where the right kind of page from the wrong
filing wins. Page-aligned chunks lose some score partly because the metric
credits a multi-page chunk for every page it covers; they are worth it when a
citation must name one page. Both stay off by default, because neither helps
when documents are unrelated or one page is not a meaningful unit. Not tried:
a larger embedder, and LLM-written chunk context (it costs one call per chunk).

