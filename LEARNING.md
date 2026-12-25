# Learning Ragline

How to read this codebase, how each stage works and why it was built that
way, and exercises to make it yours. Budget: ~1 day to read, ~1 day for the
exercises.

## Reading order

Read in this order; each step only depends on the ones before it.

| # | File | What to take away |
|---|---|---|
| 1 | `src/ragline/types.py` | The 6 dataclasses that flow between stages. Everything else is functions over these. |
| 2 | `src/ragline/interfaces.py` | One small ABC per stage. Note `VectorStore`: versions, staging, activate. `match_filters` defines filter semantics once for every store. |
| 3 | `src/ragline/registry.py`, `config.py` | How YAML `{type: x, ...}` becomes an object. `index_fingerprint()` is what makes "config changed → reindex" automatic. |
| 4 | `src/ragline/runtime/pipeline.py` | **The core.** Read `ingest()` top to bottom, then `_process_batch`, then `_embed`. Then `retrieve_detailed` and `answer`. |
| 5 | `src/ragline/stores/local.py` | Versioning and atomic swap in ~250 lines of SQLite. Then skim `pgvector.py` - same model, different engine. |
| 6 | `src/ragline/retrieval/` | `bm25.py` (inverted index), `retriever.py` (RRF), `rerank.py` (cross-encoder). |
| 7 | `src/ragline/generation/` | `answer.py` (prompt, citations, abstention), `llm.py` (Claude client, fake LLM, prices). |
| 8 | `src/ragline/chunking/`, `parsing/`, `cleaning.py`, `connectors/` | The ingest-side stages. Skim; dive into `structure.py` and `parsing/pdf.py`. |
| 9 | `src/ragline/runtime/observability.py` | OTel spans, per-stage metrics, cost tracking by wrapping clients. |
| 10 | `src/ragline/bench/` | `metrics.py` first (definitions), then `datasets.py`, `runner.py`, `report.py`, `judge.py`. |
| 11 | `tests/test_incremental.py` | The executable spec for incremental indexing - read it as documentation. |

## How each stage works, and why

### Connectors
A connector only *lists* documents and returns bytes. It does not parse. The
runtime needs a **complete listing** every run, because "missing from the
listing" is how deletes are detected - no tombstones, no change feeds. This is
simple and correct; the cost is that every run lists the whole source (cheap
for folders and sitemaps, a real cost for huge S3 buckets - the fix would be
a manifest diff, which is a good extension exercise).

### Parsing
`auto` dispatches by MIME/extension/magic bytes. PDFs go through pdfplumber
so **tables become Markdown tables** - an LLM and a cross-encoder can read
`| Revenue | 2023 | 2022 |` but not the word soup you get from naive text
extraction. HTML drops page chrome (nav, sidebars, permalink anchors) because
text that repeats on every page wins every nearest-neighbour search. Pages
without text trigger the OCR fallback (optional dependency).

### Cleaning
`normalize` fixes Unicode, hyphenation and repeated PDF headers/footers.
`dedup` drops exact and near-duplicate documents with **MinHash + LSH**: exact
Jaccard on all pairs is O(n²); MinHash estimates Jaccard from 64 hash minima
and LSH banding only compares documents that collide in a band.

### Chunking
Four strategies because no single one wins everywhere - the benchmark shows
where each helps:
- `fixed`: sliding window. Baseline; cuts mid-sentence.
- `recursive`: split on paragraphs, then lines, then sentences, then words,
  merging up to the size limit. The pragmatic default.
- `structure`: uses parsed headings/tables. Starts chunks at headings, keeps
  tables whole (splits huge ones by rows, repeating the header), and prefixes
  each chunk with its heading path so "Install > Windows" is searchable.
- `semantic`: embeds sentences and cuts where adjacent-sentence similarity
  drops. Costs an embedding per sentence at ingest time.

All chunkers are **deterministic**: same input, same chunks. Incremental
indexing and the embedding cache depend on it.

### Enrichment (optional)
`keywords` is free. `llm` asks Claude for a summary and likely questions per
chunk (doc2query): it can lift recall for question-shaped queries, at an
ingest-time cost proportional to the corpus size - measure before enabling.

### Embedding
Pluggable. Default is local `all-MiniLM-L6-v2` (CPU-friendly). Vectors are
L2-normalised so cosine = dot product everywhere. The runtime caches vectors
by `(embedder name, sha256(chunk text))`: an edited document re-embeds only
the chunks whose text changed.

### Indexing: versions and atomic swap
`ingest()` never writes to the live index. It creates a **staging version**,
copies unchanged documents' chunks *with their vectors* from the active
version, processes the changed ones, and finally `activate()` flips a single
pointer in one transaction. Consequences worth internalising:
- queries never see a half-built index;
- a crash leaves a staging version that `--resume` continues (progress is
  checkpointed per batch in the `runs` table);
- rollback is re-activating a retained version;
- deletes are free: deleted docs are simply not copied.

### Retrieval
- **dense**: cosine over vectors (exact in the local store, HNSW in pgvector).
- **BM25**: own inverted-index implementation - `rank_bm25` scores every
  document per query, which is too slow for the benchmark grid.
- **hybrid**: Reciprocal Rank Fusion, `Σ 1/(60 + rank)`. Rank-based, so BM25's
  unbounded scores and cosine's [-1,1] never need normalising.
- **filters**: one semantics (`match_filters`) shared by every store and BM25.

### Reranking
A cross-encoder reads (query, passage) *together* - much more accurate than
comparing two independently computed vectors, ~100x more expensive. So:
retrieve 50 cheaply, rerank the top 30. The benchmark shows the quality gain
and the latency bill side by side.

### Answer generation
Numbered contexts in, `[n]` citations out. Two abstention gates: a cheap
**retrieval gate** (best score below `min_score` → don't even call the LLM) and
a **model gate** (prompt says reply exactly "I don't know…"). Citations that
point outside the context list are dropped and counted - a cheap hallucination
signal you can alert on.

### Observability and cost
Each stage runs in an OpenTelemetry span; per-stage items/seconds/errors are
saved with the ingest run (the UI shows them). Cost tracking works by
**wrapping** the LLM and embedder clients, so no component has to remember to
report usage.

### Benchmark harness
For each dataset × chunker it ingests once, then evaluates every retrieval
mode × reranker on the same index. Chunk results are collapsed to documents
by best chunk (BEIR scores documents). Metrics are standard: recall@k,
nDCG@10, MRR@10; answer quality via a judge (Claude, or a labelled offline
heuristic). The CI job runs a small subset and fails the build below
`bench/thresholds.yaml`.

## Exercises

### Rebuild a module without AI help
Pick one, delete the body, and rewrite it until its tests pass:
1. `retrieval/bm25.py` → `BM25Index.search` (tests: `test_retrieval.py`).
   Then derive why `k1` saturates term frequency and `b` normalises length.
2. `retrieval/retriever.py` → `rrf_fuse`. Prove on paper that a document
   ranked 1st by one retriever and absent from the other can lose to one
   ranked 3rd by both.
3. `stores/local.py` → `search` with filters, then `activate` + `_gc`.
4. `chunking/text.py` → `recursive_split` (tests: `test_chunking.py`).
5. `bench/metrics.py` → `ndcg_at_k` from the definition (tests:
   `test_bench_metrics.py`).

### Bugs to inject and debug
Inject one at a time, run the named check, and explain the symptom *before*
reading the failure:

| # | Inject this bug | Where | What should catch it |
|---|---|---|---|
| 1 | Remove `normalize_embeddings=True` | `embedding/__init__.py` | dense scores > 1 in the UI; dense nDCG drops in `ragline bench bench/configs/ci.yaml` |
| 2 | Use 0-based ranks in RRF (`enumerate(results)`) | `retriever.py` | `test_rrf_rewards_agreement` |
| 3 | Forget `self._matrix_cache.pop(version)` after upsert | `stores/local.py` | queries miss newly ingested docs in a long-running server - which test? write one |
| 4 | Drop `"chunker"` from `index_fingerprint` | `config.py` | `test_config_change_forces_reprocessing` |
| 5 | Copy unchanged docs *after* activate | `runtime/pipeline.py` | a query between the two steps sees missing docs - reproduce it with `activate=False` |
| 6 | Make `copy_docs` copy chunks but not `docs` rows | `stores/local.py` | the second ingest reports everything as `added` |
| 7 | Use `log2(i)` instead of `log2(i+1)` in DCG | `bench/metrics.py` | division by zero at rank 1 / wrong nDCG |
| 8 | Strip headings in `StructureChunker` | `chunking/structure.py` | FinanceBench recall changes; find it with the Documents tab |
| 9 | Let `FakeLLM` cite `[0]` | `generation/llm.py` | `usage.invalid_citations` > 0; `test_invalid_citations_are_dropped` |
| 10 | Set `rrf_k=0` in config | config | hybrid becomes "whoever ranked first wins"; compare in the Retrieval lab |

### Extensions (good interview stories)
- Manifest-based delete detection for huge buckets (no full listing).
- ACL-aware retrieval: carry `allowed_groups` in metadata, filter at query time,
  and prove with a test that no chunk leaks across groups.
- Replace exact local search with HNSW and measure the recall/latency trade-off
  in the benchmark.
- Add a `query rewriting` stage (HyDE or multi-query) and benchmark it.
