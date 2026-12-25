# Ragline benchmark results — `financebench-pages`

_Generated from `bench/results/financebench-pages.json` on 2026-12-25T05:27:26+00:00 (run took 2889.8 s). Regenerate with `ragline bench`._

## Best configuration per dataset

| Dataset | Best config | nDCG@10 | R@10 | p50 ms | vs dense baseline |
|---|---|---|---|---|---|
| FinanceBench | **structure-1200-ctx / hybrid + rerank** | 0.424 | 0.644 | 3283.1 | +0.064, +18% |

## Findings

- **FinanceBench:** hybrid + rerank (structure-1200-ctx chunks) beat plain dense retrieval by +0.064 nDCG@10 (0.360 → 0.424); recall@10 0.561 → 0.644.
- **FinanceBench:** lexical BM25 vs dense embeddings: 0.182 vs 0.322 nDCG@10 (dense wins); hybrid RRF fusion scores 0.318, -0.004, -1% vs the better single retriever (rerank off, mean over chunkers).
- **FinanceBench:** cross-encoder reranking improved nDCG@10 (+0.096 on average) at a cost of +3129 ms p50 latency per query (11 ms → 3140 ms).
- **FinanceBench:** chunking matters: structure-1200-ctx chunks reach recall@10 0.644 vs 0.511 for structure-1200-pages (+0.133) with hybrid + rerank (5319 vs 5680 chunks).

## FinanceBench

Source: https://github.com/patronus-ai/financebench (open-source sample). Queries: 30 of 150. Corpus: 6 of 84 filings (BOEING_2022_10K, AMERICANEXPRESS_2022_10K, PEPSICO_2022_10K, ULTABEAUTY_2023Q4_EARNINGS, AMCOR_2023_10K, BESTBUY_2024Q2_10Q; 8.45 MB of PDF), selected auto (most questions, then smallest PDF). Relevance: page-level (chunk page range ∩ evidence pages).

| Config | nDCG@10 | R@5 | R@10 | MRR@10 | P@5 | p50 ms | p95 ms | $/query |
|---|---|---|---|---|---|---|---|---|
| **structure-1200-ctx / hybrid + rerank** ★ | **0.424** | **0.528** | **0.644** | **0.363** | **0.153** | 3283.1 | 3809.7 | 0.00000 |
| structure-1200-ctx / dense + rerank | 0.416 | 0.528 | 0.594 | 0.372 | 0.147 | 2737.3 | 4235.1 | 0.00000 |
| structure-1200-pages-ctx / dense + rerank | 0.415 | 0.528 | 0.594 | 0.377 | 0.153 | 2474.7 | 3802.5 | 0.00000 |
| structure-1200-pages-ctx / hybrid + rerank | 0.414 | 0.528 | 0.611 | 0.368 | 0.160 | 3280.3 | 3790.9 | 0.00000 |
| structure-1200 / hybrid + rerank | 0.394 | 0.494 | 0.594 | 0.338 | 0.140 | 3365.9 | 4007.9 | 0.00000 |
| structure-1200-ctx / bm25 + rerank | 0.377 | 0.428 | 0.528 | 0.332 | 0.120 | 3366.1 | 3867.2 | 0.00000 |
| structure-1200-pages-ctx / dense | 0.363 | 0.461 | 0.561 | 0.310 | 0.140 | 14.3 | 19.6 | 0.00000 |
| structure-1200-ctx / dense | 0.360 | 0.394 | 0.561 | 0.308 | 0.113 | 15.0 | 22.3 | 0.00000 |
| structure-1200-pages-ctx / bm25 + rerank | 0.355 | 0.428 | 0.478 | 0.325 | 0.127 | 3165.9 | 3903.1 | 0.00000 |
| structure-1200 / dense + rerank | 0.352 | 0.444 | 0.539 | 0.295 | 0.120 | 3044.2 | 4043.0 | 0.00000 |
| structure-1200-pages / hybrid + rerank | 0.343 | 0.461 | 0.511 | 0.308 | 0.127 | 3326.1 | 3974.3 | 0.00000 |
| structure-1200-ctx / hybrid | 0.331 | 0.394 | 0.561 | 0.292 | 0.093 | 15.9 | 25.1 | 0.00000 |
| structure-1200 / bm25 + rerank | 0.327 | 0.383 | 0.517 | 0.280 | 0.133 | 3388.1 | 3951.4 | 0.00000 |
| structure-1200-pages / dense + rerank | 0.324 | 0.411 | 0.494 | 0.289 | 0.107 | 3235.5 | 3777.1 | 0.00000 |
| structure-1200-pages-ctx / hybrid | 0.321 | 0.361 | 0.461 | 0.297 | 0.107 | 15.8 | 27.4 | 0.00000 |
| structure-1200 / hybrid | 0.320 | 0.383 | 0.500 | 0.278 | 0.093 | 14.6 | 20.8 | 0.00000 |
| structure-1200 / dense | 0.310 | 0.300 | 0.494 | 0.256 | 0.080 | 15.7 | 25.9 | 0.00000 |
| structure-1200-pages / hybrid | 0.300 | 0.328 | 0.428 | 0.290 | 0.093 | 19.9 | 32.2 | 0.00000 |
| structure-1200-pages / bm25 + rerank | 0.296 | 0.361 | 0.428 | 0.282 | 0.107 | 3012.9 | 3843.2 | 0.00000 |
| structure-1200-pages / dense | 0.255 | 0.267 | 0.417 | 0.207 | 0.073 | 15.1 | 22.9 | 0.00000 |
| structure-1200 / bm25 | 0.193 | 0.283 | 0.350 | 0.151 | 0.067 | 0.4 | 0.5 | 0.00000 |
| structure-1200-ctx / bm25 | 0.190 | 0.267 | 0.333 | 0.143 | 0.060 | 0.3 | 0.4 | 0.00000 |
| structure-1200-pages / bm25 | 0.177 | 0.200 | 0.333 | 0.131 | 0.053 | 0.3 | 0.6 | 0.00000 |
| structure-1200-pages-ctx / bm25 | 0.169 | 0.200 | 0.317 | 0.125 | 0.053 | 0.3 | 0.4 | 0.00000 |

Index per chunker: `structure-1200` 6 docs → 5319 chunks; `structure-1200-pages` 6 docs → 5680 chunks; `structure-1200-ctx` 6 docs → 5319 chunks; `structure-1200-pages-ctx` 6 docs → 5680 chunks.

## Environment

- Machine: AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD (16 logical CPUs), Windows-11-10.0.26300-SP0, device: cpu
- Python 3.12.7, torch 2.16.0+cpu, ragline 0.1.0
- Latency is wall-clock per `retrieve()` call (query embedding + search + fusion + rerank), single process, sequential queries, after warm-up queries; p50/p95 over all queries of the cell.
- Cost per query is what `p.cost` tracked for that cell (local models cost $0).

- Grid: chunkers ['structure-1200', 'structure-1200-pages', 'structure-1200-ctx', 'structure-1200-pages-ctx'] × modes ['dense', 'bm25', 'hybrid'] × rerank [False, True]; depth 30 chunks/query, 50 candidates per retriever, rerank top-30.

## What was real and what was faked

| Component | Used | Real model / API? |
|---|---|---|
| Embedder | `sentence-transformers` sentence-transformers/all-MiniLM-L6-v2 | yes, local model on cpu |
| Reranker | `cross-encoder` cross-encoder/ms-marco-MiniLM-L-6-v2 | yes, local cross-encoder |

Retrieval metrics (nDCG, recall, MRR) are exact computations against the datasets' human relevance judgements and never depend on an LLM.

## Caveats

- Subsampled corpora contain every relevant document plus random distractors, which is easier than the full corpus: compare configurations *within* this report, not with published full-BEIR numbers.
- FinanceBench relevance is page-level: a chunk counts when it comes from the right filing and its page range overlaps an evidence page. Bigger chunks span more pages, which slightly favours them.
- One run per cell; latency depends on the machine and is indicative only.
