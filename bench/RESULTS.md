# Ragline benchmark results — `full`

_Generated from `bench/results/full.json` on 2026-12-24T16:22:15+00:00 (run took 8202.5 s). Regenerate with `ragline bench`._

## Best configuration per dataset

| Dataset | Best config | nDCG@10 | R@10 | p50 ms | vs dense baseline |
|---|---|---|---|---|---|
| SciFact | **recursive-512 / hybrid + rerank** | 0.704 | 0.843 | 796.8 | +0.011, +2% |
| FinanceBench | **structure-1200 / hybrid + rerank** | 0.394 | 0.594 | 3164.2 | +0.084, +27% |
| FiQA | **recursive-512 / dense + rerank** | 0.505 | 0.587 | 788.1 | +0.009, +2% |

## Findings

- **SciFact:** hybrid + rerank (recursive-512 chunks) beat plain dense retrieval by +0.011 nDCG@10 (0.693 → 0.704); recall@10 0.836 → 0.843.
- **SciFact:** lexical BM25 vs dense embeddings: 0.605 vs 0.690 nDCG@10 (dense wins); hybrid RRF fusion scores 0.686, -0.004, -1% vs the better single retriever (rerank off, mean over chunkers).
- **SciFact:** cross-encoder reranking improved nDCG@10 (+0.024 on average) at a cost of +570 ms p50 latency per query (9 ms → 578 ms).
- **SciFact:** chunker choice made no meaningful difference to recall@10 (spread 0.000) at hybrid + rerank.
- **FinanceBench:** hybrid + rerank (structure-1200 chunks) beat plain dense retrieval by +0.084 nDCG@10 (0.310 → 0.394); recall@10 0.494 → 0.594.
- **FinanceBench:** lexical BM25 vs dense embeddings: 0.184 vs 0.277 nDCG@10 (dense wins); hybrid RRF fusion scores 0.259, -0.017, -6% vs the better single retriever (rerank off, mean over chunkers).
- **FinanceBench:** cross-encoder reranking improved nDCG@10 (+0.063 on average) at a cost of +2238 ms p50 latency per query (9 ms → 2247 ms).
- **FinanceBench:** chunking matters: structure-1200 chunks reach recall@10 0.594 vs 0.417 for semantic (+0.178) with hybrid + rerank (5319 vs 4167 chunks).
- **FiQA:** dense + rerank (recursive-512 chunks) beat plain dense retrieval by +0.009 nDCG@10 (0.496 → 0.505); recall@10 0.575 → 0.587.
- **FiQA:** lexical BM25 vs dense embeddings: 0.322 vs 0.476 nDCG@10 (dense wins); hybrid RRF fusion scores 0.441, -0.035, -7% vs the better single retriever (rerank off, mean over chunkers).
- **FiQA:** cross-encoder reranking improved nDCG@10 (+0.041 on average) at a cost of +621 ms p50 latency per query (10 ms → 631 ms).
- **FiQA:** chunking matters: recursive-512 chunks reach recall@10 0.587 vs 0.548 for fixed-256 (+0.039) with dense + rerank (31987 vs 57246 chunks).
- **FinanceBench answers** (n=4, judge: claude-code:claude-opus-5-6): best retrieval cell vs dense baseline - faithfulness 0.96 → 0.96, citation accuracy 1.00 → 1.00, correctness 0.38 → 0.38.
- **FiQA answers** (n=4, judge: claude-code:claude-opus-5-6): best retrieval cell vs dense baseline - faithfulness 1.00 → 0.98, citation accuracy 1.00 → 1.00.
- **SciFact answers** (n=4, judge: claude-code:claude-opus-5-6): best retrieval cell vs dense baseline - faithfulness 0.83 → 0.93, citation accuracy 0.83 → 0.96.

## SciFact

Source: https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip. Queries: 300 of 300. Corpus: full (5,183 documents). Relevance: document-level (chunks → documents by best chunk).

| Config | nDCG@10 | R@5 | R@10 | MRR@10 | P@5 | p50 ms | p95 ms | $/query |
|---|---|---|---|---|---|---|---|---|
| **recursive-512 / hybrid + rerank** ★ | **0.704** | **0.757** | **0.843** | **0.668** | **0.167** | 796.8 | 1364.7 | 0.00000 |
| recursive-512 / dense + rerank | 0.702 | 0.756 | 0.823 | 0.671 | 0.167 | 821.5 | 1408.2 | 0.00000 |
| recursive-512 / dense | 0.693 | 0.756 | 0.836 | 0.651 | 0.167 | 13.5 | 27.6 | 0.00000 |
| fixed-256 / hybrid + rerank | 0.693 | 0.766 | 0.843 | 0.655 | 0.168 | 361.8 | 503.4 | 0.00000 |
| recursive-512 / hybrid | 0.691 | 0.770 | 0.842 | 0.647 | 0.167 | 15.1 | 20.9 | 0.00000 |
| fixed-256 / dense | 0.686 | 0.742 | 0.820 | 0.651 | 0.165 | 12.0 | 15.8 | 0.00000 |
| fixed-256 / dense + rerank | 0.684 | 0.756 | 0.826 | 0.647 | 0.166 | 361.0 | 522.6 | 0.00000 |
| fixed-256 / hybrid | 0.680 | 0.747 | 0.822 | 0.643 | 0.163 | 11.9 | 14.4 | 0.00000 |
| recursive-512 / bm25 + rerank | 0.670 | 0.721 | 0.784 | 0.642 | 0.157 | 782.6 | 1248.9 | 0.00000 |
| fixed-256 / bm25 + rerank | 0.655 | 0.723 | 0.773 | 0.628 | 0.157 | 346.5 | 491.1 | 0.00000 |
| recursive-512 / bm25 | 0.609 | 0.667 | 0.748 | 0.574 | 0.143 | 0.3 | 0.5 | 0.00000 |
| fixed-256 / bm25 | 0.601 | 0.646 | 0.746 | 0.562 | 0.138 | 0.3 | 0.5 | 0.00000 |

Index per chunker: `recursive-512` 5183 docs → 24210 chunks; `fixed-256` 5183 docs → 36589 chunks.

## FinanceBench

Source: https://github.com/patronus-ai/financebench (open-source sample). Queries: 30 of 150. Corpus: 6 of 84 filings (BOEING_2022_10K, AMERICANEXPRESS_2022_10K, PEPSICO_2022_10K, ULTABEAUTY_2023Q4_EARNINGS, AMCOR_2023_10K, BESTBUY_2024Q2_10Q; 8.45 MB of PDF), selected auto (most questions, then smallest PDF). Relevance: page-level (chunk page range ∩ evidence pages).

| Config | nDCG@10 | R@5 | R@10 | MRR@10 | P@5 | p50 ms | p95 ms | $/query |
|---|---|---|---|---|---|---|---|---|
| **structure-1200 / hybrid + rerank** ★ | **0.394** | **0.494** | **0.594** | **0.338** | **0.140** | 3164.2 | 3892.1 | 0.00000 |
| structure-1200 / dense + rerank | 0.352 | 0.444 | 0.539 | 0.295 | 0.120 | 3238.3 | 4388.3 | 0.00000 |
| structure-1200 / bm25 + rerank | 0.327 | 0.383 | 0.517 | 0.280 | 0.133 | 3154.3 | 3904.1 | 0.00000 |
| fixed-800 / dense + rerank | 0.325 | 0.383 | 0.467 | 0.285 | 0.100 | 1192.2 | 1620.4 | 0.00000 |
| structure-1200 / hybrid | 0.320 | 0.383 | 0.500 | 0.278 | 0.093 | 16.4 | 23.1 | 0.00000 |
| structure-1200 / dense | 0.310 | 0.300 | 0.494 | 0.256 | 0.080 | 16.7 | 25.2 | 0.00000 |
| fixed-800 / hybrid + rerank | 0.305 | 0.333 | 0.433 | 0.281 | 0.100 | 1354.8 | 1671.8 | 0.00000 |
| recursive-800 / dense + rerank | 0.299 | 0.400 | 0.483 | 0.242 | 0.100 | 1182.8 | 1781.4 | 0.00000 |
| recursive-800 / dense | 0.299 | 0.367 | 0.433 | 0.256 | 0.100 | 9.6 | 13.2 | 0.00000 |
| fixed-800 / bm25 + rerank | 0.287 | 0.283 | 0.350 | 0.293 | 0.100 | 1351.6 | 1575.5 | 0.00000 |
| recursive-800 / hybrid + rerank | 0.287 | 0.383 | 0.433 | 0.245 | 0.100 | 1430.3 | 1872.6 | 0.00000 |
| semantic / dense | 0.280 | 0.300 | 0.417 | 0.238 | 0.073 | 15.0 | 22.2 | 0.00000 |
| semantic / hybrid + rerank | 0.277 | 0.317 | 0.417 | 0.236 | 0.073 | 3017.0 | 4099.1 | 0.00000 |
| recursive-800 / bm25 + rerank | 0.272 | 0.350 | 0.350 | 0.268 | 0.113 | 1397.2 | 1688.3 | 0.00000 |
| fixed-800 / hybrid | 0.259 | 0.300 | 0.378 | 0.247 | 0.087 | 9.8 | 13.1 | 0.00000 |
| semantic / dense + rerank | 0.259 | 0.300 | 0.400 | 0.216 | 0.067 | 3125.2 | 5618.2 | 0.00000 |
| recursive-800 / hybrid | 0.252 | 0.350 | 0.411 | 0.214 | 0.107 | 10.9 | 14.8 | 0.00000 |
| semantic / bm25 + rerank | 0.248 | 0.300 | 0.317 | 0.243 | 0.067 | 3354.8 | 4225.4 | 0.00000 |
| fixed-800 / dense | 0.219 | 0.283 | 0.400 | 0.169 | 0.067 | 9.3 | 13.7 | 0.00000 |
| semantic / hybrid | 0.206 | 0.250 | 0.317 | 0.177 | 0.060 | 15.0 | 19.7 | 0.00000 |
| structure-1200 / bm25 | 0.193 | 0.283 | 0.350 | 0.151 | 0.067 | 0.6 | 0.8 | 0.00000 |
| fixed-800 / bm25 | 0.183 | 0.233 | 0.300 | 0.160 | 0.080 | 0.2 | 0.2 | 0.00000 |
| semantic / bm25 | 0.183 | 0.183 | 0.317 | 0.145 | 0.053 | 0.5 | 0.6 | 0.00000 |
| recursive-800 / bm25 | 0.178 | 0.267 | 0.333 | 0.132 | 0.073 | 0.2 | 0.3 | 0.00000 |

Index per chunker: `fixed-800` 6 docs → 4642 chunks; `recursive-800` 6 docs → 5717 chunks; `structure-1200` 6 docs → 5319 chunks; `semantic` 6 docs → 4167 chunks.

## FiQA

Source: https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip. Queries: 300 of 648 (seeded sample, seed 13). Corpus: 15,000 of 57,638 documents = all 784 relevant to the kept queries + 14,216 seeded random distractors. Relevance: document-level (chunks → documents by best chunk).

| Config | nDCG@10 | R@5 | R@10 | MRR@10 | P@5 | p50 ms | p95 ms | $/query |
|---|---|---|---|---|---|---|---|---|
| **recursive-512 / dense + rerank** ★ | **0.505** | **0.495** | **0.587** | **0.577** | **0.217** | 788.1 | 967.2 | 0.00000 |
| recursive-512 / dense | 0.496 | 0.489 | 0.575 | 0.573 | 0.217 | 14.1 | 16.6 | 0.00000 |
| recursive-512 / hybrid + rerank | 0.488 | 0.474 | 0.561 | 0.564 | 0.206 | 793.2 | 980.1 | 0.00000 |
| fixed-256 / dense + rerank | 0.475 | 0.479 | 0.548 | 0.543 | 0.209 | 478.7 | 578.1 | 0.00000 |
| fixed-256 / hybrid + rerank | 0.462 | 0.458 | 0.530 | 0.537 | 0.198 | 482.8 | 597.7 | 0.00000 |
| recursive-512 / hybrid | 0.456 | 0.459 | 0.547 | 0.522 | 0.199 | 14.8 | 16.9 | 0.00000 |
| fixed-256 / dense | 0.456 | 0.451 | 0.544 | 0.528 | 0.204 | 15.2 | 18.4 | 0.00000 |
| fixed-256 / hybrid | 0.427 | 0.428 | 0.516 | 0.494 | 0.187 | 16.3 | 18.9 | 0.00000 |
| recursive-512 / bm25 + rerank | 0.403 | 0.394 | 0.437 | 0.495 | 0.168 | 783.4 | 989.7 | 0.00000 |
| fixed-256 / bm25 + rerank | 0.389 | 0.385 | 0.431 | 0.477 | 0.167 | 459.2 | 606.2 | 0.00000 |
| recursive-512 / bm25 | 0.332 | 0.326 | 0.402 | 0.392 | 0.143 | 0.5 | 0.7 | 0.00000 |
| fixed-256 / bm25 | 0.311 | 0.300 | 0.381 | 0.377 | 0.129 | 0.5 | 0.8 | 0.00000 |

Index per chunker: `recursive-512` 14986 docs → 31987 chunks; `fixed-256` 14986 docs → 57246 chunks.

## Answer quality

| Dataset | Config | Why | Judge | Faithfulness | Citation acc. | Correctness | Abstain | p50 ms | $/query (gen) |
|---|---|---|---|---|---|---|---|---|---|
| SciFact | recursive-512 / hybrid + rerank | best nDCG@10 | claude-code:claude-opus-5-6 | 0.93 | 0.96 | – | 0.00 | 8679 | 0.0000 |
| SciFact | recursive-512 / dense | dense baseline | claude-code:claude-opus-5-6 | 0.83 | 0.83 | – | 0.00 | 7384 | 0.0000 |
| FiQA | recursive-512 / dense + rerank | best nDCG@10 | claude-code:claude-opus-5-6 | 0.98 | 1.00 | – | 0.00 | 7999 | 0.0000 |
| FiQA | recursive-512 / dense | dense baseline | claude-code:claude-opus-5-6 | 1.00 | 1.00 | – | 0.00 | 8326 | 0.0000 |
| FinanceBench | structure-1200 / hybrid + rerank | best nDCG@10 | claude-code:claude-opus-5-6 | 0.96 | 1.00 | 0.38 | 0.00 | 9318 | 0.0000 |
| FinanceBench | structure-1200 / dense | dense baseline | claude-code:claude-opus-5-6 | 0.96 | 1.00 | 0.38 | 0.00 | 7406 | 0.0000 |

Each cell answered n=4 seeded queries. Faithfulness = share of claims supported by the retrieved contexts; citation accuracy = share of `[n]` markers whose chunk supports the sentence; correctness = agreement with the reference answer (FinanceBench only).

With n=4 queries per cell (the LLM call budget), one query moves a score by up to 0.25: read these as a sanity check that real answers are grounded and cited, not as a ranking of configurations.

$/query shows 0 because Claude Code calls are covered by the subscription login, not billed per token; the Anthropic API path records real token cost here.

## Environment

- Machine: AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD (16 logical CPUs), Windows-11-10.0.26300-SP0, device: cpu
- Python 3.12.7, torch 2.16.0+cpu, ragline 0.1.0
- Latency is wall-clock per `retrieve()` call (query embedding + search + fusion + rerank), single process, sequential queries, after warm-up queries; p50/p95 over all queries of the cell.
- Cost per query is what `p.cost` tracked for that cell (local models cost $0).

- Grid: chunkers ['fixed-256', 'recursive-512', 'fixed-800', 'recursive-800', 'structure-1200', 'semantic'] × modes ['dense', 'bm25', 'hybrid'] × rerank [False, True]; depth 30 chunks/query, 50 candidates per retriever, rerank top-30.

## What was real and what was faked

| Component | Used | Real model / API? |
|---|---|---|
| Embedder | `sentence-transformers` sentence-transformers/all-MiniLM-L6-v2 | yes, local model on cpu |
| Reranker | `cross-encoder` cross-encoder/ms-marco-MiniLM-L-6-v2 | yes, local cross-encoder |
| Answer LLM | `claude` claude-code:claude-sonnet-5-6 | yes, Claude via the local Claude Code CLI (subscription login, no API key) |
| Judge | `claude` claude-code:claude-opus-5-6 | yes, Claude via the local Claude Code CLI (subscription login, no API key) |

Answer quality was re-run on its own on 2026-12-25T03:54:57+00:00 (`--answers-only`, 49 LLM calls); the retrieval tables come from the main run.

Answer-quality scores were produced by **judge: claude-code:claude-opus-5-6**.

Retrieval metrics (nDCG, recall, MRR) are exact computations against the datasets' human relevance judgements and never depend on an LLM.

## Caveats

- Subsampled corpora contain every relevant document plus random distractors, which is easier than the full corpus: compare configurations *within* this report, not with published full-BEIR numbers.
- FinanceBench relevance is page-level: a chunk counts when it comes from the right filing and its page range overlaps an evidence page. Bigger chunks span more pages, which slightly favours them.
- One run per cell; latency depends on the machine and is indicative only.
