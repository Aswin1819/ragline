"""Benchmark harness: datasets, metrics, LLM judge, grid runner and report.

The harness answers one question with numbers: *which pipeline configuration
retrieves and answers best on real data, and what does it cost?*

* :mod:`.datasets` - downloads/loads BEIR SciFact, BEIR FiQA and a FinanceBench
  PDF subset into ``data/`` (deterministic subsampling, recorded in ``meta``).
* :mod:`.metrics` - recall@k, nDCG@10, MRR@k, precision@k, chunk->doc
  aggregation and latency percentiles (pure functions).
* :mod:`.judge` - LLM-as-judge for faithfulness, citation accuracy and answer
  correctness, with an offline heuristic fallback.
* :mod:`.runner` - the grid runner (chunkers x retrieval modes x rerank).
* :mod:`.report` - renders ``bench/RESULTS.md`` and the CI quality gate.

Heavy imports (the runtime, models) happen lazily inside the runner, so
importing :mod:`ragline.bench.metrics` stays cheap.
"""

from __future__ import annotations

__all__ = ["datasets", "judge", "metrics", "report", "runner"]
