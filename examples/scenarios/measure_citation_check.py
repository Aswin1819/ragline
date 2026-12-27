"""Measure the citation checks on labelled claim/source pairs (DECISIONS D21).

    python examples/scenarios/measure_citation_check.py                  # words + default NLI model
    python examples/scenarios/measure_citation_check.py --nli MODEL ...  # other NLI models

``citation-check-pairs.jsonl`` holds 183 pairs, each labelled by hand:

* ``real`` (supported): every cited sentence from the real Claude answers in the
  helpdesk, legal and fintech scenarios, with the source(s) it cited.
* ``number_changed`` (unsupported): the same sentence with one number changed.
* ``wrong_source`` (unsupported): the same sentence paired with the closest
  chunk (BM25) from a document it does not come from. These are the hard ones:
  the 2025 travel policy for a 2026 claim, another company's 10-Q, and so on.

A check "flags" a pair when it marks the citation weak. Precision and recall are
for finding the unsupported pairs; the time is per cited sentence on this CPU.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from ragline.generation.citecheck import NliCitationCheck, WordCitationCheck
from ragline.types import Chunk, ScoredChunk

PAIRS = Path(__file__).with_name("citation-check-pairs.jsonl")


def as_answer(row: dict) -> tuple[str, list[ScoredChunk]]:
    sources = row["sources"]
    contexts = [ScoredChunk(Chunk(chunk_id=f"s#{i}", doc_id=f"s{i}", text=t), 1.0) for i, t in enumerate(sources)]
    markers = "".join(f"[{i + 1}]" for i in range(len(contexts)))
    return f"{row['claim'].rstrip('.')} {markers}.", contexts


def measure(checker, rows: list[dict]) -> dict:
    flagged, times = [], []
    for row in rows:
        text, contexts = as_answer(row)
        start = time.perf_counter()
        flagged.append(bool(checker.check(text, contexts)))
        times.append((time.perf_counter() - start) * 1000)
    bad = [r["label"] == "unsupported" for r in rows]
    tp = sum(f and b for f, b in zip(flagged, bad, strict=True))
    fp = sum(f and not b for f, b in zip(flagged, bad, strict=True))
    fn = sum(b and not f for f, b in zip(flagged, bad, strict=True))
    by_kind = Counter()
    totals = Counter(r["kind"] for r in rows)
    for f, r in zip(flagged, rows, strict=True):
        by_kind[r["kind"]] += f
    misses = [r["id"] for f, r in zip(flagged, rows, strict=True) if f != (r["label"] == "unsupported")]
    return {
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "false_alarms": f"{fp}/{totals['real']}",
        "flagged_by_kind": {k: f"{by_kind[k]}/{n}" for k, n in sorted(totals.items())},
        "ms_median": round(statistics.median(times[1:]), 1),  # the first call loads the model
        "ms_p95": round(sorted(times[1:])[int(0.95 * (len(times) - 1))], 1),
        "wrong": misses,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", nargs="*", default=["cross-encoder/nli-deberta-v3-xsmall"])
    ap.add_argument("--threshold", type=float, nargs="*", default=[0.5])
    args = ap.parse_args()
    rows = [json.loads(line) for line in PAIRS.open(encoding="utf-8")]
    print(f"{len(rows)} pairs:", dict(Counter(r["kind"] for r in rows)))
    print("words:", json.dumps(measure(WordCitationCheck(), rows)))
    for model in args.nli:
        for th in args.threshold:
            check = NliCitationCheck(model=model, threshold=th)
            check.entailment([("warm-up", "warm-up")])
            print(f"nli {model} @ {th}:", json.dumps(measure(check, rows)))
            check.numbers = False
            print(f"nli-only {model} @ {th}:", json.dumps(measure(check, rows)))


if __name__ == "__main__":
    main()
