"""``python -m ragline.bench`` - run a benchmark config, render the report, or apply the CI gate.

Examples::

    python -m ragline.bench bench/configs/ci.yaml
    python -m ragline.bench bench/configs/full.yaml --only scifact fiqa
    python -m ragline.bench --report bench/results/full.json            # re-render RESULTS.md
    python -m ragline.bench --gate bench/results/ci.json bench/thresholds.yaml
    python -m ragline.bench --download scifact fiqa financebench       # fetch data only
    LLM_PROVIDER=claude_code python -m ragline.bench bench/configs/full.yaml --answers-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m ragline.bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("config", nargs="?", help="bench YAML (e.g. bench/configs/ci.yaml)")
    ap.add_argument("--only", nargs="+", help="run only these datasets")
    ap.add_argument(
        "--answers-only",
        action="store_true",
        help="re-run only answer generation + judge against the existing results file",
    )
    ap.add_argument("--no-report", action="store_true", help="skip rendering RESULTS.md")
    ap.add_argument(
        "--report", nargs="+", metavar=("RESULTS_JSON", "OUT_MD"), help="render a report from an existing results file"
    )
    ap.add_argument("--gate", nargs=2, metavar=("RESULTS_JSON", "THRESHOLDS_YAML"), help="apply the quality gate")
    ap.add_argument("--download", nargs="+", metavar="DATASET", help="download datasets and exit")
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args(argv)

    if a.gate:
        from .report import gate_main

        return gate_main(*a.gate)
    if a.report:
        from .report import write_report

        src = Path(a.report[0])
        out = Path(a.report[1]) if len(a.report) > 1 else Path("bench/RESULTS.md")
        print(write_report(json.loads(src.read_text(encoding="utf-8")), out))
        return 0
    if a.download:
        from .datasets import load_dataset

        for name in a.download:
            ds = load_dataset(name, data_dir=a.data_dir)
            print(f"{name}: {len(ds.queries)} queries, meta={ds.meta}")
        return 0
    if not a.config:
        ap.error("a config path is required (or --gate/--report/--download)")
    from .runner import bench_main

    bench_main(a.config, only=a.only, report=not a.no_report, answers_only=a.answers_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
