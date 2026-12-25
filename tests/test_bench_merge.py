"""Partial (--only) benchmark runs merge into the existing results file."""

from ragline.bench.runner import merge_results


def test_merge_replaces_only_rerun_datasets() -> None:
    old = {
        "datasets": {"a": {"n": 1}, "b": {"n": 2}},
        "elapsed_s": 10,
        "rows": [{"dataset": "a", "v": 1}, {"dataset": "b", "v": 2}],
        "answers": [{"dataset": "b"}],
        "ingest": [{"dataset": "a"}],
    }
    new = {
        "datasets": {"b": {"n": 3}},
        "elapsed_s": 5,
        "rows": [{"dataset": "b", "v": 9}],
        "answers": [],
        "ingest": [{"dataset": "b"}],
    }
    m = merge_results(old, new)
    assert m["datasets"] == {"a": {"n": 1}, "b": {"n": 3}}
    assert m["rows"] == [{"dataset": "a", "v": 1}, {"dataset": "b", "v": 9}]
    assert m["answers"] == [] and len(m["ingest"]) == 2 and m["elapsed_s"] == 15
