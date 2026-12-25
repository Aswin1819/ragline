"""HTTP API and CLI entry point, offline (fake embedder and LLM, local store)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragline.api.app import _public, create_app, create_ui_app


@pytest.fixture
def client(pipeline, tmp_path: Path):
    pipeline.ingest()
    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "full.json").write_text(
        json.dumps(
            {
                "name": "full",
                "created_at": "2026-12-24T21:52:00",
                "rows": [{"dataset": "scifact", "mode": "dense", "ndcg@10": 0.69}],
                "datasets": {"scifact": {"queries": 300}},
                "answers": [{"dataset": "scifact", "faithfulness": 0.9}],
                "judge": "claude-opus-5-6",
            }
        ),
        encoding="utf-8",
    )
    (bench / "broken.json").write_text("{not json", encoding="utf-8")
    with TestClient(create_app(pipeline, bench_dir=bench), headers={"X-Ragline": "1"}) as c:
        yield c


def test_health_and_stats_hide_local_paths(client) -> None:
    assert client.get("/api/health").json()["status"] == "ok"
    stats = client.get("/api/stats").json()
    blob = json.dumps(stats)
    assert str(Path.home()) not in blob
    assert not os.path.isabs(stats["config"]["state_dir"])


def test_documents_list_search_and_detail(client) -> None:
    docs = client.get("/api/documents").json()
    assert docs["total"] == 3
    hit = client.get("/api/documents", params={"q": "solar"}).json()
    assert hit["total"] == 1
    doc_id = hit["items"][0]["doc_id"]
    detail = client.get(f"/api/documents/{doc_id}").json()
    assert detail["chunks"] and all(c["doc_id"] == doc_id for c in detail["chunks"])
    assert client.get("/api/documents/nope").status_code == 404


def test_results_hide_local_file_paths(client) -> None:
    res = client.post("/api/retrieve", json={"query": "solar", "k": 3}).json()
    blob = json.dumps(res)
    assert "file://" not in blob and str(Path.home().as_posix()) not in blob


def test_retrieve_compare_and_answer(client) -> None:
    res = client.post("/api/retrieve", json={"query": "solar panels", "k": 3, "mode": "hybrid"}).json()
    assert 0 < len(res["results"]) <= 3 and "timings_ms" in res
    cmp = client.post(
        "/api/compare",
        json={"query": "wind", "k": 2, "configs": [{"mode": "dense"}, {"mode": "bm25"}]},
    ).json()
    assert [r["label"] for r in cmp["runs"]] == ["dense", "bm25"]
    ans = client.post("/api/answer", json={"query": "How efficient are solar panels?"}).json()
    assert "text" in ans and "citations" in ans


def test_bad_retrieval_mode_is_a_client_error(client) -> None:
    r = client.post("/api/retrieve", json={"query": "x", "mode": "bogus"})
    assert 400 <= r.status_code < 500


def test_unknown_version_is_404(client) -> None:
    assert client.post("/api/versions/v999/activate").status_code == 404


def test_half_built_version_is_409(client, pipeline) -> None:
    staging = pipeline.store.create_version(pipeline.embedder.dim, "fp")
    r = client.post(f"/api/versions/{staging}/activate")
    assert r.status_code == 409 and "only finished versions" in r.json()["detail"]


def test_posts_need_the_client_header(client) -> None:
    r = client.post("/api/ingest")  # the client sends the header
    assert r.status_code == 200
    bare = TestClient(client.app)
    r = bare.post("/api/ingest")
    assert r.status_code == 403 and "X-Ragline" in r.json()["detail"]
    assert bare.get("/api/health").status_code == 200  # reads need nothing


def test_filter_typos_are_422(client) -> None:
    r = client.post("/api/retrieve", json={"query": "x", "filters": {"source": {"$eqq": "web"}}})
    assert r.status_code == 422 and "unknown operator" in r.json()["detail"]
    r = client.post("/api/retrieve", json={"query": "x", "filters": {"source": {"$in": "web"}}})
    assert r.status_code == 422


def test_paging_is_validated(client) -> None:
    assert client.get("/api/documents", params={"limit": -1}).status_code == 422
    assert client.get("/api/documents", params={"offset": -5}).status_code == 422


def test_bench_returns_answer_fields_and_skips_broken_files(client) -> None:
    runs = client.get("/api/bench").json()["runs"]
    assert [r["name"] for r in runs] == ["full"]
    assert runs[0]["judge"] == "claude-opus-5-6"
    assert runs[0]["answers"] and runs[0]["datasets"]


def test_static_ui_revalidates(client) -> None:
    r = client.get("/ui/app.js")
    assert r.status_code == 200
    assert r.headers["cache-control"] == "no-cache"
    ui = TestClient(create_ui_app("http://localhost:8107"))
    assert ui.get("/app.js").headers["cache-control"] == "no-cache"
    assert "localhost:8107" in ui.get("/config.js").text


def test_public_redacts_secrets_and_dsn_passwords() -> None:
    out = _public(
        {
            "api_key": "sk-123",
            "token": "t",
            "max_tokens": 512,
            "dsn": "postgresql://user:hunter2@db:5432/x",
            "dsn_at": "postgresql://user:p@ss@db/x",
            "libpq": "host=db user=r password=hunter2 dbname=x",
            "uri": Path.cwd().joinpath("docs", "a.md").as_uri(),
            "nested": [{"password": "p"}],
        }
    )
    assert out["api_key"] == "***" and out["token"] == "***" and out["nested"][0]["password"] == "***"
    assert out["max_tokens"] == 512
    assert "hunter2" not in out["dsn"] and out["dsn"].startswith("postgresql://user:***@")
    assert out["dsn_at"] == "postgresql://user:***@db/x"
    assert "hunter2" not in out["libpq"] and "password=***" in out["libpq"]
    assert out["uri"] == "docs/a.md"


def _run_cli(monkeypatch, *args: str) -> int:
    from ragline import cli

    monkeypatch.delenv("RAGLINE_DEBUG", raising=False)
    monkeypatch.setattr("sys.argv", ["ragline", *args])
    try:
        cli.main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def test_cli_user_errors_exit_cleanly(monkeypatch, capsys, tmp_path: Path, pipeline) -> None:
    # missing config -> usage error (exit 2), no traceback
    assert _run_cli(monkeypatch, "query", "x", "-c", str(tmp_path / "missing.yaml")) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_cli_help_exits_zero(monkeypatch) -> None:
    assert _run_cli(monkeypatch, "--help") == 0


def test_cli_unknown_version_is_one_clean_line(monkeypatch, capsys, tmp_path: Path, docs_dir: Path) -> None:
    import yaml

    cfg = tmp_path / "rag.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "state_dir": str(tmp_path / "st"),
                "sources": [{"type": "local", "path": str(docs_dir)}],
                "embedder": {"type": "fake", "dim": 32},
                "generation": {"llm": {"type": "fake"}},
                "rerank": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    assert _run_cli(monkeypatch, "rollback", "v-nope", "-c", str(cfg)) == 1
    out = capsys.readouterr()
    assert "unknown version" in out.out + out.err and "Traceback" not in out.out + out.err


def test_cli_components_lists_stages(monkeypatch, capsys) -> None:
    assert _run_cli(monkeypatch, "components") == 0
    assert "chunker" in capsys.readouterr().out
