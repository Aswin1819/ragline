"""The claude_code provider: CLI command, env hygiene, output parsing, provider
selection, bench budget and the --answers-only path. ``run_with_timeout`` is
mocked, so nothing here calls the real CLI (except the process-tree timeout
test, which runs a small Python child that never answers)."""

import json
import sys
import time
from types import SimpleNamespace

import pytest
import yaml

from ragline.generation import claude_code as cc
from tests.test_bench_runner import _write_corpus


def _ok(result: str, **extra) -> str:
    return json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": result,
            "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 7},
            "modelUsage": {"claude-opus-5-6": {}},
            "total_cost_usd": 0.01,
            **extra,
        }
    )


class FakeRun:
    """Stands in for the CLI process; replies by prompt content and records each call."""

    def __init__(self, reply=None):
        self.calls = []
        self.reply = reply or self.default

    @staticmethod
    def default(cmd, prompt):
        with open(cmd[cmd.index("--system-prompt-file") + 1], encoding="utf-8") as fh:
            system = fh.read()
        if "connectivity check" in system:
            return _ok("OK")
        if '"claims"' in prompt:
            return _ok(
                json.dumps(
                    {
                        "claims": [{"claim": "c", "supported": True}],
                        "citations": [{"id": 1, "supported": True}],
                        "correctness": None,
                        "reason": "fine",
                    }
                )
            )
        return _ok("Glaciers carve valleys as they move [1].")

    def __call__(self, cmd, **kw):
        self.calls.append(SimpleNamespace(cmd=cmd, **kw))
        return SimpleNamespace(returncode=0, stdout=self.reply(cmd, kw["input"]), stderr="")


def use_cli(monkeypatch, run) -> None:
    """Route ClaudeCodeClient's process call to ``run(cmd, input=, cwd=, env=)``."""

    def fake(cmd, stdin, timeout, cwd, exe):
        r = run(cmd, input=stdin, cwd=cwd, env=cc.subprocess_env())
        return r.stdout, r.stderr, r.returncode

    monkeypatch.setattr(cc, "run_with_timeout", fake)


@pytest.fixture
def fake_cli(monkeypatch):
    run = FakeRun()
    use_cli(monkeypatch, run)
    monkeypatch.setenv("RAGLINE_CLAUDE_BIN", "claude-test")
    return run


def test_command_has_no_tools_no_mcp_no_settings():
    cmd = cc.build_command("claude", "opus", "sys.txt")
    assert cmd[:2] == ["claude", "-p"]
    assert cmd[cmd.index("--output-format") + 1] == "json"
    assert cmd[cmd.index("--max-turns") + 1] == "1"
    assert cmd[cmd.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in cmd and "--no-session-persistence" in cmd
    assert cmd[cmd.index("--model") + 1] == "opus"
    assert cmd[cmd.index("--system-prompt-file") + 1] == "sys.txt"
    assert "--system-prompt" not in cmd  # never on the command line (cmd.exe quoting on Windows)


def test_env_drops_api_key_and_nesting_guard():
    env = cc.subprocess_env({"ANTHROPIC_API_KEY": "sk", "CLAUDECODE": "1", "CLAUDE_CODE_OAUTH_TOKEN": "t", "PATH": "x"})
    assert "ANTHROPIC_API_KEY" not in env and "CLAUDECODE" not in env
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "t" and env["PATH"] == "x"


def test_parse_output_success_error_and_garbage():
    assert cc.parse_output(_ok("hi"))["result"] == "hi"
    with pytest.raises(cc.ClaudeCodeError, match="login"):
        cc.parse_output(
            json.dumps({"type": "result", "is_error": True, "result": "Invalid API key · Please run /login"})
        )
    with pytest.raises(cc.ClaudeCodeError, match="non-JSON"):
        cc.parse_output("Error: something broke")
    events = json.dumps([{"type": "system"}, json.loads(_ok("from list"))])
    assert cc.parse_output(events)["result"] == "from list"


def test_complete_runs_cli_with_prompt_on_stdin(fake_cli, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("CLAUDECODE", "1")
    client = cc.ClaudeCodeClient(model="sonnet")
    r = client.complete("Be brief.", "Question: why?")
    assert r.text == "Glaciers carve valleys as they move [1]."
    assert r.model == "claude-code:claude-opus-5-6" and client.model == "claude-code:sonnet"
    assert r.input_tokens == 15 and r.output_tokens == 7 and r.raw["notional_usd"] == 0.01
    call = fake_cli.calls[0]
    assert call.input == "Question: why?" and call.cmd[0] == "claude-test"
    assert call.cmd[call.cmd.index("--model") + 1] == "sonnet"
    assert "ANTHROPIC_API_KEY" not in call.env and "CLAUDECODE" not in call.env
    assert "ragline-cc-" in call.cwd


def test_complete_raises_clear_errors(monkeypatch):
    monkeypatch.setenv("RAGLINE_CLAUDE_BIN", "claude-test")
    client = cc.ClaudeCodeClient()
    use_cli(
        monkeypatch,
        FakeRun(lambda cmd, p: json.dumps({"type": "result", "is_error": True, "result": "OAuth token has expired"})),
    )
    with pytest.raises(cc.ClaudeCodeError, match="expired"):
        client.complete("s", "p")
    use_cli(monkeypatch, lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="boom"))
    with pytest.raises(cc.ClaudeCodeError, match="boom"):
        client.complete("s", "p")


def test_timeout_kills_the_whole_process_tree(tmp_path):
    """Regression: on Windows `claude` is a .cmd shim, and killing only the shim left
    the real CLI holding the output pipe, so a 4 s timeout took 30 s (the child's
    full run). The child here starts a grandchild that keeps stdout open."""
    child = tmp_path / "child.py"
    child.write_text(
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    started = time.monotonic()
    with pytest.raises(cc.ClaudeCodeError, match="timed out"):
        cc.run_with_timeout([sys.executable, str(child)], "prompt", 2, str(tmp_path), "child")
    assert time.monotonic() - started < 20


def test_resolve_llm_spec_matrix():
    claude = {"type": "claude", "model": "claude-sonnet-5-6", "effort": "low"}
    r = cc.resolve_llm_spec(claude, {"LLM_PROVIDER": "claude_code"})
    assert r == {"type": "claude-code", "model": "claude-sonnet-5-6"}
    assert cc.resolve_llm_spec(claude, {"LLM_PROVIDER": "anthropic"})["type"] == "claude"
    assert cc.resolve_llm_spec(claude, {"LLM_PROVIDER": "fake"}) == {"type": "fake"}
    assert cc.resolve_llm_spec({"type": "fake"}, {"LLM_PROVIDER": "claude_code"}) == {"type": "fake"}
    assert cc.resolve_llm_spec(claude, {"ANTHROPIC_API_KEY": "k"})["type"] == "claude"
    assert cc.resolve_llm_spec(claude, {"RAGLINE_CLAUDE_BIN": "claude"})["type"] == "claude-code"
    with pytest.raises(ValueError):
        cc.resolve_llm_spec(claude, {"LLM_PROVIDER": "openai"})


def test_pipeline_uses_provider_from_env(pipeline, monkeypatch):
    from ragline.config import Component

    monkeypatch.setenv("LLM_PROVIDER", "fake")
    pipeline.cfg.generation.llm = Component(type="claude", model="claude-sonnet-5-6")
    pipeline._llm = None
    pipeline.ingest()
    a = pipeline.answer("How much electricity does a solar panel produce?")
    assert a.usage["model"] == "fake"


def test_bench_probe_failure_falls_back_and_says_why(monkeypatch):
    from ragline.bench.runner import _make_llm

    monkeypatch.setenv("RAGLINE_CLAUDE_BIN", "claude-test")
    monkeypatch.setenv("LLM_PROVIDER", "claude_code")
    use_cli(
        monkeypatch,
        FakeRun(lambda cmd, p: json.dumps({"type": "result", "is_error": True, "result": "Please run /login"})),
    )
    info = {}
    llm = _make_llm({"type": "claude", "model": "opus"}, "llm", info, {"used": 0, "max": 50}, {})
    assert llm.model == "fake"
    assert info["llm"]["provider"] == "claude-code"
    assert "Claude Code unavailable" in info["llm"]["fallback"] and "/login" in info["llm"]["fallback"]


def test_budgeted_llm_stops_at_cap(fake_cli):
    from ragline.bench.runner import BudgetedLLM, LLMBudgetExceeded

    b = BudgetedLLM(cc.ClaudeCodeClient(), {"used": 0, "max": 2})
    b.complete("s", "p")
    b.complete("s", "p")
    with pytest.raises(LLMBudgetExceeded):
        b.complete("s", "p")
    assert len(fake_cli.calls) == 2


def test_answers_only_uses_claude_code_within_budget(tmp_path, fake_cli, monkeypatch):
    from ragline.bench.runner import bench_main

    monkeypatch.setenv("LLM_PROVIDER", "claude_code")
    _write_corpus(tmp_path / "synthetic")
    cfg = {
        "name": "unit",
        "seed": 1,
        "data_dir": str(tmp_path / "data"),
        "cache_dir": str(tmp_path / "cache"),
        "results_dir": str(tmp_path / "results"),
        "report_path": str(tmp_path / "RESULTS.md"),
        "datasets": [{"name": "synthetic", "path": str(tmp_path / "synthetic")}],
        "chunkers": {"recursive-200": {"type": "recursive", "chunk_size": 200, "chunk_overlap": 20}},
        "modes": ["dense", "hybrid"],
        "rerank": [False],
        "embedder": {"type": "fake"},
        "reranker": {"type": "fake"},
        "llm": {"type": "claude", "model": "opus"},
        "judge_llm": {"type": "claude", "model": "sonnet"},
        "depth": 10,
        "candidates": 20,
        "warmup": 0,
        "answers": {"enabled": True, "n_queries": 6, "max_llm_calls": 9},
    }
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # 1) retrieval run with fakes (LLM_PROVIDER=fake), then 2) answers only with the CLI
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    first = json.loads(bench_main(str(path), report=False).read_text(encoding="utf-8"))
    assert first["judge"] == "fake (offline heuristic)"
    assert "LLM_PROVIDER=fake" in first["env"]["components"]["llm"]["fallback"]
    n_cli_calls_before = len(fake_cli.calls)
    assert n_cli_calls_before == 0

    monkeypatch.setenv("LLM_PROVIDER", "claude_code")
    out = bench_main(str(path), answers_only=True)
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["rows"] == first["rows"]  # retrieval untouched
    assert res["judge"] == "claude-code:sonnet"
    assert res["env"]["components"]["llm"]["provider"] == "claude-code"
    used = res["env"]["components"]["llm_budget"]["used"]
    assert used == len(fake_cli.calls) <= 9  # cap held, probes included
    assert all(a["judge"] == "claude-code:sonnet" for a in res["answers"])
    assert sum(a["n_answered"] for a in res["answers"]) >= 2
    md = (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    assert "claude-code" in md
