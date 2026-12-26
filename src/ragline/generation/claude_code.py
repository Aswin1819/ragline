"""Claude via the local Claude Code CLI (the user's own subscription login).

Why it exists: for local development and benchmarking, the person running
Ragline usually has Claude Code signed in but no API key. This client runs
``claude -p`` headlessly, one turn, no tools, and parses its JSON output, so
answers and the LLM judge use real Claude without an ``ANTHROPIC_API_KEY``.
The API client (``type: claude`` with ``LLM_PROVIDER=anthropic``) stays the
production path.

Safety rules for the subprocess:

* ``ANTHROPIC_API_KEY`` is removed from its environment, so a run can never
  bill an API key by accident; ``CLAUDE_CODE_OAUTH_TOKEN`` passes through.
* ``CLAUDECODE`` is removed, so the CLI does not refuse to start when Ragline
  itself runs inside a Claude Code session.
* No tools (``--tools ""``), no MCP servers, no user/project settings (so no
  plugins or hooks), no saved session, and an empty temporary working
  directory, so no CLAUDE.md is read. The CLI only turns text into text.

Usage counts against the subscription, not dollars: ``usd`` is reported as 0
and the CLI's own notional cost is kept in ``LLMResponse.raw``.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from typing import Any

from ..interfaces import LLMClient
from ..registry import register
from ..types import LLMResponse

_DROP_ENV = ("ANTHROPIC_API_KEY", "CLAUDECODE")


class ClaudeCodeError(RuntimeError):
    """The CLI ran but reported an error (``is_error: true``), or could not run at all."""


def build_command(executable: str, model: str, system_prompt_file: str, max_turns: int = 1) -> list[str]:
    """The system prompt goes in a file, never on the command line: on Windows the
    npm shim ``claude.cmd`` runs under cmd.exe, which would interpret characters
    such as ``%``, ``&`` and ``"`` in an argument."""
    return [
        executable,
        "-p",
        "--output-format",
        "json",
        "--model",
        model,
        "--max-turns",
        str(max_turns),
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "project",  # cwd is an empty temp dir, so this loads nothing
        "--no-session-persistence",
        "--system-prompt-file",
        system_prompt_file,
    ]


def subprocess_env(base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    for k in _DROP_ENV:
        env.pop(k, None)
    return env


def parse_output(stdout: str) -> dict[str, Any]:
    """Parse ``--output-format json``; raise ClaudeCodeError on ``is_error`` or bad output."""
    text = stdout.strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        # some CLI versions print a JSON array of events; the last one is the result
        try:
            events = json.loads(text) if text.startswith("[") else [json.loads(x) for x in text.splitlines() if x]
        except json.JSONDecodeError as e:
            raise ClaudeCodeError(f"Claude Code returned non-JSON output: {text[:300]!r}") from e
        obj = next((ev for ev in reversed(events) if isinstance(ev, dict) and ev.get("type") == "result"), {})
    if isinstance(obj, list):
        obj = next((ev for ev in reversed(obj) if isinstance(ev, dict) and ev.get("type") == "result"), {})
    if not isinstance(obj, dict) or "result" not in obj and not obj.get("is_error"):
        raise ClaudeCodeError(f"Claude Code output has no result: {text[:300]!r}")
    if obj.get("is_error"):
        detail = str(obj.get("result") or obj.get("subtype") or "unknown error")
        hint = ""
        if any(w in detail.lower() for w in ("login", "auth", "credential", "expired", "401", "/login")):
            hint = " Sign in again with `claude auth login` (or set CLAUDE_CODE_OAUTH_TOKEN)."
        raise ClaudeCodeError(f"Claude Code reported an error: {detail[:400]}.{hint}")
    return obj


def _kill_tree(proc: subprocess.Popen[str]) -> None:
    """Stop the CLI and everything it started. On Windows ``claude`` is an npm
    ``.cmd`` shim: killing only ``cmd.exe`` leaves the real CLI running with our
    output pipe open, so reading the pipe would still block until it exits."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, check=False)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()


def run_with_timeout(cmd: list[str], stdin: str, timeout: float, cwd: str, exe: str) -> tuple[str, str, int]:
    """Run ``cmd`` with ``stdin``; on timeout kill its whole process tree and raise ClaudeCodeError."""
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
            env=subprocess_env(),
            start_new_session=sys.platform != "win32",  # own process group, so killpg reaches children
        )
    except OSError as e:
        raise ClaudeCodeError(f"Could not run {exe}: {e}") from e
    try:
        out, err = proc.communicate(stdin, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        _kill_tree(proc)
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        raise ClaudeCodeError(f"Claude Code timed out after {timeout:.0f}s") from e
    return out, err, proc.returncode


@register("llm", "claude-code")
class ClaudeCodeClient(LLMClient):
    """LLM client that shells out to ``claude -p`` (one turn, no tools)."""

    def __init__(
        self, model: str = "opus", executable: str | None = None, timeout: float = 300.0, max_turns: int = 1, **_: Any
    ) -> None:
        exe = executable or os.environ.get("RAGLINE_CLAUDE_BIN") or shutil.which("claude")
        if not exe:
            raise ClaudeCodeError(
                "The `claude` CLI was not found on PATH (set RAGLINE_CLAUDE_BIN, or use LLM_PROVIDER=anthropic / fake)."
            )
        self.executable = exe
        self.cli_model = model  # what the CLI gets: an alias or a full model ID
        self.model = f"claude-code:{model}"  # what reports show
        self.timeout = timeout
        self.max_turns = max_turns
        self.calls = 0

    def complete(self, system: str, prompt: str, max_tokens: int = 800, temperature: float = 0.0) -> LLMResponse:
        # max_tokens/temperature: the CLI picks its own limits and sampling.
        self.calls += 1
        with tempfile.TemporaryDirectory(prefix="ragline-cc-") as cwd:
            system_file = os.path.join(cwd, "system.txt")
            with open(system_file, "w", encoding="utf-8") as fh:
                fh.write(system)
            cmd = build_command(self.executable, self.cli_model, system_file, self.max_turns)
            stdout, stderr, returncode = run_with_timeout(cmd, prompt, self.timeout, cwd, self.executable)
        if not stdout.strip():
            raise ClaudeCodeError(f"Claude Code exited {returncode} with no output: {stderr.strip()[:400]}")
        obj = parse_output(stdout)
        usage = obj.get("usage") or {}
        inp = (
            int(usage.get("input_tokens") or 0)
            + int(usage.get("cache_read_input_tokens") or 0)
            + int(usage.get("cache_creation_input_tokens") or 0)
        )
        model_used = next(iter(obj.get("modelUsage") or {}), None) or self.cli_model
        return LLMResponse(
            text=str(obj.get("result") or ""),
            model=f"claude-code:{model_used}",
            input_tokens=inp,
            output_tokens=int(usage.get("output_tokens") or 0),
            raw={
                "notional_usd": obj.get("total_cost_usd"),
                "duration_ms": obj.get("duration_ms"),
                "num_turns": obj.get("num_turns"),
            },
        )


# -- provider selection --------------------------------------------------------

PROVIDERS = {"claude_code": "claude-code", "claude-code": "claude-code", "anthropic": "claude", "fake": "fake"}


def resolve_llm_spec(spec: dict[str, Any], env: dict[str, str] | None = None) -> dict[str, Any]:
    """Pick the transport for a ``type: claude`` LLM from ``LLM_PROVIDER``.

    * ``LLM_PROVIDER=fake`` forces the fake LLM everywhere.
    * ``claude_code`` / ``anthropic`` decide how ``type: claude`` is served.
    * Unset: the API when ``ANTHROPIC_API_KEY`` is set, otherwise the local
      Claude Code CLI if it is installed, otherwise the API client (which then
      raises its clear "no credentials" error).

    Explicit ``type: fake`` / ``type: claude-code`` in a config are left alone
    (tests rely on that).
    """
    environ: Mapping[str, str] = os.environ if env is None else env
    spec = dict(spec)
    kind = spec.get("type")
    choice = (environ.get("LLM_PROVIDER") or "").strip().lower()
    if choice and choice not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of claude_code, anthropic, fake (got {choice!r})")
    if choice == "fake":
        return {"type": "fake"}
    if kind != "claude":
        return spec
    if not choice:
        if environ.get("ANTHROPIC_API_KEY"):
            choice = "anthropic"
        elif environ.get("RAGLINE_CLAUDE_BIN") or shutil.which("claude"):
            choice = "claude_code"
        else:
            choice = "anthropic"
    spec["type"] = PROVIDERS[choice]
    if spec["type"] == "claude-code":
        spec.pop("effort", None)
        spec.pop("fallbacks", None)
    return spec
