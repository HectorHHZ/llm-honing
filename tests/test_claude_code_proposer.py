"""The Claude Code proposer, driven against a fake ``claude`` executable that records how it was called."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest

from honing.core import ContractError, ProposerAgent
from honing.e2e.components import PipelineContext
from honing.e2e.meta_harness import claude_code, method
from honing.harness.diagnosis import AgentSession
from honing.harness.proposers import DEFAULT_TOOLS, TIMEOUT_EXIT_CODE, ClaudeCodeDiagnoser, ClaudeCodeProposer
from honing.harness.proposers.claude_code import DIAGNOSIS_MCP_TOOLS, DIAGNOSIS_TOOLS, SYSTEM_READ, session_usage

FAKE_CLAUDE = """#!/bin/sh
pwd -P > "$FAKE_CLAUDE_RECORD.cwd"
for arg in "$@"; do printf '%s\\0' "$arg"; done > "$FAKE_CLAUDE_RECORD.argv"
env > "$FAKE_CLAUDE_RECORD.env"
if [ -n "$FAKE_CLAUDE_RESULT" ]; then cat "$FAKE_CLAUDE_RESULT"; else echo '{"type": "result"}'; fi
echo 'a warning' >&2
if [ -n "$FAKE_CLAUDE_CHILD" ]; then sleep 30 & echo $! > "$FAKE_CLAUDE_RECORD.child"; fi
if [ -n "$FAKE_CLAUDE_SLEEP" ]; then sleep "$FAKE_CLAUDE_SLEEP"; fi
exit "${FAKE_CLAUDE_EXIT:-0}"
"""
# The fake's own controls; the proposer passes nothing else through unless told to.
FAKE_VARIABLES = (
    "FAKE_CLAUDE_RECORD",
    "FAKE_CLAUDE_SLEEP",
    "FAKE_CLAUDE_EXIT",
    "FAKE_CLAUDE_CHILD",
    "FAKE_CLAUDE_RESULT",
)


def _proposer(tmp_path: Path, **options: Any) -> ClaudeCodeProposer:
    return ClaudeCodeProposer("opus", tmp_path / "logs", **{"inherit_environment": FAKE_VARIABLES, **options})


@pytest.fixture
def record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put the fake ``claude`` first on PATH; it writes its argv and cwd beside the returned path."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    claude = bin_dir / "claude"
    claude.write_text(FAKE_CLAUDE)
    claude.chmod(claude.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    path = tmp_path / "record"
    monkeypatch.setenv("FAKE_CLAUDE_RECORD", str(path))
    return path


def _argv(record: Path) -> list[str]:
    return record.with_suffix(".argv").read_text().split("\0")[:-1]


def _env(record: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in record.with_suffix(".env").read_text().splitlines() if "=" in line)


@pytest.mark.integration
def test_the_cli_runs_headless_in_the_workdir_with_the_skill_appended(tmp_path: Path, record: Path) -> None:
    settings = tmp_path / "settings.json"
    proposer = _proposer(tmp_path, effort="max", settings=settings)
    workdir = tmp_path / "archive"
    workdir.mkdir()

    assert isinstance(proposer, ProposerAgent)
    assert proposer.run("Run iteration 1.", workdir, instructions="# Meta-Harness") == 0

    assert Path(record.with_suffix(".cwd").read_text().strip()) == workdir.resolve()
    argv = _argv(record)
    assert argv[:3] == ["-p", "Run iteration 1.", "--output-format"]
    # Tools are approved by name, so permission rules and the sandbox still apply.
    assert "--dangerously-skip-permissions" not in argv
    assert argv[argv.index("--settings") + 1] == str(settings)
    assert argv[argv.index("--model") + 1] == "opus"
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert argv[argv.index("--tools") + 1] == ",".join(DEFAULT_TOOLS)
    start = argv.index("--allowedTools") + 1
    assert tuple(argv[start : start + len(DEFAULT_TOOLS)]) == DEFAULT_TOOLS
    assert {"--disable-slash-commands", "--strict-mcp-config", "--verbose"} <= set(argv)
    assert argv[argv.index("--append-system-prompt") + 1] == (
        "Follow these skill instructions:\n\n## Skill: meta-harness\n# Meta-Harness\n\n"
    )
    assert argv[argv.index("--effort") + 1] == "max"
    assert (tmp_path / "logs/session-0.jsonl").read_text() == '{"type": "result"}\n'
    assert (tmp_path / "logs/session-0.stderr").read_text() == "a warning\n"


@pytest.mark.integration
def test_each_session_gets_its_own_log_and_returns_the_cli_exit_code(
    tmp_path: Path, record: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proposer = _proposer(tmp_path)
    proposer.run("first", tmp_path, instructions="")
    monkeypatch.setenv("FAKE_CLAUDE_EXIT", "3")

    assert proposer.run("second", tmp_path, instructions="") == 3
    assert (tmp_path / "logs/session-1.jsonl").exists()
    assert "--effort" not in _argv(record) and "--settings" not in _argv(record)


@pytest.mark.integration
def test_a_session_past_its_timeout_is_killed_with_what_it_started_and_reports_124(
    tmp_path: Path, record: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_SLEEP", "5")
    monkeypatch.setenv("FAKE_CLAUDE_CHILD", "1")
    proposer = _proposer(tmp_path, timeout_seconds=0.5)

    assert proposer.run("slow", tmp_path, instructions="") == TIMEOUT_EXIT_CODE

    # A command the agent started, here a background sleep, dies with the session.
    child = int(record.with_suffix(".child").read_text())
    deadline = time.monotonic() + 5
    while _alive(child) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _alive(child)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.integration
def test_the_cli_sees_only_a_minimal_environment(
    tmp_path: Path, record: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("AWS_SECRET_ACCESS_KEY", "WANDB_API_KEY", "HF_TOKEN", "CLAUDECODE"):
        monkeypatch.setenv(name, "secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "the proposer's own key")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "0")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy")

    _proposer(tmp_path, inherit_environment=(*FAKE_VARIABLES, "HTTPS_PROXY")).run("x", tmp_path, instructions="")

    env = _env(record)
    assert not {"AWS_SECRET_ACCESS_KEY", "WANDB_API_KEY", "HF_TOKEN", "CLAUDECODE"} & set(env)
    assert env["ANTHROPIC_API_KEY"] == "the proposer's own key" and env["CLAUDE_CODE_USE_BEDROCK"] == "0"
    assert env["HTTPS_PROXY"] == "http://proxy" and env["HOME"] == os.environ["HOME"]


@pytest.mark.integration
def test_a_base_url_points_the_cli_at_another_api(tmp_path: Path, record: Path) -> None:
    _proposer(tmp_path, base_url="http://127.0.0.1:30000").run("x", tmp_path, instructions="")

    assert _env(record)["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:30000"


@pytest.mark.unit
def test_inherit_environment_takes_names_only(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="names variables"):
        ClaudeCodeProposer("opus", tmp_path, inherit_environment=("KEY=value",))


@pytest.mark.unit
def test_a_missing_cli_is_a_contract_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))

    with pytest.raises(ContractError, match="claude"):
        ClaudeCodeProposer("opus", tmp_path / "logs").run("x", tmp_path, instructions="")


@pytest.mark.unit
def test_the_pipeline_factories_write_the_settings_and_place_the_archive(tmp_path: Path) -> None:
    context = PipelineContext(root=tmp_path / "repo", work_dir=tmp_path / "run-7")
    context.work_dir.mkdir()
    deny = {"permissions": {"deny": ["Read(~/**)", "Read(/{root}/**)"]}, "sandbox": {"enabled": True}}

    proposer = claude_code(context, "opus", settings=deny)
    built = method(
        context,
        {"factory": "honing.e2e.meta_harness:claude_code", "args": {"model": "opus"}},
        work_dir="{tmp}/meta-harness-{run}",
    )

    assert proposer.settings == tmp_path / "run-7/proposer-settings.json"
    written = json.loads(proposer.settings.read_text())
    assert written == {
        "permissions": {"deny": ["Read(~/**)", f"Read(/{tmp_path}/repo/**)"]},
        "sandbox": {"enabled": True},
    }
    assert built.work_dir == Path(tempfile.gettempdir()) / "meta-harness-run-7"
    assert isinstance(built.proposer, ClaudeCodeProposer)
    assert (built.trace_max_tokens, built.trace_before_seconds, built.trace_after_seconds) == (12000, 2.0, 0.5)

    sized = method(
        context,
        {"factory": "honing.e2e.meta_harness:claude_code", "args": {"model": "opus"}},
        trace_max_tokens=3000,
        trace_before_seconds=5.0,
        trace_after_seconds=1.0,
    )
    assert (sized.trace_max_tokens, sized.trace_before_seconds, sized.trace_after_seconds) == (3000, 5.0, 1.0)


# ------------------------------------------------------------------------------------- the diagnosing agent

RESULT_EVENTS = [
    {"type": "assistant", "message": {"id": "m1", "content": [{"type": "text", "text": "looking"}], "usage": {}}},
    {
        "type": "result",
        "subtype": "success",
        "num_turns": 4,
        "total_cost_usd": 0.0421,
        "result": "Submitted.",
        "usage": {
            "input_tokens": 26,
            "cache_creation_input_tokens": 1000,
            "cache_read_input_tokens": 3000,
            "output_tokens": 474,
        },
    },
]


def _stream(path: Path, events: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(event) + "\n" for event in events))
    return path


def _diagnoser(tmp_path: Path, **options: Any) -> ClaudeCodeDiagnoser:
    deny = [tmp_path / "repo", tmp_path / "inputs.jsonl"]
    return ClaudeCodeDiagnoser("claude-sonnet-5", deny=deny, inherit_environment=FAKE_VARIABLES, **options)


@pytest.mark.integration
def test_the_diagnoser_runs_one_sandboxed_session_with_the_tool_server_and_reads_its_usage(
    tmp_path: Path, record: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_RESULT", str(_stream(tmp_path / "result.jsonl", RESULT_EVENTS)))
    workdir, logs = tmp_path / "work", tmp_path / "out/sessions/ab001"
    workdir.mkdir()
    (tmp_path / "repo").mkdir()
    (tmp_path / "inputs.jsonl").write_text("{}\n")
    tools = ["/usr/bin/python3", "tools.py", "--episode-id", "ab001"]

    session = _diagnoser(tmp_path, max_budget_usd=2.0).diagnose(
        "Diagnose.", workdir, instructions="Use the tools.", tools=tools, log_dir=logs
    )

    assert session == AgentSession(input_tokens=4026, output_tokens=474, cost_usd=0.0421, final_text="Submitted.")
    argv = _argv(record)
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5"
    assert argv[argv.index("--tools") + 1] == ",".join(DIAGNOSIS_TOOLS)
    allowed = argv[argv.index("--allowedTools") + 1 : argv.index("--disable-slash-commands")]
    assert allowed == [*DIAGNOSIS_TOOLS, *DIAGNOSIS_MCP_TOOLS]
    assert argv[argv.index("--mcp-config") + 1] == str(logs / "mcp.json")
    assert argv[argv.index("--max-budget-usd") + 1] == "2.0"
    assert "## Skill: diagnosis\nUse the tools." in argv[argv.index("--append-system-prompt") + 1]
    assert json.loads((logs / "mcp.json").read_text()) == {
        "mcpServers": {"diagnosis": {"command": "/usr/bin/python3", "args": ["tools.py", "--episode-id", "ab001"]}}
    }
    settings = json.loads((logs / "settings.json").read_text())
    sandbox = settings["sandbox"]
    assert (sandbox["enabled"], sandbox["autoAllowBashIfSandboxed"], sandbox["allowUnsandboxedCommands"]) == (
        True,
        True,
        False,
    )
    # Reading is denied by default: the shell sees its working directory, its own temporary directory and the system.
    session_tmp = _env(record)["TMPDIR"]
    assert _env(record)["CLAUDE_CODE_TMPDIR"] == session_tmp and not Path(session_tmp).exists()
    assert sandbox["filesystem"]["denyRead"] == ["/"]
    readable = sandbox["filesystem"]["allowRead"]
    assert readable[:3] == [str(workdir.resolve()), session_tmp, "/tmp"] and set(SYSTEM_READ) <= set(readable)
    assert not any(str(tmp_path / name) in readable for name in ("repo", "inputs.jsonl", "out"))
    assert settings["permissions"]["blockReadsOutsideWorkingDirectories"] is True
    deny = settings["permissions"]["deny"]
    for rule in ("~/**", f"/{tmp_path / 'repo'}/**", f"/{tmp_path / 'inputs.jsonl'}", f"/{logs.resolve()}/**"):
        assert f"Read({rule})" in deny and f"Edit({rule})" in deny
    assert record.with_suffix(".cwd").read_text().strip() == str(workdir.resolve())


@pytest.mark.integration
def test_a_session_without_a_result_raises_unless_it_timed_out(
    tmp_path: Path, record: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.setenv("FAKE_CLAUDE_RESULT", str(_stream(tmp_path / "partial.jsonl", RESULT_EVENTS[:1])))
    monkeypatch.setenv("FAKE_CLAUDE_EXIT", "1")
    run = {"instructions": "x", "tools": ["tools"], "log_dir": tmp_path / "logs"}

    with pytest.raises(ContractError, match="without a result"):
        _diagnoser(tmp_path).diagnose("Diagnose.", workdir, **run)  # type: ignore[arg-type]

    monkeypatch.setenv("FAKE_CLAUDE_EXIT", str(TIMEOUT_EXIT_CODE))
    session = _diagnoser(tmp_path).diagnose("Diagnose.", workdir, **run)  # type: ignore[arg-type]
    assert (session.cost_usd, session.final_text) == (None, "looking")


@pytest.mark.unit
def test_a_working_directory_under_a_denied_path_is_refused(tmp_path: Path) -> None:
    workdir = tmp_path / "repo/work"
    workdir.mkdir(parents=True)
    with pytest.raises(ContractError, match="under a denied path"):
        _diagnoser(tmp_path).diagnose("x", workdir, instructions="x", tools=["t"], log_dir=tmp_path / "logs")


@pytest.mark.unit
def test_session_usage_counts_cache_tokens_and_falls_back_to_the_messages(tmp_path: Path) -> None:
    finished = _stream(tmp_path / "done.jsonl", RESULT_EVENTS)
    usage = {"input_tokens": 5, "cache_read_input_tokens": 100, "output_tokens": 7}
    message = {"id": "m2", "content": [{"type": "text", "text": "halfway"}], "usage": usage}
    killed = _stream(
        tmp_path / "killed.jsonl",
        [RESULT_EVENTS[0], {"type": "assistant", "message": message}, {"type": "assistant", "message": message}],
    )

    assert session_usage(finished) == AgentSession(4026, 474, 0.0421, "Submitted.")
    assert session_usage(killed) is None
    assert session_usage(killed, finished=False) == AgentSession(105, 7, None, "halfway")
