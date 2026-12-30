"""The agentic diagnoser: one agent session per episode, its tool server, and the run loop it shares.

The run is driven by in-process fake agents that write their answer where the
tool server would. The tool server is tested in-process for its answers and
its sanitizing, and once through ``scripts/system2/probe.py`` against a
stand-in decision server.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from honing.backends.jev.server import DecisionServer
from honing.core import ContractError
from honing.harness.diagnosis import (
    AGENT_INSTRUCTIONS,
    DIAGNOSES_FILE,
    SUMMARY_FILE,
    TRACE_FILE,
    WITHHELD_FILE,
    AgentDiagnosisRun,
    AgentSession,
    AnswerSchema,
    DiagnosisAgent,
    DiagnosisRecord,
    Episode,
    sha256,
)
from tests.conftest import REPO_ROOT, load_script
from tests.fakes.tank import START_QUALITY, ForecastModel

EXP0 = REPO_ROOT / "integrations/_shared/exp0"
PROMPT = (EXP0 / "diagnosis_prompt.txt").read_text(encoding="utf-8")
SCHEMA_TEXT = (EXP0 / "diagnosis_schema.json").read_text(encoding="utf-8")
EPISODES = (Episode("ab001", "The tank turned left and was hit."), Episode("ab002", "The tank fired and missed."))
ANSWER = {"cause": "weights", "confidence": 0.7, "explanation": "the choice changed under other weights"}
RUN = REPO_ROOT / "tests/fixtures/decision_traces/s3114-blue-destroyed"
RECORDED, REFERENCE = "a" * 64, "b" * 64


class AnsweringAgent:
    """Writes ``answer`` (JSON text, or nothing for ``None``) where the tool server would, and records each session.

    It reads the answer path from the tool command's ``--answer``, as the real
    agent's tool server is told it.
    """

    def __init__(self, answer: str | None = json.dumps(ANSWER), tokens: int = 1000, cost: float | None = 0.25):
        self.answer, self.tokens, self.cost = answer, tokens, cost
        self.sessions: list[dict[str, object]] = []

    def prices_replies(self) -> bool:
        return self.cost is not None

    def diagnose(
        self, prompt: str, workdir: Path, *, instructions: str, tools: Sequence[str], log_dir: Path
    ) -> AgentSession:
        files = sorted(path.name for path in workdir.iterdir())
        self.sessions.append(
            {
                "prompt": prompt,
                "instructions": instructions,
                "files": files,
                "trace": (workdir / TRACE_FILE).read_text(),
            }
        )
        (workdir / "notes.txt").write_text("what I checked")
        if self.answer is not None:
            Path(tools[tools.index("--answer") + 1]).write_text(self.answer)
        return AgentSession(input_tokens=self.tokens, output_tokens=50, cost_usd=self.cost, final_text="I am done.")


class WithholdingAgent(AnsweringAgent):
    """A session whose tool server withheld an answer: it marks the session, and the agent answers anyway."""

    def diagnose(self, prompt: str, workdir: Path, **kwargs: object) -> AgentSession:  # type: ignore[override]
        session = super().diagnose(prompt, workdir, **kwargs)  # type: ignore[arg-type]
        tools: Sequence[str] = kwargs["tools"]  # type: ignore[assignment]
        Path(tools[tools.index("--answer") + 1]).with_name(WITHHELD_FILE).write_text("withheld\n")
        return session


class FailingAgent(AnsweringAgent):
    def diagnose(self, prompt: str, workdir: Path, **kwargs: object) -> AgentSession:  # type: ignore[override]
        raise ContractError("the Claude Code session exited 1 without a result")


def tools(episode: Episode, workdir: Path, answer: Path) -> list[str]:
    return ["tools", "--episode-id", episode.episode_id, "--answer", str(answer), "--workdir", str(workdir)]


def make_run(agent: object, **settings: object) -> AgentDiagnosisRun:
    return AgentDiagnosisRun(
        agent=agent,  # type: ignore[arg-type]
        agent_settings={"client": "scripted"},
        prompt=PROMPT,
        schema=AnswerSchema(SCHEMA_TEXT),
        tools=tools,
        **settings,  # type: ignore[arg-type]
    )


def records(out: Path) -> list[DiagnosisRecord]:
    lines = (out / DIAGNOSES_FILE).read_text(encoding="utf-8").splitlines()
    return [DiagnosisRecord.from_json(json.loads(line)) for line in lines]


@pytest.mark.unit
def test_a_session_gets_the_trace_alone_and_its_answer_becomes_an_agent_record(tmp_path: Path) -> None:
    agent = AnsweringAgent()

    summary = make_run(agent).run(EPISODES, tmp_path)

    assert isinstance(agent, DiagnosisAgent)
    first = agent.sessions[0]
    assert (first["prompt"], first["instructions"]) == (PROMPT, AGENT_INSTRUCTIONS)
    assert (first["files"], first["trace"]) == ([TRACE_FILE], EPISODES[0].text)
    saved = records(tmp_path)
    assert [(r.episode_id, r.mode, r.cause, r.attempts) for r in saved] == [
        ("ab001", "agent", "weights", 1),
        ("ab002", "agent", "weights", 1),
    ]
    assert saved[0].prompt_sha256 == sha256(PROMPT + "\n\n" + AGENT_INSTRUCTIONS)
    assert saved[0].input_sha256 == sha256(EPISODES[0].text)
    assert (summary["status"], summary["input_tokens"], summary["cost_usd"]) == ("complete", 2000, 0.5)
    workdir = tmp_path / "sessions/ab001/workdir"
    assert sorted(path.name for path in workdir.iterdir()) == ["notes.txt", TRACE_FILE]
    assert json.loads((tmp_path / "sessions/ab001/answer.json").read_text()) == ANSWER


@pytest.mark.unit
@pytest.mark.parametrize(
    ("answer", "raw"),
    [(None, "I am done."), ('{"cause": "chance", "confidence": 0.5, "explanation": "luck"}', "chance")],
)
def test_a_session_without_a_valid_answer_is_saved_as_invalid(tmp_path: Path, answer: str | None, raw: str) -> None:
    make_run(AnsweringAgent(answer)).run(EPISODES[:1], tmp_path)

    [record] = records(tmp_path)
    assert record.cause == "invalid" and raw in str(record.raw_reply)


@pytest.mark.unit
def test_a_forbidden_term_in_what_the_agent_is_given_refuses_the_run_before_any_session(tmp_path: Path) -> None:
    agent = AnsweringAgent()
    leaky = Episode("ab003", "The fault was injected at 2 s.")

    with pytest.raises(ContractError, match=r"ab003 \(fault\)"):
        make_run(agent, forbidden_terms=("fault",)).run([*EPISODES, leaky], tmp_path / "out")
    assert agent.sessions == [] and not (tmp_path / "out").exists()


@pytest.mark.unit
@pytest.mark.parametrize("episode_id", [".", "..", "../ab001", ".hidden", "a/b"])
def test_an_episode_id_that_cannot_name_a_session_directory_is_refused_and_nothing_is_deleted(
    tmp_path: Path, episode_id: str
) -> None:
    out = tmp_path / "out"
    make_run(AnsweringAgent()).run(EPISODES[:1], out)
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))

    with pytest.raises(ContractError, match="ids must be safe"):
        make_run(AnsweringAgent()).run([EPISODES[0], Episode(episode_id, "text")], out)

    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == before
    assert [record.episode_id for record in records(out)] == ["ab001"]


@pytest.mark.unit
def test_a_withheld_tool_answer_refuses_the_episode_and_keeps_its_cost(tmp_path: Path) -> None:
    summary = make_run(WithholdingAgent()).run(EPISODES, tmp_path)

    assert (summary["status"], summary["diagnosed"]) == ("refused", 0)
    assert "ab001" in str(summary["error"]) and "forbidden term" in str(summary["error"])
    assert summary["unrecorded"] == {"input_tokens": 1000, "output_tokens": 50, "cost_usd": 0.25, "attempts": 1}
    assert (tmp_path / DIAGNOSES_FILE).read_text() == ""


@pytest.mark.unit
def test_the_caps_count_sessions_and_a_rerun_skips_diagnosed_episodes(tmp_path: Path) -> None:
    first = make_run(AnsweringAgent(), max_total_tokens=500).run(EPISODES, tmp_path)
    assert (first["status"], first["diagnosed"]) == ("token_cap", 1)

    agent = AnsweringAgent()
    rerun = make_run(agent, max_total_tokens=10_000).run(EPISODES, tmp_path)

    assert [session["trace"] for session in agent.sessions] == [EPISODES[1].text]
    assert (rerun["status"], rerun["diagnosed"], rerun["cost_usd"]) == ("complete", 2, 0.5)
    with pytest.raises(ContractError, match="carry a price"):
        make_run(AnsweringAgent(cost=None), max_usd=1.0)


PROBING = {"probe": True, "recording": "r1", "policy_checksum": RECORDED, "reference_checksum": REFERENCE}


@pytest.mark.unit
@pytest.mark.parametrize(
    "changed",
    [
        {**PROBING, "reference_checksum": "c" * 64},
        {**PROBING, "reference_checksum": None},
        {**PROBING, "recording": "r2"},
        {"probe": False},
    ],
)
def test_a_rerun_refuses_records_made_with_other_tools(tmp_path: Path, changed: dict[str, object]) -> None:
    make_run(AnsweringAgent(), tool_settings=lambda episode: PROBING).run(EPISODES, tmp_path)
    saved = records(tmp_path)
    assert saved[0].probes_sha256 == sha256(json.dumps(PROBING, separators=(",", ":")))
    unchanged = AnsweringAgent()
    assert make_run(unchanged, tool_settings=lambda episode: PROBING).run(EPISODES, tmp_path)["status"] == "complete"
    assert unchanged.sessions == []

    with pytest.raises(ContractError, match="other tools"):
        make_run(AnsweringAgent(), tool_settings=lambda episode: changed).run(EPISODES, tmp_path)


@pytest.mark.unit
def test_a_session_that_could_not_run_stops_the_run_and_is_tried_again(tmp_path: Path) -> None:
    failed = make_run(FailingAgent()).run(EPISODES, tmp_path)

    assert (failed["status"], failed["diagnosed"]) == ("chat_error", 0)
    assert "without a result" in str(failed["error"])
    assert make_run(AnsweringAgent()).run(EPISODES, tmp_path)["diagnosed"] == 2


@pytest.mark.unit
def test_an_agent_run_refuses_records_of_a_chat_run(tmp_path: Path) -> None:
    (tmp_path / SUMMARY_FILE).write_text(
        json.dumps({"mode": "read", "model": {}, "prompt_sha256": "", "schema_sha256": "", "examples_sha256": None})
    )
    with pytest.raises(ContractError, match="another mode"):
        make_run(AnsweringAgent()).run(EPISODES, tmp_path)


# ------------------------------------------------------------------------------------------- the tool server


TOOLS = load_script("scripts/system2/diagnosis_tools.py")


def tool_server(tmp_path: Path, *extra: str) -> object:
    """The tool server's tools for episode ``tw001``, with ``fault`` forbidden and ``extra`` arguments."""
    terms = tmp_path / "terms.txt"
    terms.write_text("fault\n")
    (tmp_path / "work").mkdir(exist_ok=True)
    argv = ["--episode-id", "tw001", "--schema", str(EXP0 / "diagnosis_schema.json")]
    argv += ["--answer", str(tmp_path / "answer.json"), "--workdir", str(tmp_path / "work")]
    return TOOLS.Tools(TOOLS.parse([*argv, "--forbidden-terms", str(terms), *extra]))


def serve(tools: object, requests: list[dict[str, object]]) -> list[dict[str, object]]:
    lines = iter([json.dumps(request) + "\n" for request in requests] + [""])
    written: list[str] = []
    TOOLS.serve(tools, lambda: next(lines), written.append)
    return [json.loads(line) for line in written]


def call(name: str, arguments: dict[str, object], number: int = 3) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": number, "method": "tools/call", "params": {"name": name, "arguments": arguments}}


@pytest.mark.unit
def test_the_tool_server_answers_mcp_and_keeps_the_last_accepted_answer(tmp_path: Path) -> None:
    tools_ = tool_server(tmp_path)
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        call("submit_answer", {"cause": "chance", "confidence": 0.5, "explanation": "luck"}, 3),
        call("submit_answer", ANSWER, 4),
        call("probe", {}, 5),
        {"jsonrpc": "2.0", "id": 6, "method": "resources/list"},
    ]

    replies = serve(tools_, requests)

    assert [reply["id"] for reply in replies] == [1, 2, 3, 4, 5, 6]
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"  # type: ignore[index]
    assert [tool["name"] for tool in replies[1]["result"]["tools"]] == ["submit_answer"]  # type: ignore[index]
    refused, accepted, unknown = (replies[i]["result"] for i in (2, 3, 4))
    assert refused["isError"] and "must be one of" in refused["content"][0]["text"]  # type: ignore[index]
    assert not accepted["isError"]  # type: ignore[index]
    assert unknown["isError"]  # type: ignore[index]
    assert replies[5]["error"]["code"] == -32601  # type: ignore[index]
    assert json.loads((tmp_path / "answer.json").read_text()) == ANSWER


@pytest.mark.unit
def test_the_tool_server_hides_the_run_and_its_weights_and_withholds_forbidden_terms(tmp_path: Path) -> None:
    run = tmp_path / "s3114-blue-destroyed"
    weights = ("--run", str(run), "--server", "http://x", "--policy-checksum", RECORDED)
    tools_ = tool_server(tmp_path, *weights, "--reference-server", "http://y", "--reference-checksum", REFERENCE)

    cleaned = tools_.clean(f"{run} s3114-blue-destroyed {RECORDED} {REFERENCE} {'c' * 64}")

    assert cleaned == "<run> tw001 <episode weights> <reference weights> <digest>"
    with pytest.raises(TOOLS.WithheldError):
        tools_.clean("a FAULT in the controller")


@pytest.mark.unit
@pytest.mark.parametrize(
    "arguments",
    [
        {"strip": "Fire permitted=true."},
        {"strip": [""]},
        {"strip": ["x"] * 21},
        {"replace": [["only one"]]},
        {"replace": [["-5", "5"]]},
        {"question": [3]},
        {"weights": "edited"},
        {"in_questions": "yes"},
        {"server": "http://elsewhere"},
    ],
)
def test_the_tool_server_refuses_probe_arguments_its_schema_does_not_allow_before_running_anything(
    tmp_path: Path, arguments: dict[str, object]
) -> None:
    tools_ = tool_server(tmp_path, "--run", str(RUN), "--server", "http://x", "--policy-checksum", RECORDED)

    text, error = tools_.call("probe", arguments)

    # A unit test may start no process, so reaching the probe CLI would fail it.
    assert error and text.startswith("probe refused") and tools_.probes == 0


@pytest.mark.unit
def test_raw_probe_rows_are_staged_beside_the_answer_and_removed_even_after_a_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "s3114-blue-destroyed"
    tools_ = tool_server(tmp_path, "--run", str(run), "--server", "http://x", "--policy-checksum", RECORDED)
    seen: list[list[str]] = []

    def probe_cli(command: list[str], **_: object) -> object:
        seen.append(command)
        staged = Path(command[command.index("--rows") + 1])
        staged.write_text(json.dumps({"episode_id": run.name, "step": 0, "question": "weapon"}) + "\n")
        if len(seen) == 2:
            raise TOOLS.subprocess.TimeoutExpired(command, 600)
        summary = {"runs": [str(run)], "policy_checksum": RECORDED, "variant": "text", "summary": {}}
        return TOOLS.subprocess.CompletedProcess(command, 0, json.dumps(summary), "")

    monkeypatch.setattr(TOOLS.subprocess, "run", probe_cli)

    answer, error = tools_.call("probe", {"strip": ["--server=http://elsewhere"], "question": ["weapon"]})
    timed_out, timeout_error = tools_.call("probe", {})

    staged = Path(seen[0][seen[0].index("--rows") + 1])
    assert staged.parent == tmp_path and not staged.is_relative_to(tmp_path / "work")
    assert "--strip=--server=http://elsewhere" in seen[0] and "--question=weapon" in seen[0]
    assert not error and json.loads(answer) == {"variant": "text", "summary": {}, "rows_file": "probes/probe-1.jsonl"}
    published = (tmp_path / "work/probes/probe-1.jsonl").read_text()
    assert json.loads(published)["episode_id"] == "tw001" and run.name not in published
    assert timeout_error and "stopped" in timed_out
    assert not list(tmp_path.glob("*.raw.jsonl")) and not (tmp_path / "work/probes/probe-2.jsonl").exists()


@pytest.mark.unit
def test_ending_a_session_drops_the_answer_marks_the_session_and_refuses_every_later_call(tmp_path: Path) -> None:
    tools_ = tool_server(tmp_path, "--run", str(RUN), "--server", "http://x", "--policy-checksum", RECORDED)
    assert tools_.call("submit_answer", ANSWER) == ("answer accepted; the last accepted answer counts", False)

    assert tools_.end_session() == (TOOLS.SESSION_OVER, True)

    assert (tmp_path / WITHHELD_FILE).exists() and not (tmp_path / "answer.json").exists()
    for name, arguments in (("submit_answer", ANSWER), ("probe", {})):
        assert tools_.call(name, arguments) == (TOOLS.SESSION_OVER, True)
    assert "forbidden" not in TOOLS.SESSION_OVER


@pytest.fixture
def servers() -> Iterator[tuple[str, str]]:
    recorded = DecisionServer(("127.0.0.1", 0), ForecastModel(0.7, RECORDED))
    reference = DecisionServer(("127.0.0.1", 0), ForecastModel(START_QUALITY, REFERENCE))
    for server in (recorded, reference):
        threading.Thread(target=server.serve, daemon=True).start()
    try:
        yield recorded.url, reference.url
    finally:
        recorded.stop()
        reference.stop()


@pytest.mark.functional
def test_a_probe_runs_through_the_probe_cli_and_the_agent_sees_only_neutral_rows(
    tmp_path: Path, servers: tuple[str, str]
) -> None:
    recorded, reference = servers
    weights = ("--run", str(RUN), "--server", recorded, "--policy-checksum", RECORDED)
    without = tool_server(tmp_path, *weights)
    assert without.call("probe", {"weights": "reference"})[0] == "no reference weights are available for this episode"
    tools_ = tool_server(tmp_path, *weights, "--reference-server", reference, "--reference-checksum", REFERENCE)

    identity, identity_error = tools_.call("probe", {})
    weights, weights_error = tools_.call("probe", {"weights": "reference", "question": ["weapon"]})

    assert not identity_error and not weights_error
    summary = json.loads(weights)
    assert summary["variant"] == "reference weights" and summary["rows_file"] == "probes/probe-2.jsonl"
    assert json.loads(identity)["identity"]["ok"] is True
    for text in (identity, weights, *(path.read_text() for path in (tmp_path / "work/probes").iterdir())):
        assert "s3114" not in text and str(RUN) not in text and not re.search(r"\b[0-9a-f]{64}\b", text)
    rows = [json.loads(line) for line in (tmp_path / "work/probes/probe-2.jsonl").read_text().splitlines()]
    assert rows and {row["episode_id"] for row in rows} == {"tw001"}
    assert {row["question"] for row in rows} == {"weapon"}
    assert sorted(path.name for path in (tmp_path / "work/probes").iterdir()) == ["probe-1.jsonl", "probe-2.jsonl"]
    # The raw rows were staged beside the answer and removed; none reached the working directory.
    assert not list(tmp_path.glob("*.raw.jsonl")) and not list((tmp_path / "work").rglob("*.raw*"))


@pytest.mark.functional
def test_a_probe_answer_holding_a_forbidden_term_ends_the_session(tmp_path: Path, servers: tuple[str, str]) -> None:
    recorded, _ = servers
    tools_ = tool_server(tmp_path, "--run", str(RUN), "--server", recorded, "--policy-checksum", RECORDED)
    tools_.terms = ("reverse_none",)  # an option every row of this round's motion question names

    assert tools_.call("probe", {}) == (TOOLS.SESSION_OVER, True)

    assert (tmp_path / WITHHELD_FILE).exists()
    assert not list((tmp_path / "work").rglob("*.jsonl")) and not list(tmp_path.glob("*.raw.jsonl"))
    assert tools_.call("probe", {}) == (TOOLS.SESSION_OVER, True)


@pytest.mark.functional
def test_the_cli_refuses_to_resume_an_agent_run_whose_probe_tool_changed(tmp_path: Path) -> None:
    """The review's case: diagnose with probes, then rerun into the same directory without them."""
    inputs, runs, out = tmp_path / "inputs.jsonl", tmp_path / "runs.jsonl", tmp_path / "out"
    inputs.write_text(json.dumps({"episode_id": "tw001", "text": "The tank was hit."}) + "\n")
    # The scripted agent asks no probe, so no decision server is needed at this address.
    row = {"episode_id": "tw001", "run": str(RUN), "server": "http://127.0.0.1:9", "policy_checksum": RECORDED}
    runs.write_text(json.dumps(row) + "\n")
    base = [
        "--mode",
        "agent",
        "--inputs",
        str(inputs),
        "--out",
        str(out),
        "--prompt",
        str(EXP0 / "diagnosis_prompt.txt"),
    ]
    base += ["--schema", str(EXP0 / "diagnosis_schema.json"), "--agent-factory", "tests.fakes.harness:diagnosis_agent"]
    probes = ["--runs", str(runs), "--reference-server", "http://127.0.0.1:9", "--reference-checksum", REFERENCE]
    cli = load_script("scripts/system2/diagnose.py")

    assert cli.main([*base, *probes]) == 0
    assert cli.main([*base, *probes]) == 0
    with pytest.raises(ContractError, match="other tools"):
        cli.main(base)
    with pytest.raises(ContractError, match="other tools"):
        cli.main([*base, *probes[:-1], "c" * 64])
    assert len(records(out)) == 1
