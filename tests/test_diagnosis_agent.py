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
def test_an_episode_id_that_cannot_name_a_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="ids must be safe"):
        make_run(AnsweringAgent()).run([Episode("../ab001", "text")], tmp_path)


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
