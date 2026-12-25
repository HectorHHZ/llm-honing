"""Griddly runs read back as decision traces: built from audited rows, and read from runs the match code recorded."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from honing.backends.griddly import match, replay
from honing.backends.griddly.e2e import trace_source
from honing.backends.griddly.harness import parse_harness, seed_harness
from honing.backends.griddly.match import run_match
from honing.backends.griddly.model import make_request
from honing.backends.griddly.scenarios import GriddlyScenario
from honing.backends.griddly.traces import ENDINGS, TICKS, GriddlyTraceSource, build_traces, describe_outcome, load_run
from honing.backends.match_files import read_lines
from honing.core import ContractError, EpisodeOutcome, EpisodeRecord, Grade, TraceEvent, TraceSource
from honing.harness.traces import render_traces
from tests.fakes.griddly import PublicStateModel, StandInEndpoints
from tests.fakes.griddly_engine import FakeSpidersEngine, fake_versions

ROOT = Path(__file__).resolve().parents[1]
SEED = seed_harness(ROOT / "integrations/griddly")
SCENARIO = GriddlyScenario(seed=3, level_id=1, max_steps=12)
MOVES = ["WAIT", "FORWARD", "TURN_LEFT", "TURN_RIGHT"]


def frame(
    step: int, gnome: list[int], legal: list[str], *, status: str = "running", reward: float = 0
) -> dict[str, Any]:
    objects = [
        {"Name": "wall", "Location": [0, 0], "Orientation": "NONE"},
        {"Name": "gnome", "Location": gnome, "Orientation": "NONE"},
        {"Name": "gem", "Location": [3, 3], "Orientation": "NONE"},
        {"Name": "spider", "Location": [2, 1], "Orientation": "LEFT"},
    ]
    observation = {"grid": {"Width": 4, "Height": 4}, "tick": step, "objects": objects}
    return {"step": step, "observation": observation, "legal_actions": legal, "reward": reward, "status": status}


def decision(before: dict[str, Any], action: str) -> dict[str, Any]:
    """The decision row the match writes at ``before``: asked when two or more actions are legal."""
    if len(before["legal_actions"]) == 1:
        return {"step": before["step"], "forced_action": True, "request": None, "response": None, "applied": action}
    request = make_request(before, SCENARIO, parse_harness(SEED), [])
    response = {"id": request["id"], **PublicStateModel().predict(request["parts"], request["questions"])}
    return {
        "step": before["step"],
        "forced_action": False,
        "request": request,
        "response": response,
        "chosen": {"action": action},
        "applied": action,
    }


def episode(frames: list[dict[str, Any]], actions: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    steps = [{"event": "reset", "frame": frames[0]}]
    steps += [
        {"event": "step", "action": action, "frame": after} for action, after in zip(actions, frames[1:], strict=True)
    ]
    return steps, [decision(before, action) for before, action in zip(frames[:-1], actions, strict=True)]


def lost_episode() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Asked at tick 0, forced at tick 1, asked at tick 2, killed at tick 3."""
    frames = [
        frame(0, [1, 1], MOVES),
        frame(1, [1, 2], ["WAIT"]),
        frame(2, [1, 2], ["WAIT", "TURN_LEFT"]),
        frame(3, [1, 2], [], status="lost", reward=-1),
    ]
    steps, decisions = episode(frames, ["FORWARD", "WAIT", "WAIT"])
    return steps, decisions, {"status": "lost", "steps": 3, "reward": -1.0, "success": False}


def texts(events: tuple[TraceEvent, ...]) -> list[tuple[float, str, str | None, int | None]]:
    return [(event.time_seconds, event.text, event.label, event.priority) for event in events]


@pytest.mark.unit
def test_each_asked_decision_is_a_trace_and_a_forced_step_is_an_event_of_the_one_before() -> None:
    steps, decisions, result = lost_episode()
    grade = Grade(0.0, "lost")

    first, last = build_traces(
        "run-1", steps, decisions, result, grade=grade, release_id="rel-1", harness_id="h-1", policy_checksum="sha"
    )

    assert (first.step, first.time_seconds, last.step, last.time_seconds) == (0, 0.0, 1, 2.0)
    assert texts(first.events) == [
        (0.0, "First model decision.", "episode start", 0),
        (1.0, "Tick 1: reward 0, running.", None, None),
        (1.0, "Tick 1: only WAIT was legal.", None, None),
        (2.0, "Tick 2: reward 0, running.", None, None),
    ]
    assert texts(last.events) == [
        (3.0, "Tick 3: reward -1, lost.", None, None),
        (3.0, "A spider killed the gnome.", "killed", 0),
    ]
    assert json.loads(first.constraints or "") == {
        "legal_actions": MOVES,
        "objects": [["gnome", [1, 1], "NONE"], ["gem", [3, 3], "NONE"], ["spider", [2, 1], "LEFT"]],
    }
    assert (first.applied, first.state_ref, last.state_ref) == (
        '{"action":"FORWARD"}',
        "steps.jsonl:1",
        "steps.jsonl:3",
    )
    essential = tuple(decisions[0]["request"]["parts"]["essential"])
    assert first.decision.parts == (("essential", essential), ("details", ()), ("memory", ()), ("logs", ()))
    assert first.decision.chosen == (("action", "FORWARD"),)
    assert first.decision.behavior_probs is not None
    assert (first.release_id, first.decision.source_harness, first.decision.group) == ("rel-1", "h-1", None)
    assert {trace.outcome for trace in (first, last)} == {
        f"A spider killed the gnome at tick 3, with reward -1. {TICKS}"
    }
    assert (first.grade, first.policy_checksum) == (grade, "sha")


@pytest.mark.unit
def test_steps_before_the_first_question_belong_to_the_first_trace() -> None:
    frames = [frame(0, [1, 1], ["FORWARD"]), frame(1, [1, 2], MOVES), frame(2, [1, 3], [], status="won", reward=1)]
    steps, decisions = episode(frames, ["FORWARD", "TURN_LEFT"])

    (trace,) = build_traces("run-2", steps, decisions, {"status": "won", "steps": 2, "reward": 1.0})

    assert trace.time_seconds == 1.0
    assert texts(trace.events) == [
        (0.0, "Tick 0: only FORWARD was legal.", None, None),
        (1.0, "Tick 1: reward 0, running.", None, None),
        (1.0, "First model decision.", "episode start", 0),
        (2.0, "Tick 2: reward 1, won.", None, None),
        (2.0, "The gnome reached the gem.", "reached the gem", 0),
    ]


@pytest.mark.unit
def test_an_episode_where_nobody_was_asked_has_no_traces() -> None:
    frames = [frame(0, [1, 1], ["FORWARD"]), frame(1, [1, 2], [], status="lost", reward=-1)]
    steps, decisions = episode(frames, ["FORWARD"])

    assert build_traces("run-3", steps, decisions, {"status": "lost", "steps": 1, "reward": -1.0}) == ()


@pytest.mark.unit
@pytest.mark.parametrize("status", sorted(ENDINGS))
def test_every_ending_reads_with_its_tick_and_reward(status: str) -> None:
    assert (
        describe_outcome({"status": status, "steps": 7, "reward": 0.5})
        == f"{ENDINGS[status][1]} at tick 7, with reward 0.5. {TICKS}"
    )


@pytest.mark.unit
def test_a_rendering_under_the_cap_keeps_the_start_and_the_end() -> None:
    steps, decisions, result = lost_episode()

    text = render_traces(
        build_traces("run-1", steps, decisions, result), max_tokens=2000, before_seconds=12, after_seconds=0
    )

    assert "First model decision." in text and "A spider killed the gnome." in text
    assert "legal_actions" in text


@pytest.mark.unit
def test_an_episode_that_left_no_run_has_no_traces_and_nothing_is_read() -> None:
    def record(**fields: Any) -> EpisodeRecord:
        outcome = {"task_id": "t", "spec_id": "h", "policy_checksum": "p", "exit_code": 0, **fields}
        return EpisodeRecord(EpisodeOutcome(**outcome), Grade(0.0))

    source = trace_source(None)
    assert isinstance(source, TraceSource)
    assert source.traces(record(workspace_location="/missing", failure="harness refused")) == ()
    assert source.traces(record(workspace_location="/missing", exit_code=1)) == ()
    assert source.traces(record()) == ()


@pytest.fixture
def spiders(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-in engine and runtime in the match and the audit, so no Griddly is needed."""
    for module in (match, replay):
        monkeypatch.setattr(module, "GriddlyEngine", FakeSpidersEngine)
        monkeypatch.setattr(module, "runtime_versions", fake_versions)
    monkeypatch.setattr(FakeSpidersEngine, "opened", [])


@pytest.fixture
def endpoints() -> Iterator[StandInEndpoints]:
    value = StandInEndpoints()
    try:
        yield value
    finally:
        value.close()
        value.server.server_close()


@pytest.mark.functional
@pytest.mark.usefixtures("spiders")
def test_a_recorded_model_run_reads_back_one_trace_per_question(tmp_path: Path, endpoints: StandInEndpoints) -> None:
    run = tmp_path / "model"
    result = run_match(
        SCENARIO, run, SEED, policy="model", decision_server=endpoints.server.url, policy_checksum="sha"
    )
    outcome = EpisodeOutcome("t", SEED.spec_id, "sha", 0, workspace_location=str(run))
    grade = Grade(1.0, "won")

    traces = GriddlyTraceSource().traces(EpisodeRecord(outcome, grade), release_id="rel-1")

    asked = [row for row in read_lines(run / "decisions.jsonl") if not row["forced_action"]]
    assert result["success"] is True and len(traces) == len(asked)
    assert [trace.decision.chosen for trace in traces] == [(("action", row["applied"]),) for row in asked]
    assert [trace.time_seconds for trace in traces] == [float(row["step"]) for row in asked]
    assert all(trace.release_id == "rel-1" and trace.grade == grade for trace in traces)
    assert traces[0].episode_id == "model"
    assert traces[-1].events[-1].label == "reached the gem"
    assert (
        traces[0].outcome
        == f"The gnome reached the gem at tick {result['steps']}, with reward {result['reward']:g}. {TICKS}"
    )


@pytest.mark.functional
@pytest.mark.usefixtures("spiders")
def test_a_changed_or_mismatched_run_is_refused_and_a_teacher_run_has_no_traces(
    tmp_path: Path, endpoints: StandInEndpoints
) -> None:
    run = tmp_path / "model"
    run_match(SCENARIO, run, SEED, policy="model", decision_server=endpoints.server.url, policy_checksum="sha")
    teacher = tmp_path / "teacher"
    run_match(SCENARIO, teacher, SEED, policy="teacher")

    with pytest.raises(ContractError, match="another policy"):
        load_run(run, policy_checksum="other")
    with pytest.raises(ContractError, match="harness"):
        load_run(run, harness_id="other-harness")
    assert load_run(teacher) == ()
    result = json.loads((run / "result.json").read_text())
    (run / "result.json").write_text(json.dumps({**result, "steps": result["steps"] + 1}))
    with pytest.raises(ContractError, match="invalid Griddly run"):
        load_run(run)
