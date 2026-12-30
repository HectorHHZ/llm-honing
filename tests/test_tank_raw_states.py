"""The Python side of tank raw states: one Node process per batch, its timeout and errors, and the fixture round."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import shutil
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from honing.backends.jev.server import DecisionServer
from honing.backends.tank import seed_harness
from honing.backends.tank.harness import read_harness
from honing.backends.tank.raw_states import (
    TankRawStates,
    TankRenderer,
    harness_files,
    read_labels,
    read_states,
    state_at,
    teacher_target,
)
from honing.backends.tank.runner import TankEpisodeRunner
from honing.backends.tank.traces import load_run
from honing.core import ContractError, HarnessFile, HarnessSpec
from honing.harness.probe import SettingsVariant, decide_request
from tests.fakes.tank import ForecastModel

REPO = Path(__file__).resolve().parents[1]
INTEGRATION = REPO / "integrations/tank-war"
# The round integrations/tank-war/tests/raw_states.test.mjs checks: every file of its run directory, gzipped.
# It was recorded on one platform, so it serves rendering and labelling. Replay records its own round.
FIXTURE = INTEGRATION / "tests/fixtures/rollout-s2002-blue.json.gz"
NODE = shutil.which("node")


def _tool(tmp_path: Path, source: str, timeout_seconds: float = 10) -> TankRawStates:
    """A stand-in for raw-states.mjs, run by this Python, so the wrapper's failure handling can be checked."""
    (tmp_path / "scripts").mkdir(parents=True)
    (tmp_path / "scripts/raw-states.mjs").write_text(source)
    return TankRawStates(tmp_path, node=sys.executable, timeout_seconds=timeout_seconds)


def _reseal(run: Path) -> None:
    """Record the run's outputs as they are now, as match.mjs does when a round ends."""
    manifest = json.loads((run / "manifest.json").read_text())
    for name in manifest["outputs"]:
        manifest["outputs"][name] = hashlib.sha256((run / name).read_bytes()).hexdigest()
    (run / "manifest.json").write_text(json.dumps(manifest))


def _write_states(run: Path, lines: list[dict[str, Any]]) -> None:
    (run / "states.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))


def _state_hash(game: dict[str, object]) -> str:
    """The state_sha256 match.mjs logs for a saved state."""
    script = (
        'import { stateHash } from "./scripts/match.mjs"; let text = "";'
        " for await (const chunk of process.stdin) text += chunk; console.log(stateHash(JSON.parse(text)));"
    )
    return subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=INTEGRATION,
        input=json.dumps(game),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def run(tmp_path: Path) -> Path:
    directory = tmp_path / "run"
    directory.mkdir()
    for name, content in json.loads(gzip.decompress(FIXTURE.read_bytes())).items():
        (directory / name).write_text(content, encoding="utf-8")
    return directory


@pytest.mark.integration
def test_a_tool_that_hangs_fails_or_answers_badly_is_reported_with_its_reason(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match=r"no scripts/raw-states\.mjs"):
        TankRawStates(tmp_path)
    with pytest.raises(ContractError, match=r"replay did not finish within 0\.2 s"):
        _tool(tmp_path / "a", "import time; time.sleep(5)", timeout_seconds=0.2).replay(tmp_path)
    with pytest.raises(ContractError, match="replay failed: decision 3: the context differs"):
        _tool(tmp_path / "b", "import sys; sys.exit('decision 3: the context differs')").replay(tmp_path)
    with pytest.raises(ContractError, match="printed something other than JSON"):
        _tool(tmp_path / "c", "print('ready')").label([tmp_path])
    with pytest.raises(ContractError, match=r"state 1 \(decision 7\) did not render: No motion plan x"):
        _tool(
            tmp_path / "d",
            'import sys\nsys.stdin.read()\nprint(\'{"requests": []}\')\nprint(\'{"error": "No motion plan x"}\')',
        ).render([{"decision": 6}, {"decision": 7}], [])
    with pytest.raises(ContractError, match="cannot start"):
        TankRawStates(tmp_path / "d", node=str(tmp_path / "no-node")).label([tmp_path])


@pytest.mark.unit
def test_states_of_another_format_or_none_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match=r"has no states\.jsonl"):
        read_states(tmp_path)
    (tmp_path / "states.jsonl").write_text(json.dumps({"format": "tank-raw-states", "version": 2}) + "\n")
    with pytest.raises(ContractError, match="version 2, and this reads tank-raw-states version 1"):
        read_states(tmp_path)
    with pytest.raises(ContractError, match="Label the run first"):
        read_labels(tmp_path)


@pytest.mark.integration
@pytest.mark.skipif(NODE is None, reason="needs Node 22")
def test_a_recorded_round_re_renders_replays_and_is_labelled_from_python(run: Path) -> None:
    tool = TankRawStates(INTEGRATION)
    header, states = read_states(run)
    rows = [json.loads(line) for line in (run / "decisions.jsonl").read_text().splitlines()]

    assert tool.round_trip([run]) == [{"run": str(run), "decisions": len(states), "rows": len(rows)}]

    # The logged harness is the seed harness: rendering under it from Python gives the logged rows.
    assert harness_files(seed_harness(INTEGRATION)) == header["harness"]
    rendered = tool.render(states, seed_harness(INTEGRATION))
    assert [r for requests in rendered for r in requests] == [
        {"id": row["request_id"], "parts": row["contextParts"], "questions": row["questions"]} for row in rows
    ]
    # Another harness, and another motion for the weapon question, render differently in one process.
    questions = json.loads(seed_harness(INTEGRATION).files[1][1].content)
    probe = HarnessSpec(
        agent="tank_classic",
        files=(
            seed_harness(INTEGRATION).files[0],
            ("tank/questions.json", HarnessFile("instructions", json.dumps({**questions, "weapon": "Probe."}))),
        ),
    )
    changed = tool.render(states, probe, motions=["stop_none"] * len(states))
    assert all(requests[1]["questions"]["weapon"]["instructions"] == "Probe." for requests in changed)
    assert all("SELECTED MOTION stop_none:" in requests[1]["parts"]["essential"][0] for requests in changed)

    [summary] = tool.label([run])
    assert summary == {"run": str(run), "rows": len(rows), "questions": len(rows)}
    labels_header, labels = read_labels(run)
    assert labels_header["source"] == "planner-teacher"
    assert [line["request_id"] for line in labels] == [row["request_id"] for row in rows]


@pytest.mark.integration
@pytest.mark.skipif(NODE is None, reason="needs Node 22")
def test_a_saved_state_that_no_longer_hashes_to_its_logged_hash_does_not_render(run: Path) -> None:
    header, states = read_states(run)
    states[0]["game"]["tanks"][0]["x"] += 10
    with pytest.raises(
        ContractError,
        match=r"state 0 \(decision 0\) did not render: decision 0: the saved state hashes to [0-9a-f]{64},"
        r" not to its logged state_sha256 " + states[0]["state_sha256"],
    ):
        TankRawStates(INTEGRATION).render(states, header["harness"])


@pytest.mark.integration
@pytest.mark.skipif(NODE is None, reason="needs Node 22")
def test_states_changed_after_the_round_ended_are_refused_before_rendering_or_labelling(run: Path) -> None:
    # The #204 review's edit: a moved tank whose state_sha256 is rewritten to match. The manifest is not.
    header, states = read_states(run)
    states[0]["game"]["tanks"][0]["x"] += 10
    states[0]["state_sha256"] = _state_hash(states[0]["game"])
    _write_states(run, [header, *states])
    changed = r"states\.jsonl does not match the SHA-256 its manifest records\. The run was changed"
    with pytest.raises(ContractError, match=changed):
        read_states(run)
    with pytest.raises(ContractError, match=changed):
        TankRawStates(INTEGRATION).label([run])
    assert not (run / "labels.jsonl").exists()

    manifest = json.loads((run / "manifest.json").read_text())
    del manifest["outputs"]["states.jsonl"]
    (run / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ContractError, match=r"records no SHA-256 of \['states\.jsonl'\]"):
        read_states(run)


@pytest.mark.integration
@pytest.mark.skipif(NODE is None, reason="needs Node 22")
def test_a_round_replays_where_it_was_recorded_and_a_mismatch_names_the_recording_platform(tmp_path: Path) -> None:
    run = tmp_path / "teacher"
    arguments = ["--seed=2003", "--seat=red", "--teacher", "--seconds=3", f"--out={run}"]
    subprocess.run(["node", "scripts/match.mjs", *arguments], cwd=INTEGRATION, check=True, capture_output=True)
    tool = TankRawStates(INTEGRATION)
    header, states = read_states(run)
    assert set(header["platform"]) == {"os", "arch", "node"}
    assert tool.replay(run, to=2) == {"run": str(run), "checked": 3, "to": 2}
    assert tool.replay(run)["checked"] == len(states)

    # A round from another platform whose state differs in the last bit of one angle (and so in its hash).
    # Another OS than this one (Node's process.platform is sys.platform here), so the round is from elsewhere.
    elsewhere = "darwin" if sys.platform == "linux" else "linux"
    header["platform"] = {"os": elsewhere, "arch": "x64", "node": "22.23.5"}
    tank = states[2]["game"]["tanks"][1]
    tank["angle"] = math.nextafter(tank["angle"], math.inf)
    states[2]["state_sha256"] = _state_hash(states[2]["game"])
    _write_states(run, [header, *states])
    _reseal(run)
    with pytest.raises(ContractError) as raised:
        tool.replay(run)
    assert "decision 2: state hash" in str(raised.value)
    assert "state.tanks.1.angle is" in str(raised.value)
    assert f"Recorded on {elsewhere}-x64 node 22.23.5, replayed on " in str(raised.value)
    assert str(raised.value).endswith(": floating point may differ in the last bits.")


@pytest.mark.integration
@pytest.mark.skipif(NODE is None, reason="needs Node 22")
def test_a_run_named_relative_to_the_callers_directory_is_found(run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(run.parent)
    tool = TankRawStates(INTEGRATION)

    (report,) = tool.round_trip([Path(run.name)])

    # Re-rendering is the same on every platform, so this uses the recorded fixture (replay is not).
    assert report["run"] == str(run)
    assert tool.label([Path(run.name)])[0]["run"] == str(run)


@pytest.mark.unit
def test_each_trace_of_a_round_that_logs_raw_states_points_at_its_state(run: Path) -> None:
    traces = load_run(run)
    rows = [json.loads(line) for line in (run / "decisions.jsonl").read_text().splitlines()]
    _, states = read_states(run)

    assert len(traces) == len(rows) and all(trace.state_ref for trace in traces)
    for trace, row in zip(traces, rows, strict=True):
        assert state_at(run, trace.state_ref)["decision"] == row["decision"]  # type: ignore[arg-type]
    # A decision with two questions has two rows and one state, so its traces share a state_ref.
    assert {trace.state_ref for trace in traces} == {f"states.jsonl:{n}" for n in range(2, len(states) + 2)}


@pytest.mark.unit
def test_a_round_recorded_before_raw_states_has_no_state_ref(run: Path) -> None:
    manifest = json.loads((run / "manifest.json").read_text())
    del manifest["outputs"]["states.jsonl"]
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / "states.jsonl").unlink()

    assert all(trace.state_ref is None for trace in load_run(run))


@pytest.mark.unit
def test_a_bad_state_ref_or_changed_states_are_refused(run: Path) -> None:
    ref = load_run(run)[0].state_ref
    assert ref is not None
    for bad in ("states.jsonl:1", "states.jsonl:x", "decisions.jsonl:2", "states.jsonl:100000"):
        with pytest.raises(ContractError):
            state_at(run, bad)
    with (run / "states.jsonl").open("a") as f:
        f.write("{}\n")
    for read in (lambda: state_at(run, ref), lambda: load_run(run)):
        with pytest.raises(ContractError, match="does not match the SHA-256"):
            read()


@pytest.mark.integration
@pytest.mark.skipif(NODE is None, reason="needs Node 22")
def test_labels_written_elsewhere_leave_the_run_unchanged(run: Path, tmp_path: Path) -> None:
    before = sorted(path.name for path in run.iterdir())
    [summary] = TankRawStates(INTEGRATION).label([run], out=tmp_path / "labels")

    assert sorted(path.name for path in run.iterdir()) == before
    assert (tmp_path / "labels" / run.name / "labels.jsonl").is_file()
    header, labels = read_labels(run, tmp_path / "labels")
    assert header["source"] == "planner-teacher" and len(labels) == summary["rows"]
    with pytest.raises(ContractError, match="Label the run first"):
        read_labels(run)


def _without_assist(spec: HarnessSpec) -> HarnessSpec:
    """``spec`` with dodge assistance off, which takes the assist fields out of the state, like #171's fault."""
    controller = json.loads(spec.files[0][1].content)
    return HarnessSpec(
        agent=spec.agent,
        files=(
            (spec.files[0][0], HarnessFile("settings", json.dumps({**controller, "assistEnabled": False}))),
            spec.files[1],
        ),
    )


@pytest.mark.integration
@pytest.mark.skipif(NODE is None, reason="needs Node 22")
def test_a_probe_renders_each_decision_again_from_its_raw_state(run: Path) -> None:
    traces = load_run(run)
    tool = TankRawStates(INTEGRATION)

    # Under the harness the round was played with, every decision gets the request it logged.
    logged = TankRenderer(tool, seed_harness(INTEGRATION), {run.name: run}).render(traces)
    assert logged == [decide_request(trace) for trace in traces]

    # Without assistance the same states render without the assist fields, and ask the same questions.
    variant = SettingsVariant(
        "no assist", TankRenderer(tool, _without_assist(seed_harness(INTEGRATION)), {run.name: run})
    )
    changed = variant.requests(traces)
    assert [request["questions"] for request in changed] == [request["questions"] for request in logged]
    assert sum(request != original for request, original in zip(changed, logged, strict=True)) > len(traces) // 2


@pytest.mark.integration
@pytest.mark.skipif(NODE is None, reason="needs Node 22")
def test_a_probe_renders_nothing_without_a_raw_state_or_its_run(run: Path) -> None:
    traces = load_run(run)
    renderer = TankRenderer(TankRawStates(INTEGRATION), seed_harness(INTEGRATION), {run.name: run})

    with pytest.raises(ContractError, match="logged no raw state"):
        renderer.render([replace(traces[0], state_ref=None)])
    with pytest.raises(ContractError, match="no run directory"):
        TankRenderer(TankRawStates(INTEGRATION), seed_harness(INTEGRATION), {}).render(traces[:1])


@pytest.mark.integration
@pytest.mark.skipif(NODE is None, reason="needs Node 22")
def test_the_teacher_target_is_each_rows_label(run: Path) -> None:
    TankRawStates(INTEGRATION).label([run])
    _, labels = read_labels(run)
    target = teacher_target({run.name: run})

    assert [{key: target(trace, key) for key, _ in trace.decision.questions} for trace in load_run(run)] == [
        line["labels"] for line in labels
    ]
    lines = (run / "labels.jsonl").read_text().splitlines()
    (run / "labels.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ContractError, match="does not label the rows"):
        teacher_target({run.name: run})


@pytest.mark.integration
@pytest.mark.skipif(NODE is None, reason="needs Node 22")
def test_the_probe_command_line_renders_under_a_harness_and_aims_at_the_teacher(run: Path, tmp_path: Path) -> None:
    TankRawStates(INTEGRATION).label([run])
    TankEpisodeRunner.write_harness(_without_assist(seed_harness(INTEGRATION)), tmp_path / "no-assist")
    assert read_harness(tmp_path / "no-assist") == _without_assist(seed_harness(INTEGRATION))
    server = DecisionServer(("127.0.0.1", 0), ForecastModel(0.7, "a" * 64))
    thread = threading.Thread(target=server.serve, daemon=True)
    thread.start()
    try:
        # The stand-in did not play this round, so the identity check is skipped: this checks the wiring.
        process = subprocess.run(
            [
                sys.executable,
                str(REPO / "scripts/system2/probe.py"),
                str(run),
                "--server",
                server.url,
                "--policy-checksum",
                "a" * 64,
                "--no-identity",
                "--harness",
                str(tmp_path / "no-assist"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        server.stop()
        thread.join()
        server.server_close()
    assert process.returncode == 0, process.stderr
    summary = json.loads(process.stdout)
    rows = [json.loads(line) for line in (run / "decisions.jsonl").read_text().splitlines()]
    assert summary["kind"] == "settings" and summary["target"] == "teacher"
    assert summary["summary"]["rows"] == sum(len(row["questions"]) for row in rows)


class _Tool:
    """A stand-in for TankRawStates.render: each state renders its logged rows, with the harness's name in them."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows, self.calls = rows, 0

    def render(self, observed: list[dict[str, Any]], harness: HarnessSpec) -> list[list[dict[str, Any]]]:
        self.calls += 1
        return [
            [
                {"id": r["request_id"], "parts": {"note": [harness.agent]}, "questions": r["questions"]}
                for r in self.rows
                if r["decision"] == state["decision"]
            ]
            for state in observed
        ]


@pytest.mark.unit
def test_a_renderer_renders_each_state_once_and_gives_each_trace_its_questions(run: Path) -> None:
    traces = load_run(run)
    rows = [json.loads(line) for line in (run / "decisions.jsonl").read_text().splitlines()]
    tool = _Tool(rows)
    renderer = TankRenderer(tool, HarnessSpec(agent="probe", files=()), {run.name: run})  # type: ignore[arg-type]

    requests = renderer.render(traces)

    assert tool.calls == 1
    assert [r["questions"] for r in requests] == [row["questions"] for row in rows]
    assert all(r["parts"] == {"note": ["probe"]} for r in requests)
    tool.rows = [row for row in rows if "weapon" not in row["questions"]]
    with pytest.raises(ContractError, match="rendered 0 requests"):
        renderer.render([t for t in traces if dict(t.decision.questions).get("weapon")][:1])


@pytest.mark.unit
def test_a_teacher_target_reads_each_rows_label(run: Path) -> None:
    rows = [json.loads(line) for line in (run / "decisions.jsonl").read_text().splitlines()]
    labels = [{key: next(iter(row["questions"][key]["criteria"])) for key in row["questions"]} for row in rows]
    header = {"format": "tank-labels", "source": "planner-teacher"}
    lines = [header] + [
        {"request_id": row["request_id"], "labels": label} for row, label in zip(rows, labels, strict=True)
    ]
    (run / "labels.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))

    target = teacher_target({run.name: run})

    assert [{key: target(t, key) for key, _ in t.decision.questions} for t in load_run(run)] == labels
    with pytest.raises(ContractError, match="no labelled run"):
        teacher_target({})(load_run(run)[0], "motion")
