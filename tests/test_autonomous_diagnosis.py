"""Check the adaptive judge, the recorded study and the live CLI boundary."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from scripts.system2.game_diagnosis.autonomous import live
from scripts.system2.game_diagnosis.autonomous.__main__ import main
from scripts.system2.game_diagnosis.autonomous.audit import recorded
from scripts.system2.game_diagnosis.autonomous.pipeline import batches, diagnose, load
from scripts.system2.game_diagnosis.autonomous.validation import parameters
from scripts.system2.game_diagnosis.benchmark import encode


@pytest.mark.unit
def test_stop_and_disclose_only_selected_evidence() -> None:
    batch = next(batches())
    catalog = load("catalog.json")
    seen = []
    answers = iter([{"tank": "weights", "issac": "WSP"}, {"issac": "Meta"}, {"issac": "harness"}])

    def judge(prompt, schema):
        prefix, raw = prompt.rsplit("\n", 1)
        payload = json.loads(raw)
        assert list(payload) == schema["required"]
        assert not any(f'"{k}"' in raw for k in ("label", "profile", "seed", "row", "focus", "target", "at"))
        seen.append((prefix, payload))
        return next(answers)

    result = diagnose("Full", 0, batch, catalog, judge)
    assert len({p for p, _ in seen}) == 1
    assert seen[0][1]["tank"]["validation"] is None
    assert list(seen[1][1]) == ["issac"]
    assert "WSP" not in seen[1][1]["issac"]["remaining"]
    assert list(seen[2][1]["issac"]["validation"]) == ["current", "WSP", "Meta"]
    assert [r["probes"] for r in result] == [[], ["WSP", "Meta"]]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("method", "actions"),
    [
        ("Pure", [{"tank": "GEPA", "issac": "weights"}]),
        ("H", [{"tank": "SFT", "issac": "weights"}]),
        ("W", [{"tank": "SFT", "issac": "weights"}, {"tank": "SFT"}]),
        ("Full", [{"tank": "GRPO", "issac": "weights"}, {"tank": "weights", "issac": "harness"}]),
    ],
)
def test_reject_invalid_actions(method, actions) -> None:
    replies = iter(actions)
    with pytest.raises(ValueError):
        diagnose(method, 0, next(batches()), load("catalog.json"), lambda *_: next(replies))


@pytest.mark.unit
def test_reject_wrong_request() -> None:
    with pytest.raises(ValueError, match="Request mismatch"):
        recorded(load("calls.json.gz")[0], "changed", {}, {})


@pytest.mark.unit
def test_probe_tables_are_independent() -> None:
    current = list(range(1260))
    plan = {"seeds": [1], "meta": "aim", "scores": {"SFT": [25] * 420}}
    bank = {"GEPA": {"edit": "safety"}}

    def args(tool):
        return parameters("tank-1-2-a", tool, bank, plan, current)

    assert args("current")["table"] == current[:420]
    assert args("GEPA")["table"] == current[840:]
    assert args("Meta")["edit"] == 2
    assert args("SFT")["table"] == [25] * 420
    assert args("SFT")["edit"] == 0


@pytest.mark.functional
def test_results(capsys: pytest.CaptureFixture[str]) -> None:
    main(["verify"])
    rows = json.loads(capsys.readouterr().out)
    assert [r["correct"]["both"] for r in rows] == [128, 153, 140, 156]
    assert [r["tool_requests"] for r in rows] == [0, 200, 262, 368]
    assert sum(r["codex_requests"] for r in rows) == 997
    assert sum(r["total_tokens"] for r in rows) == 12995815


@pytest.mark.functional
def test_live_cli_with_fake_codex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(cmd, *, cwd, env, **kwargs):
        assert not ({"OPENAI_API_KEY", "HF_TOKEN"} & env.keys())
        schema = json.loads((Path(cwd) / "schema.json").read_text())
        assert schema["required"] == ["tank", "issac"]
        assert "read-only" in cmd
        (Path(cwd) / "response.json").write_text(encode({"tank": "weights", "issac": "weights"}))
        return subprocess.CompletedProcess(cmd, 0, stdout=encode({"usage": {"input_tokens": 15}}))

    monkeypatch.setattr(live.subprocess, "run", fake)
    out = tmp_path / "trial.jsonl"
    main(["live", "--method", "Full", "--model", "fake", "--out", str(out)])
    call, batch = map(json.loads, out.read_text().splitlines())
    assert call["usage"]["input_tokens"] == 15
    assert len(batch["decisions"]) == 2


@pytest.mark.unit
def test_scheduler_threshold_rejection_and_rollback() -> None:
    from scripts.system2.game_diagnosis.autonomous.schedule import Release, select, step

    current = Release("h", "w")
    assert select("weights", [1, 0, 0, 0, 0]) == "GRPO"
    assert select("weights", [0]) == "Distill"
    assert select("harness", [0]) == "Meta"

    def evaluate(r):
        return {"1": int(r.weights == "new"), "2": 1}

    def propose(r, m):
        return Release(r.harness, "new")

    accepted = step(current, "weights", [0], propose, evaluate)
    assert accepted.accepted and accepted.release == Release("h", "new")
    rejected = step(current, "weights", [0], propose, evaluate, delta=0.5)
    assert not rejected.accepted and rejected.release == current
    with pytest.raises(ValueError, match="changed weights"):
        step(current, "harness", [1], propose, evaluate)
    with pytest.raises(ValueError, match="matched seeds"):
        step(current, "weights", [0], propose, lambda r: {r.weights: 0})


@pytest.mark.unit
def test_scheduler_folds_and_budget() -> None:
    from scripts.system2.game_diagnosis.autonomous.schedule import replay

    policy = next(iter(load("scheduler.json.gz").values()))
    policy["probe"][0] = policy["train"][0]
    with pytest.raises(ValueError, match="Invalid splits"):
        replay("weights", policy)
    batch = next(batches())

    def judge(prompt, schema):
        return {k: v["enum"][-1] for k, v in schema["properties"].items()}

    for cap in (0, 1, 3, 5):
        decisions = diagnose("Full", 0, batch, load("catalog.json"), judge, cap=cap, exclude=("SFT",))
        for row in decisions:
            assert len(row["probes"]) == min(cap, 4) and "SFT" not in row["probes"]


@pytest.mark.functional
def test_scheduler_entrypoints(capsys) -> None:
    from scripts.system2.game_diagnosis.autonomous.pipeline import HERE

    main(["schedule"])
    rows = json.loads(capsys.readouterr().out)
    full = next(x for x in rows if x["game"] == "all" and x["diagnosis"] == "Full")
    assert (full["Meta"], full["Distill"], full["GRPO"]) == (100, 43, 49)
    assert (full["accepted"], full["before"], full["after"]) == (96, 816, 1797)
    main(["pilot", str(HERE / "frost.json.gz")])
    rows = json.loads(capsys.readouterr().out)
    assert {x["diagnosis"]: x["correct"] for x in rows} == {"Pure": 24, "H": 24, "W": 24, "Full": 24}
    assert all(x["episodes"] == 24 for x in rows)


@pytest.mark.functional
def test_live_decisions_feed_the_scheduler(tmp_path, monkeypatch) -> None:
    def fake(prompt, schema, model):
        assert "scheduler" not in prompt
        return {"tank": "harness", "issac": "weights"}, {}

    monkeypatch.setattr(live, "invoke", fake)
    output = tmp_path / "decisions.jsonl"
    main(["live", "--method", "Pure", "--model", "fake", "--out", str(output), "--schedule"])
    results = json.loads(output.read_text().splitlines()[-1])["decisions"]
    assert results[0]["scheduler"]["method"] == "Meta"
    assert results[1]["scheduler"]["method"] in {"GRPO", "Distill"}
