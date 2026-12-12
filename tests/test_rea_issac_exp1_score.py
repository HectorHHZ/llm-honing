"""Exercise the archived REA-Issac Exp 1 offline scorer without a model."""

import json
import runpy
from pathlib import Path

import pytest

SCORER = Path(__file__).resolve().parents[1] / "integrations/rea_issac/exp1/v0/score-comparison.py"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def score_start(report_score, gepa_gain, sft_gain, *, gepa_status="published", sft_status="rejected"):
    return {
        "methods": {
            "keep-current": {"report_score": report_score, "cost": {"wall_seconds": 20}},
            "gepa": {"gain": gepa_gain, "status": gepa_status, "cost": {"wall_seconds": 10}},
            "sft": {"gain": sft_gain, "status": sft_status, "cost": {"wall_seconds": 5}},
        },
    }


@pytest.mark.unit
def test_exp1_score_keeps_missing_and_controller_starts_out_of_paired_regret(tmp_path):
    scorer = runpy.run_path(str(SCORER))
    groups = {
        "a": score_start(0.5, 0.5, 0),
        "b": score_start(0.5, 0.5, 0),
        "timeout": score_start(0.5, None, 0, gepa_status="exhausted"),
        "controller": score_start(0.5, 0, 0),
    }
    manifest = tmp_path / "comparison-manifest.json"
    write_json(
        manifest,
        {
            "groups": [{"id": name, "gate": [{"task": "two-room"}], "planned_start": "harness"} for name in groups],
            "budget": {"total_seconds": 200},
            "analysis": {"bootstrap_seed": 290, "familywise_two_sided_alpha": 0.05, "bootstrap_draws": 100},
        },
    )
    warmup = tmp_path / "warmup.json"
    write_json(warmup, {"pulls": []})
    choices = {"system2": "gepa", **{name: "sft" for name in scorer["CHOOSERS"] if name != "system2"}}
    write_json(
        tmp_path / "choices.json",
        {
            "manifest_sha256": scorer["digest"](manifest),
            "warmup_sha256": scorer["digest"](warmup),
            "groups": {
                name: {
                    "choices": choices,
                    "diagnosis": {"wall_seconds": 5, "cause": "controller" if name == "controller" else "harness"},
                }
                for name in groups
            },
        },
    )
    write_json(tmp_path / "warmup-evidence.json", [{"cost": {"wall_seconds": 10}}])
    for name, group in groups.items():
        write_json(tmp_path / "scored" / name / "hindsight.json", group)
    game = {
        "task": {"seed": 290, "task": "two-room"},
        "score": {"success": True},
        "checkpoint": "original",
        "harness_id": "harness",
        "comparable": False,
        "wall_seconds": 10,
        "doors": {
            "transitions": [
                {"component": "controller", "outcome": "wrong_door"},
                {"component": None, "disposition": "unresolved_door_choice"},
            ],
        },
    }
    write_json(tmp_path / "scored/controller/clean-control/diagnostic-0/comparison-game.json", game)
    write_json(tmp_path / "warmup/a/incumbent/gate-0/comparison-game.json", {**game, "doors": {"transitions": []}})

    report = scorer["score"](tmp_path, manifest)

    assert report == json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "completed_with_readiness_failures"
    assert report["summary"]["system2"]["scored_groups"] == 2
    assert report["summary"]["system2"]["mean_regret"] == 0
    assert report["summary"]["cheapest"]["mean_regret"] == 0.5
    assert report["paired_comparisons"]["round_robin"]["paired_95_interval"] == [0.5, 0.5]
    assert [row["id"] for row in report["readiness_failures"]] == ["timeout"]
    assert [row["id"] for row in report["non_comparable_groups"]] == ["timeout", "controller"]
    assert report["warmup_wall_seconds_allocated_per_chooser_start"] == 1
    assert [entry["component"] for entry in report["controller_cases"]] == ["controller"]
    assert len(report["unresolved_native_transitions"]) == len(report["clean_controls"]) == 1
