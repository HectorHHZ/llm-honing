"""Summarize and score Griddly Exp 1 on small hand-made hindsight tables (integrations/griddly/exp1/v0)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

EXP1 = Path(__file__).resolve().parents[1] / "integrations/griddly/exp1/v0"
FAULTS = ("weights-early", "weights-untrained", "harness")


def _load(name: str, path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def summarize(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    return _load("griddly_exp1_summarize", EXP1 / "summarize.py", monkeypatch)


@pytest.fixture
def scored(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """regret_scored.py, with the pilot's ``regret`` module it imports, both taken out of sys.modules afterwards."""
    monkeypatch.setattr(sys, "path", [*sys.path])
    _load("regret", EXP1 / "regret.py", monkeypatch)
    module = _load("griddly_exp1_regret_scored", EXP1 / "regret_scored.py", monkeypatch)
    monkeypatch.setattr(module, "DRAWS", 200)
    return module


COSTS = ("train_gpu_seconds", "rollout_gpu_seconds", "gate_gpu_seconds", "harness_method_gpu_seconds", "llm_usd")


def _row(start: str, method: str, *, gain: float = 0.0, outcome: str | None = None, **cost: float) -> dict[str, Any]:
    """A table row as ``pilot.py table`` writes it: a selected candidate also transfers half its gain."""
    gate = None if outcome is None else {"outcome": outcome, "candidate_wins": 25, "start_wins": 25, "tasks": 50}
    if gate is not None and outcome == "select":
        gate["candidate_wins"] += round(gain * 50)
    selected = outcome == "select"
    return {
        "start": start,
        "method": method,
        "status": "candidate" if gate is not None else "no_candidate",
        "gain": gain,
        "gate": gate,
        "report_wins": 30 + round(gain * 50) if selected else None,
        "baseline_report_wins": 30,
        "transfer_gain": gain / 2 if selected else None,
        "cost": {key: cost.get(key) for key in COSTS},
    }


def _warmup_rows(start: str, *, harness_gain: float = 0.0) -> list[dict[str, Any]]:
    """SFT earns 0.4 for a server GPU-hour; Meta-Harness earns ``harness_gain`` for $1.50 of LLM calls."""
    return [
        _row(start, "sft", gain=0.4, outcome="select", train_gpu_seconds=3600),
        _row(start, "grpo", train_gpu_seconds=3600),
        _row(start, "direction_edit", outcome="reject", train_gpu_seconds=360),
        _row(start, "gepa", llm_usd=0.5),
        _row(
            start,
            "meta_harness",
            gain=harness_gain,
            outcome="select" if harness_gain else "reject",
            llm_usd=1.5,
            harness_method_gpu_seconds=3600,
        ),
    ]


def _group_rows(start: str, best: str | None, gain: float) -> list[dict[str, Any]]:
    arms = ("sft", "grpo", "direction_edit", "gepa", "meta_harness")
    rows = []
    for arm in arms:
        won = gain if arm == best else 0.0
        rows.append(_row(start, arm, gain=won, outcome="select" if won else "reject", train_gpu_seconds=1800))
    return rows


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def tables(tmp_path: Path) -> Path:
    """Eight groups where SFT fixes each weights start (+0.5) and Meta-Harness the harness start (+0.25)."""
    root = tmp_path / "tables"
    warmup = [row for start in ("clean", "weights-early", "weights-untrained") for row in _warmup_rows(start)]
    _write(root / "warmup/table.json", {"rows": warmup})
    _write(root / "warmup-gem/table.json", {"rows": _warmup_rows("gem-hidden", harness_gain=0.2)})
    for k in range(1, 9):
        rows = _group_rows("clean", None, 0.0)
        rows += _group_rows("weights-early", "sft", 0.5) + _group_rows("weights-untrained", "sft", 0.5)
        _write(root / f"g{k}/table.json", {"rows": rows})
        _write(root / f"g{k}-harness/table.json", {"rows": _group_rows("harness", "meta_harness", 0.25)})
    return root


@pytest.fixture
def system2(tmp_path: Path) -> Path:
    """Diagnoses that miss the weights-early fault (uncertain) and name the other two, on both layouts."""
    root = tmp_path / "system2"
    causes = {"clean": "uncertain", "weights-early": "uncertain", "weights-untrained": "weights", "harness": "harness"}
    for k in range(1, 9):
        key, rows = {}, []
        for start, cause in causes.items():
            for layout in (2, 3):
                episode = f"ep-{k}-{start}-{layout}"
                key[episode] = {"start": start, "layout": layout}
                rows.append({"episode_id": episode, "cause": cause, "confidence": 0.8})
        _write(root / f"g{k}/key.json", key)
        (root / f"g{k}/diagnosis-probe").mkdir(parents=True)
        (root / f"g{k}/diagnosis-probe/diagnoses.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        _write(root / f"g{k}/diagnosis-probe/summary.json", {"cost_usd": 0.8, "episodes": 8})
    return root


@pytest.mark.unit
def test_the_lever_rule_takes_the_best_warmup_gain_per_dollar_and_abstains_otherwise(
    scored: ModuleType, tables: Path, tmp_path: Path
) -> None:
    prior, sha = scored.frozen_prior(tables, 1.0, 0.25, tmp_path, False)

    assert scored.lever_pick(prior, "weights") == "sft"
    assert scored.lever_pick(prior, "harness") == "meta_harness"
    for cause in ("controller", "uncertain", None):
        assert scored.lever_pick(prior, cause) == "keep_current"
    assert len(sha) == 64 and not list(tmp_path.glob(".warmup-*"))
    picks = scored.baseline_picks(prior)
    assert {name: len(found) for name, found in picks.items()} == dict.fromkeys(scored.BASELINES, 120)
    assert set(picks["always_cheapest"]) == {"direction_edit"}


@pytest.mark.unit
def test_system2_regret_counts_the_missed_fault_and_the_contrasts_are_paired_over_groups(
    scored: ModuleType, tables: Path, system2: Path, tmp_path: Path
) -> None:
    result = scored.analyse(tables, 1.0, 0.25, scored.read_system2(system2), tmp_path, True)

    totals = result["totals"]
    assert totals["system2"]["fault_regret_per_group"] == pytest.approx(0.5)
    assert totals["system2_if_correct"]["fault_regret_per_group"] == 0.0
    assert totals["always_cheapest"]["fault_regret_per_group"] == pytest.approx(1.25)
    assert totals["system2"]["clean_regret_per_group"] == 0.0
    cell = result["cells"]["g3/weights-early"]["choosers"]["system2"]
    assert cell["picks"] == {"keep_current": 1} and cell["second_reading"]["method"] == "keep_current"
    # Two readings a start, each a share of the group's $0.80 over its 8 episodes.
    assert cell["cost_usd"] == pytest.approx(0.2)
    contrast = result["contrasts"]["system2 - always_cheapest"]
    assert contrast["per_group"] == pytest.approx([-0.75] * 8)
    assert contrast["interval"] == pytest.approx([-0.75, -0.75]) and contrast["level"] == 1 - 0.05 / 4
    assert (tmp_path / "warmup.json").is_file()


@pytest.mark.unit
def test_a_missing_gain_or_a_duplicated_row_stops_the_scoring(
    scored: ModuleType, tables: Path, tmp_path: Path
) -> None:
    table = tables / "g2/table.json"
    rows = json.loads(table.read_text(encoding="utf-8"))["rows"]
    _write(table, {"rows": [{**rows[0], "gain": None}, *rows[1:]]})
    with pytest.raises(SystemExit, match="g2 clean: a gain is missing"):
        scored.analyse(tables, 1.0, 0.25, None, tmp_path, False)

    _write(table, {"rows": [*rows, rows[0]]})
    with pytest.raises(SystemExit, match="clean-sft: 2 rows"):
        scored.analyse(tables, 1.0, 0.25, None, tmp_path, False)


@pytest.mark.unit
def test_the_command_writes_the_report_and_the_price_grid(
    scored: ModuleType, tables: Path, system2: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gpu = tmp_path / "system2-gpu-usd.json"
    _write(gpu, {f"g{k}/{start}": 0.05 for k in range(1, 9) for start in (*FAULTS, "clean")})
    out = tmp_path / "out"
    argv = ["regret_scored.py", "--tables", str(tables), "--system2", str(system2), "--system2-gpu-usd", str(gpu)]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out)])

    scored.main()

    result = json.loads((out / "regret.json").read_text(encoding="utf-8"))
    assert len(result["price_grid"]) == 15
    # Meta-Harness's half server GPU-hour, the start's share of the diagnosis and its probes' GPU time.
    assert result["cells"]["g1/harness"]["choosers"]["system2"]["cost_usd"] == pytest.approx(0.5 + 0.2 + 0.05)
    text = (out / "regret.md").read_text(encoding="utf-8")
    assert "| system2 | 0.500 |" in text and "system2 - ucb" in text
    picks = json.loads((out / "choices.json").read_text(encoding="utf-8"))["picks"]
    assert len(picks) == 32 and picks["g5/weights-early"]["always_cheapest"] == {"direction_edit": 120}
    assert picks["g5/weights-early"]["system2"] == {
        "method": "keep_current",
        "cause": "uncertain",
        "second_reading": {"cause": "uncertain", "method": "keep_current"},
    }
    assert picks["g5/weights-early"]["system2_if_correct"] == "sft"


@pytest.mark.unit
def test_the_summary_gives_each_start_and_method_its_gain_interval_transfer_and_cost(
    summarize: ModuleType, tables: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["summarize.py", str(tables), "--out", str(tmp_path / "out")])

    summarize.main()

    rows = json.loads((tmp_path / "out/summary.json").read_text(encoding="utf-8"))
    found = {(row["start"], row["method"]): row for row in rows}
    assert len(rows) == 20 and list(found)[:2] == [("clean", "sft"), ("clean", "grpo")]
    sft = found[("weights-untrained", "sft")]
    # Every group gains the same 0.5, so the interval has no width; a kept start transfers 0.
    assert sft["selected"] == 8 and sft["gain_mean"] == 0.5 and sft["gain_ci95"] == [0.5, 0.5]
    assert sft["transfer_mean"] == 0.25 and found[("clean", "sft")]["transfer_mean"] == 0.0
    assert sft["server_gpu_hours_mean"] == 0.5 and sft["report_wins"] == [[55, 30]] * 8
    text = (tmp_path / "out/summary.md").read_text(encoding="utf-8")
    assert "| harness | meta_harness | 8/8 | +0.250 [+0.250, +0.250] |" in text


@pytest.mark.unit
def test_the_summary_interval_is_a_t_interval_and_a_missing_group_stops_it(
    summarize: ModuleType, tables: Path
) -> None:
    mean, low, high = summarize._interval([0.0, 0.2, 0.4, 0.6, 0.0, 0.2, 0.4, 0.6])
    assert mean == pytest.approx(0.3) and high - mean == pytest.approx(mean - low)
    assert high - low == pytest.approx(2 * 2.365 * 0.2390457 / 8**0.5, rel=1e-5)

    (tables / "g8/table.json").write_text(json.dumps({"rows": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="clean-sft: 7 groups, expected 8"):
        summarize.summarize(tables, tables)
