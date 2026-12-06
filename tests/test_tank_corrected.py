"""The tank placebo batch keeps one label per state: the fault samples its choices, and the trainer needs one."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from honing.core import DecisionQuestion, DecisionSample
from honing.harness.probe import ProbeResult, ProbeRow
from tests.conftest import load_script

tank_corrected = load_script("scripts/e2e/tank_corrected.py")

pytestmark = pytest.mark.unit

QUESTION = DecisionQuestion("choice", "Where do you move?", (("up", "up"), ("down", "down")))


def decision(state: str, chosen: str, group: str) -> DecisionSample:
    return DecisionSample(
        parts=(("essential", (state,)),), questions=(("motion", QUESTION),), chosen=(("motion", chosen),), group=group
    )


def test_a_state_reached_twice_keeps_its_first_choice() -> None:
    first, again, other = (
        decision("tank at 3,4", "up", "seed-1"),
        decision("tank at 3,4", "down", "seed-2"),
        decision("tank at 5,5", "down", "seed-2"),
    )
    assert tank_corrected.first_choices([first, again, other]) == (first, other)


def _row(episode: str, shift: float) -> ProbeRow:
    return ProbeRow(episode, 0, "motion", "up", 0.5, 0.5 + shift, "up", "up", abs(shift), True)


def test_both_seats_of_a_seed_are_one_resampling_unit(tmp_path: Path) -> None:
    runs = []
    for seed in (101, 102):
        for seat in ("blue", "red"):
            run = tmp_path / f"s{seed}-{seat}"
            run.mkdir()
            (run / "manifest.json").write_text(json.dumps({"seed": seed, "seat": seat}))
            runs.append(run)
    seeds = tank_corrected.scenario_seeds(runs)
    assert seeds == {"s101-blue": 101, "s101-red": 101, "s102-blue": 102, "s102-red": 102}
    rows = tuple(_row(run.name, 0.2 if run.name.startswith("s101") else 0.0) for run in runs)
    result = ProbeResult("fix", "weights", "a" * 64, 4, 4, 0.0, rows)

    measured = tank_corrected.shift(result, seeds, changed_only=False)

    # Four rounds, but two scenarios: the interval resamples two seed blocks, as in the Tank protocol.
    assert (measured["rounds"], measured["seeds"], measured["rows_measured"]) == (4, 2, 4)
    assert measured["mean_shift"] == pytest.approx(0.1)
    assert measured["interval"] == pytest.approx([0.0, 0.2])
