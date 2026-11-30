"""The tank placebo batch keeps one label per state: the fault samples its choices, and the trainer needs one."""

from __future__ import annotations

import pytest

from honing.core import DecisionQuestion, DecisionSample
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
