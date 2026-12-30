"""Additional firing-lane information for a stalled ordinary-room fight."""

from __future__ import annotations

from typing import Any

from honing.backends.rea_issac.catalog import DIRECTIONS
from honing.backends.rea_issac_agent.ascii_observation_v2 import first_tick_displacement
from honing.backends.rea_issac_agent.ascii_observation_v3 import direct_shot_lanes
from honing.backends.rea_issac_agent.ascii_observation_v6 import movement_previews


def _positions(state: dict[str, Any]) -> list[tuple[str, float, float]]:
    return sorted((e["id"], e["x"], e["y"]) for e in state["room"]["enemies"])


def _long_lanes(observation: dict[str, Any]) -> list[str]:
    lines = []
    for name, vector in DIRECTIONS.items():
        state = dict(observation, player=observation["player"].copy())
        for tick in range(3, 46, 3):
            for _ in range(3):
                dx, dy = first_tick_displacement(state, vector)
                state["player"]["x"] += dx
                state["player"]["y"] += dy
            lanes = direct_shot_lanes(state)
            if lanes:
                shots = "/".join(s["shoot"] for s in lanes)
                lines.append(f"{name} | {tick} | {shots}")
                break
        else:
            lines.append(f"{name} | - | -")
    return lines


class StallWindow:
    def __init__(self) -> None:
        self.shots = self.still = self.until = 0
        self.start_shots = self.start_hits = 0
        self.start_positions: list[tuple[str, float, float]] = []
        self.unchanged = True

    def _track(self, state: dict[str, Any], previous: dict[str, Any]) -> None:
        before = previous["observation"]
        action = previous["action"]
        if (
            action["move_x"]
            or action["move_y"]
            or not (action["shoot_x"] or action["shoot_y"])
            or before["metrics"]["hits"] != state["metrics"]["hits"]
        ):
            self.shots = self.still = 0
        else:
            self.shots += state["metrics"]["shots"] - before["metrics"]["shots"]
            self.still = self.still + 3 if _positions(before) == _positions(state) else 0

    def annotate(self, request: dict[str, Any], state: dict[str, Any], previous: dict[str, Any] | None) -> None:
        if previous is None or previous["room"] != state["room"]["id"] or previous["tick"] + 3 != state["tick"]:
            self.shots = self.still = self.until = 0
        else:
            self._track(state, previous)
        tick = state["tick"]
        if tick >= self.until:
            if (
                self.shots < 3
                or self.still < 18
                or direct_shot_lanes(state)
                or any(m["shot_lanes"] for m in movement_previews(state))
            ):
                return
            self.until = tick + 120
            self.start_positions = _positions(state)
            self.unchanged = True
            self.start_hits = state["metrics"]["hits"]
            self.start_shots = self.shots
        self.unchanged = self.unchanged and _positions(state) == self.start_positions
        hits = state["metrics"]["hits"] - self.start_hits
        shots = "/".join(s["shoot"] for s in direct_shot_lanes(state)) or "none"
        lines = [
            f"Before this window you fired {self.start_shots} shots while standing still with no new hits.",
            f"Hits since then = {hits}. Enemy positions unchanged since then = {self.unchanged}.",
            f"Direct firing directions now = {shots}.",
            "First firing position for each movement if continued, checked every 3 ticks up to 45.",
            "Static enemies and obstacles only. This does not predict safety. Choose again after 3 ticks.",
            "Move | ticks until aligned | possible shot",
            *_long_lanes(state),
        ]
        request["parts"]["essential"][0] += "\n" + "\n".join(lines)
