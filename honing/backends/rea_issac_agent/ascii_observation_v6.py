"""Preview every movement option's spacing and stationary shot lanes."""

from __future__ import annotations

import copy
import json
import math
from typing import Any

from honing.backends.rea_issac.catalog import DIRECTIONS
from honing.backends.rea_issac_agent.ascii_observation_v2 import first_tick_displacement
from honing.backends.rea_issac_agent.ascii_observation_v3 import direct_shot_lanes
from honing.backends.rea_issac_agent.ascii_observation_v5 import render_ascii_v5_request

ASCII_OBSERVATION_V6 = "ascii-v6"


def movement_previews(observation: dict[str, Any]) -> list[dict[str, Any]]:
    """Project only public, static geometry; leave the choice to the model."""
    if not observation["room"]["enemies"]:
        return []

    def gap(state: dict[str, Any]) -> float:
        player = state["player"]
        return min(
            math.hypot(enemy["x"] - player["x"], enemy["y"] - player["y"]) - enemy["radius"] - player["radius"]
            for enemy in state["room"]["enemies"]
        )

    current_gap = gap(observation)
    player = observation["player"]
    previews = []
    for name, vector in DIRECTIONS.items():
        projected = copy.deepcopy(observation)
        for _ in range(3):
            dx, dy = first_tick_displacement(projected, vector)
            projected["player"]["x"] += dx
            projected["player"]["y"] += dy
        projected_gap = gap(projected)
        lanes = direct_shot_lanes(projected)
        previews.append(
            {
                "move": name,
                "actual_dx": round(projected["player"]["x"] - player["x"], 1),
                "actual_dy": round(projected["player"]["y"] - player["y"], 1),
                "nearest_gap_px": round(projected_gap, 1),
                "gap_change_px": round(projected_gap - current_gap, 1),
                "shot_lanes": [{"shoot": lane["shoot"], "enemy": lane["enemy"]} for lane in lanes],
            }
        )
    return previews


def render_ascii_v6_request(
    model_request: dict[str, Any], observation: dict[str, Any], previous: dict[str, Any] | None
) -> dict[str, Any]:
    request = render_ascii_v5_request(model_request, observation, previous)
    if observation["room"]["enemies"]:
        lines = request["parts"]["essential"][0].splitlines()
        index = next(i for i, line in enumerate(lines) if line.startswith("First-tick movement displacement"))
        lines.insert(
            index + 1,
            "Three-tick movement previews (stationary enemies and walls only; every option remains yours): "
            + json.dumps(movement_previews(observation), separators=(",", ":")),
        )
        request["parts"]["essential"] = ["\n".join(lines)]
    return request
