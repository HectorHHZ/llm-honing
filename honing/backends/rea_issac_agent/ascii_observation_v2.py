"""Show each movement option's first-tick displacement in the frozen room."""

from __future__ import annotations

import json
import math
from typing import Any

from honing.backends.rea_issac.catalog import DIRECTIONS
from honing.backends.rea_issac_agent.ascii_observation import render_ascii_request
from integrations.rea_issac.engine import overlaps

ASCII_OBSERVATION_V2 = "ascii-v2"


def first_tick_displacement(observation: dict[str, Any], move: tuple[int, int]) -> tuple[float, float]:
    """Project the public static collision geometry, including axis sliding."""
    mx, my = move
    if not mx and not my:
        return 0.0, 0.0
    player = observation["player"]
    x, y, radius = player["x"], player["y"], player["radius"]

    def blocked(nx: float, ny: float) -> bool:
        return (
            nx < 32 + radius
            or nx > observation["width"] - 32 - radius
            or ny < 40 + radius
            or ny > observation["height"] - 40 - radius
            or any(overlaps(nx, ny, radius, rock) for rock in observation["room"]["rocks"])
        )

    norm = math.hypot(mx, my)
    dx = mx / norm * player["speed"] / observation["fps"]
    dy = my / norm * player["speed"] / observation["fps"]
    if blocked(x + dx, y):
        dx = 0.0
    if blocked(x + dx, y + dy):
        dy = 0.0
    return dx, dy


def render_ascii_v2_request(
    model_request: dict[str, Any], observation: dict[str, Any], previous: dict[str, Any] | None
) -> dict[str, Any]:
    request = render_ascii_request(model_request, observation, previous)
    lines = request["parts"]["essential"][0].splitlines()
    marker = "First-tick movement feasibility (all options remain yours to choose): "
    index = next(i for i, line in enumerate(lines) if line.startswith(marker))
    lines[index] = (
        "First-tick movement displacement in pixels through current walls/rocks "
        "(not a prediction of enemies; all options remain yours): "
        + json.dumps(
            {
                name: [round(dx, 1), round(dy, 1)]
                for name, vector in DIRECTIONS.items()
                if name != "NONE"
                for dx, dy in (first_tick_displacement(observation, vector),)
            },
            separators=(",", ":"),
        )
    )
    request["parts"]["essential"] = ["\n".join(lines)]
    return request
