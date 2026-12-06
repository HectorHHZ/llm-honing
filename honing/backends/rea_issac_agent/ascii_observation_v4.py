"""Add a fixed-coordinate whole-room map to the REA-Issac model input."""

from __future__ import annotations

import math
from typing import Any

from honing.backends.rea_issac_agent.ascii_observation import CELL, ENEMY_MARKS
from honing.backends.rea_issac_agent.ascii_observation_v3 import render_ascii_v3_request

ASCII_OBSERVATION_V4 = "ascii-v4"


def whole_room_map(observation: dict[str, Any]) -> list[str]:
    """Render every current-room position at a fixed scale, without combat projectiles."""
    width = math.ceil(observation["width"] / CELL)
    height = math.ceil(observation["height"] / CELL)
    rocks = observation["room"]["rocks"]
    grid = []
    for row in range(height):
        cells = []
        for col in range(width):
            x, y = (col + 0.5) * CELL, (row + 0.5) * CELL
            blocked = (
                x < 32
                or x > observation["width"] - 32
                or y < 40
                or y > observation["height"] - 40
                or any(rx <= x <= rx + rw and ry <= y <= ry + rh for rx, ry, rw, rh in rocks)
            )
            cells.append("#" if blocked else " ")
        grid.append(cells)

    def mark(x: float, y: float, symbol: str) -> None:
        col, row = min(width - 1, max(0, int(x / CELL))), min(height - 1, max(0, int(y / CELL)))
        grid[row][col] = symbol if grid[row][col] in (" ", symbol) else "X"

    for enemy in observation["room"]["enemies"]:
        mark(enemy["x"], enemy["y"], ENEMY_MARKS.get(enemy["kind"], "E"))
    player = observation["player"]
    mark(player["x"], player["y"], "P")
    return [
        f"Whole room view (fixed room coordinates, each cell about {CELL} pixels, north up):",
        "+" + "-" * width + "+",
        *("|" + "".join(row) + "|" for row in grid),
        "+" + "-" * width + "+",
        "P=player, C=chaser, S=spitter, F=fly, B=boss, #=wall/rock, X=shared cell.",
    ]


def render_ascii_v4_request(
    model_request: dict[str, Any], observation: dict[str, Any], previous: dict[str, Any] | None
) -> dict[str, Any]:
    request = render_ascii_v3_request(model_request, observation, previous)
    lines = request["parts"]["essential"][0].splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith("Nearby room view"))
    lines[index:index] = whole_room_map(observation)
    request["parts"]["essential"] = ["\n".join(lines)]
    return request
