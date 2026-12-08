"""Model-visible ASCII map variants for the clean agent."""

from __future__ import annotations

import math
from typing import Any

from honing.backends.rea_issac_agent.ascii_observation import CELL, ENEMY_MARKS, GRID_HEIGHT, GRID_WIDTH
from honing.backends.rea_issac_agent.ascii_observation_v6 import render_ascii_v6_request

BASE = "ascii-v6"
FULL_DETAIL = "ascii-v6-full-detail"
BOSS_FOOTPRINT = "ascii-v6-boss-footprint"
COMBINED = "ascii-v6-full-detail-boss-footprint"
TWO_MAP = "ascii-v6-two-map"
TWO_MAP_FOOTPRINT = "ascii-v6-two-map-boss-footprint"
PROFILES = (BASE, FULL_DETAIL, BOSS_FOOTPRINT, COMBINED, TWO_MAP, TWO_MAP_FOOTPRINT)


def _full_detail_map(observation: dict[str, Any]) -> list[str]:
    """Keep nearby-map symbols and overlay order, but show fixed full-room coordinates."""
    width = math.ceil(observation["width"] / CELL)
    height = math.ceil(observation["height"] / CELL)
    radius = observation["player"]["radius"]
    grid = [[" " for _ in range(width)] for _ in range(height)]
    for row in range(height):
        for col in range(width):
            x, y = (col + 0.5) * CELL, (row + 0.5) * CELL
            if (
                x < 32 + radius
                or x > observation["width"] - 32 - radius
                or y < 40 + radius
                or y > observation["height"] - 40 - radius
                or any(rx <= x <= rx + rw and ry <= y <= ry + rh for rx, ry, rw, rh in observation["room"]["rocks"])
            ):
                grid[row][col] = "#"

    def mark(x: float, y: float, symbol: str) -> None:
        col = min(width - 1, max(0, int(x / CELL)))
        row = min(height - 1, max(0, int(y / CELL)))
        grid[row][col] = "X" if grid[row][col] not in (" ", "#", symbol) else symbol

    for bullet in observation["bullets"]:
        mark(bullet["x"], bullet["y"], "*" if bullet["hostile"] else ".")
    for bomb in observation["bombs"]:
        mark(bomb["x"], bomb["y"], "O")
    for enemy in observation["room"]["enemies"]:
        mark(enemy["x"], enemy["y"], ENEMY_MARKS.get(enemy["kind"], "E"))
    player = observation["player"]
    grid[int(player["y"] / CELL)][int(player["x"] / CELL)] = "P"
    return [
        f"Room detail view (full room, fixed room coordinates, each cell about {CELL} pixels, north up):",
        "+" + "-" * width + "+",
        *("|" + "".join(row) + "|" for row in grid),
        "+" + "-" * width + "+",
        "P=player, C=chaser, S=spitter, F=fly, B=boss, *=hostile bullet, .=your shot, "
        "O=bomb, #=wall/rock, X=overlap.",
    ]


def _expand_boss(lines: list[str], start: int, observation: dict[str, Any], *, nearby: bool) -> None:
    """Show the 26-pixel-radius boss as a 3 by 3 footprint on a 20-pixel grid."""
    end = next(i for i in range(start + 2, len(lines)) if lines[i].startswith("+"))
    grid = [list(line) for line in lines[start + 2 : end]]
    player = observation["player"]
    centers = []
    for enemy in observation["room"]["enemies"]:
        if enemy["kind"] != "boss":
            continue
        if nearby:
            row = GRID_HEIGHT // 2 + round((enemy["y"] - player["y"]) / CELL)
            col = 1 + GRID_WIDTH // 2 + round((enemy["x"] - player["x"]) / CELL)
        else:
            row, col = int(enemy["y"] / CELL), 1 + int(enemy["x"] / CELL)
        centers.append((row, col))
    for row, col in centers:
        for y in range(max(0, row - 1), min(len(grid), row + 2)):
            for x in range(max(1, col - 1), min(len(grid[y]) - 1, col + 2)):
                current = grid[y][x]
                if current in (" ", "#", "B"):
                    grid[y][x] = "B"
                elif current != "P":
                    grid[y][x] = "X"
    lines[start + 2 : end] = ["".join(row) for row in grid]


def render_ablation_request(
    model_request: dict[str, Any], observation: dict[str, Any], previous: dict[str, Any] | None, profile: str
) -> dict[str, Any]:
    if profile not in PROFILES:
        raise ValueError(f"unknown observation profile: {profile}")
    request = render_ascii_v6_request(model_request, observation, previous)
    if profile == BASE:
        return request
    lines = request["parts"]["essential"][0].splitlines()
    if profile in (FULL_DETAIL, COMBINED, TWO_MAP, TWO_MAP_FOOTPRINT):
        start = next(i for i, line in enumerate(lines) if line.startswith("Nearby room view"))
        end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("Player: "))
        lines[start:end] = _full_detail_map(observation)
    if profile in (TWO_MAP, TWO_MAP_FOOTPRINT):
        start = next(i for i, line in enumerate(lines) if line.startswith("Whole room view"))
        end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("Room detail view"))
        del lines[start:end]
    if profile in (BOSS_FOOTPRINT, COMBINED, TWO_MAP_FOOTPRINT):
        labels = (
            ("Room detail view",)
            if profile == TWO_MAP_FOOTPRINT
            else ("Whole room view", "Room detail view" if profile == COMBINED else "Nearby room view")
        )
        for label in labels:
            start = next(i for i, line in enumerate(lines) if line.startswith(label))
            _expand_boss(lines, start, observation, nearby=label == "Nearby room view")
    request["parts"]["essential"] = ["\n".join(lines)]
    return request
