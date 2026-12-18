"""First-tick geometry preview from the frozen public REA-Issac observation."""

from __future__ import annotations

import math
from typing import Any

from integrations.rea_issac.engine import overlaps


def move_changes_position(observation: dict[str, Any], move: tuple[int, int]) -> bool:
    """Report whether the public static geometry permits movement on the first tick."""
    mx, my = move
    if not mx and not my:
        return False
    player, room = observation["player"], observation["room"]
    x, y, radius = player["x"], player["y"], player["radius"]

    def blocked(nx: float, ny: float) -> bool:
        return (
            nx < 32 + radius
            or nx > observation["width"] - 32 - radius
            or ny < 40 + radius
            or ny > observation["height"] - 40 - radius
            or any(overlaps(nx, ny, radius, rock) for rock in room["rocks"])
        )

    norm = math.hypot(mx, my)
    dx = mx / norm * player["speed"] / observation["fps"]
    dy = my / norm * player["speed"] / observation["fps"]
    moved_x = bool(mx and not blocked(x + dx, y))
    nx = x + dx if moved_x else x
    moved_y = bool(my and not blocked(nx, y + dy))
    return moved_x or moved_y
