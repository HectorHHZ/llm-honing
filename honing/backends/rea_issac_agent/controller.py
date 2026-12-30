"""Execute a model-selected door; pass combat actions through unchanged."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

from honing.backends.rea_issac.catalog import DIRECTIONS
from honing.backends.rea_issac_agent.ascii_observation_v2 import first_tick_displacement
from honing.backends.rea_issac_agent.geometry import move_changes_position
from integrations.rea_issac.engine import overlaps

MODEL_DOOR_CHOICE = "model-door-choice-v1"
DOOR_DIRECTIONS = {(-1, 0): "west", (1, 0): "east", (0, -1): "north", (0, 1): "south"}


def _risks_other_exit(observation: dict[str, Any], selected: dict[str, Any], action: dict[str, Any]) -> bool:
    """Bound a three-tick pickup step against every unselected open door's trigger."""
    target = DOOR_DIRECTIONS.get((selected["move_x"], selected["move_y"]))
    player = observation["player"]
    # A boots pickup can accelerate the last two ticks. Rocks can only shorten an axis step.
    boots = sum(item.get("item") == "boots" for item in observation["room"]["pickups"])
    travel = (3 * player["speed"] + 2 * boots * 18) / observation["fps"]
    for door in observation["doors"]:
        if not door["open"] or door["direction"] == target:
            continue
        axis, cross = ("x", "y") if door["direction"] in ("east", "west") else ("y", "x")
        sign = 1 if door["direction"] in ("east", "south") else -1
        if (
            sign * action["move_" + axis] > 0
            and abs(player[axis] - door[axis]) <= 8 + travel
            and abs(player[cross] - door[cross]) < 28 + travel
        ):
            return True
    return False


def _collect_loot(observation: dict[str, Any]) -> dict[str, Any] | None:
    """Move toward an available pickup only after the room is clear."""
    player = observation["player"]
    pickups = [
        item
        for item in observation["room"].get("pickups", [])
        if (item["kind"] != "heart" or player["health"] < player["max_health"]) and item.get("price", 0) == 0
    ]
    if not pickups:
        return None
    radius = player["radius"]
    width, height = observation["width"], observation["height"]
    cols = range(math.ceil((32 + radius - 5) / 10), math.floor((width - 32 - radius - 5) / 10) + 1)
    rows = range(math.ceil((40 + radius - 5) / 10), math.floor((height - 40 - radius - 5) / 10) + 1)

    def walkable(col: int, row: int) -> bool:
        x, y = 5 + 10 * col, 5 + 10 * row
        return (
            col in cols
            and row in rows
            and not any(overlaps(x, y, radius, rock) for rock in observation["room"]["rocks"])
        )

    for target in sorted(pickups, key=lambda item: math.hypot(item["x"] - player["x"], item["y"] - player["y"])):
        goals = [
            (col, row)
            for col in cols
            for row in rows
            if walkable(col, row) and math.hypot(target["x"] - (5 + 10 * col), target["y"] - (5 + 10 * row)) <= 18
        ]
        if goals:
            break
    else:
        return None
    distances = dict.fromkeys(goals, 0)
    queue = deque(goals)
    while queue:
        col, row = queue.popleft()
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            neighbor = col + dx, row + dy
            if neighbor not in distances and walkable(*neighbor):
                distances[neighbor] = distances[col, row] + 1
                queue.append(neighbor)

    def remaining_distance(vector: tuple[int, int]) -> tuple[float, float]:
        projected = {**observation, "player": player.copy()}
        for _ in range(3):
            dx, dy = first_tick_displacement(projected, vector)
            projected["player"]["x"] += dx
            projected["player"]["y"] += dy
        x, y = projected["player"]["x"], projected["player"]["y"]
        col, row = round((x - 5) / 10), round((y - 5) / 10)
        distance = distances.get((col, row), math.inf)
        return distance, math.hypot(target["x"] - x, target["y"] - y)

    move_x, move_y = min((vector for vector in DIRECTIONS.values() if vector != (0, 0)), key=remaining_distance)
    return {"move_x": move_x, "move_y": move_y, "shoot_x": 0, "shoot_y": 0, "bomb": False}


def _door_entry_nudge(observation: dict[str, Any], action: dict[str, Any]) -> dict[str, Any] | None:
    """Take a smaller diagonal step when a cardinal step skips a door's narrow trigger band."""
    if not observation["room"]["cleared"]:
        return None
    open_doors = {door["direction"] for door in observation["doors"] if door["open"]}
    player = observation["player"]
    x, y = player["x"], player["y"]
    width, height = observation["width"], observation["height"]
    center_x, center_y = width / 2, height / 2
    step = player["speed"] / observation["fps"]
    diagonal = step / math.sqrt(2)
    radius = player["radius"]
    move = (action["move_x"], action["move_y"])
    if (
        move == (1, 0)
        and "east" in open_doors
        and abs(y - center_y) < 28
        and x < width - 46 <= x + diagonal <= width - 32 - radius < x + step
    ):
        return {**action, "move_y": -1 if y >= center_y else 1}
    if (
        move == (-1, 0)
        and "west" in open_doors
        and abs(y - center_y) < 28
        and x > 46 >= x - diagonal >= 32 + radius > x - step
    ):
        return {**action, "move_y": -1 if y >= center_y else 1}
    if (
        move == (0, -1)
        and "north" in open_doors
        and abs(x - center_x) < 28
        and y > 54 >= y - diagonal >= 40 + radius > y - step
    ):
        return {**action, "move_x": -1 if x >= center_x else 1}
    if (
        move == (0, 1)
        and "south" in open_doors
        and abs(x - center_x) < 28
        and y < height - 54 <= y + diagonal <= height - 40 - radius < y + step
    ):
        return {**action, "move_x": -1 if x >= center_x else 1}
    return None


def _follow_model_door(observation: dict[str, Any], selected: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Execute a model-selected door target with deterministic short movement."""
    direction = DOOR_DIRECTIONS.get((selected["move_x"], selected["move_y"]))
    door = next((entry for entry in observation["doors"] if entry["direction"] == direction and entry["open"]), None)
    action = {**selected, "move_x": 0, "move_y": 0}
    if door is None:
        return selected.copy(), "model_direct_no_door_target"
    player = observation["player"]
    if direction in ("east", "west"):
        if abs(player["y"] - door["y"]) >= 20:
            action["move_y"] = 1 if player["y"] < door["y"] else -1
        else:
            action["move_x"] = 1 if direction == "east" else -1
    elif abs(player["x"] - door["x"]) >= 20:
        action["move_x"] = 1 if player["x"] < door["x"] else -1
    else:
        action["move_y"] = 1 if direction == "south" else -1
    nudge = _door_entry_nudge(observation, action)
    action = nudge or action
    entering = (
        (
            direction == "north"
            and action["move_y"] < 0
            and player["y"] <= door["y"] + 8
            and abs(player["x"] - door["x"]) < 28
        )
        or (
            direction == "south"
            and action["move_y"] > 0
            and player["y"] >= door["y"] - 8
            and abs(player["x"] - door["x"]) < 28
        )
        or (
            direction == "west"
            and action["move_x"] < 0
            and player["x"] <= door["x"] + 8
            and abs(player["y"] - door["y"]) < 28
        )
        or (
            direction == "east"
            and action["move_x"] > 0
            and player["x"] >= door["x"] - 8
            and abs(player["y"] - door["y"]) < 28
        )
    )
    if entering:
        return action, "model_selected_door_skill"
    if not move_changes_position(observation, (action["move_x"], action["move_y"])):
        offset = (door["y"] - player["y"]) if action["move_x"] else (door["x"] - player["x"])
        preferred = 1 if offset >= 0 else -1
        for sign in (preferred, -preferred):
            sideways = (0, sign) if action["move_x"] else (sign, 0)
            if move_changes_position(observation, sideways):
                return {**action, "move_x": sideways[0], "move_y": sideways[1]}, "model_selected_door_detour"
    return action, "model_selected_door_skill"


class AgentController:
    def __init__(self) -> None:
        self.skipped_room: str | None = None

    def apply(self, observation: dict[str, Any], selected: dict[str, Any]) -> tuple[dict[str, Any], str]:
        if observation["room"]["enemies"] or not observation["room"]["cleared"]:
            return selected.copy(), "model_direct_combat"
        room = observation["room"]
        if self.skipped_room != room.get("id"):
            self.skipped_room = None
        if self.skipped_room is None:
            loot = _collect_loot(observation)
            if loot is not None:
                if not _risks_other_exit(observation, selected, loot):
                    return loot, "post_clear_pickup"
                # Finish the selected route instead of oscillating back toward unsafe loot.
                self.skipped_room = room["id"]
        return _follow_model_door(observation, selected)
