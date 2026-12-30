"""Render the frozen public REA-Issac observation for a single decision model."""

from __future__ import annotations

import json
from typing import Any

from honing.backends.rea_issac.catalog import DIRECTIONS
from honing.backends.rea_issac_agent.geometry import move_changes_position

CELL = 20
GRID_WIDTH = 21
GRID_HEIGHT = 13
ASCII_OBSERVATION = "ascii-v1"
RAW_OBSERVATION = "raw-v1"
ENEMY_MARKS = {"chaser": "C", "spitter": "S", "fly": "F", "boss": "B"}
ROOM_MARKS = {"boss": "B", "treasure": "T", "shop": "$"}


def _floor_map(observation: dict[str, Any]) -> list[str]:
    rooms = {tuple(room["position"]): room for room in observation["map"]}
    current = tuple(observation["room"]["position"])
    xs = range(min(x for x, _ in rooms), max(x for x, _ in rooms) + 1)
    ys = range(min(y for _, y in rooms), max(y for _, y in rooms) + 1)
    lines = ["Floor map (north is up; only discovered rooms are shown):", "       " + "".join(f"{x:^5}" for x in xs)]
    for y in ys:
        marks = []
        for x in xs:
            room = rooms.get((x, y))
            if (x, y) == current:
                mark = "@"
            elif room is None:
                mark = " "
            elif not room["visited"]:
                mark = "?"
            else:
                mark = ROOM_MARKS.get(room["kind"], "c" if room["cleared"] else "u")
            marks.append(f"{mark:^5}")
        lines.append(f"y={y:<3} " + "".join(marks))
    lines.append("@=current, ?=known unvisited, c=cleared, u=uncleared, B=boss, T=treasure, $=shop; blank=unseen.")
    return lines


def _nearby_map(observation: dict[str, Any]) -> list[str]:
    player = observation["player"]
    px, py = player["x"], player["y"]
    center_x, center_y = GRID_WIDTH // 2, GRID_HEIGHT // 2
    grid = [[" " for _ in range(GRID_WIDTH)] for _ in range(GRID_HEIGHT)]
    for row in range(GRID_HEIGHT):
        for col in range(GRID_WIDTH):
            x, y = px + (col - center_x) * CELL, py + (row - center_y) * CELL
            if (
                x < 32 + player["radius"]
                or x > observation["width"] - 32 - player["radius"]
                or y < 40 + player["radius"]
                or y > observation["height"] - 40 - player["radius"]
                or any(rx <= x <= rx + rw and ry <= y <= ry + rh for rx, ry, rw, rh in observation["room"]["rocks"])
            ):
                grid[row][col] = "#"

    def mark(x: float, y: float, symbol: str) -> None:
        col = center_x + round((x - px) / CELL)
        row = center_y + round((y - py) / CELL)
        if 0 <= col < GRID_WIDTH and 0 <= row < GRID_HEIGHT:
            grid[row][col] = "X" if grid[row][col] not in (" ", "#", symbol) else symbol

    for bullet in observation["bullets"]:
        mark(bullet["x"], bullet["y"], "*" if bullet["hostile"] else ".")
    for bomb in observation["bombs"]:
        mark(bomb["x"], bomb["y"], "O")
    for enemy in observation["room"]["enemies"]:
        mark(enemy["x"], enemy["y"], ENEMY_MARKS.get(enemy["kind"], "E"))
    grid[center_y][center_x] = "P"
    return [
        f"Nearby room view (P=center, each cell about {CELL} pixels, north up):",
        "+" + "-" * GRID_WIDTH + "+",
        *("|" + "".join(row) + "|" for row in grid),
        "+" + "-" * GRID_WIDTH + "+",
        "P=player, C=chaser, S=spitter, F=fly, B=boss, *=hostile bullet, .=your shot, "
        "O=bomb, #=wall/rock, X=overlap.",
    ]


def render_ascii_request(
    model_request: dict[str, Any], observation: dict[str, Any], previous: dict[str, Any] | None
) -> dict[str, Any]:
    """Change only model-visible text; keep every offered action and its order."""
    request = json.loads(json.dumps(model_request))
    player = observation["player"]
    room = observation["room"]
    tick = observation["tick"]
    lines = [
        "Play REA-Issac. Defeat the Warden before the tick limit.",
        "Choose movement, shooting, and bomb input for the next 3 ticks (0.1 seconds); "
        "the controller executes your combat choices unchanged.",
        "Coordinates: x grows east, y grows south. Movement and shooting are independent.",
        *_floor_map(observation),
        f"Current room: {room['id']} ({room['kind']}), cleared={room['cleared']}; "
        f"tick={tick}/{observation['max_ticks']}.",
        "Doors: "
        + json.dumps(
            [
                {
                    "direction": door["direction"],
                    "destination": door["destination"],
                    "open": door["open"],
                    "visited": door["visited"],
                    "style": door["style"],
                }
                for door in observation["doors"]
            ],
            separators=(",", ":"),
        ),
        *_nearby_map(observation),
        f"Player: x={player['x']:.1f}, y={player['y']:.1f}, health={player['health']}, "
        f"bombs={player['bombs']}, speed={player['speed']} pixels/second.",
        "Enemies relative to player (dx east, dy south): "
        + json.dumps(
            [
                {
                    "kind": enemy["kind"],
                    "dx": round(enemy["x"] - player["x"], 1),
                    "dy": round(enemy["y"] - player["y"], 1),
                    "health": enemy["health"],
                }
                for enemy in room["enemies"]
            ],
            separators=(",", ":"),
        ),
        "Hostile bullets relative to player (velocity in pixels/second): "
        + json.dumps(
            [
                {
                    "dx": round(bullet["x"] - player["x"], 1),
                    "dy": round(bullet["y"] - player["y"], 1),
                    "vx": round(bullet["vx"], 1),
                    "vy": round(bullet["vy"], 1),
                }
                for bullet in observation["bullets"]
                if bullet["hostile"]
            ],
            separators=(",", ":"),
        ),
        "Bombs on floor (relative dx, dy, ticks until explosion): "
        + json.dumps(
            [
                [round(bomb["x"] - player["x"], 1), round(bomb["y"] - player["y"], 1), bomb["explode_at"] - tick]
                for bomb in observation["bombs"]
            ],
            separators=(",", ":"),
        ),
        "First-tick movement feasibility (all options remain yours to choose): "
        + json.dumps(
            {
                name: move_changes_position(observation, vector)
                for name, vector in DIRECTIONS.items()
                if name != "NONE"
            },
            separators=(",", ":"),
        ),
        "Bombs trigger only on a NO-to-YES transition and require a bomb in inventory.",
    ]
    if previous is not None and previous["room"] == room["id"]:
        lines.append(
            "Previous executed action and observed displacement: "
            + json.dumps(
                {
                    "action": previous["action"],
                    "dx": round(player["x"] - previous["x"], 1),
                    "dy": round(player["y"] - previous["y"], 1),
                    "elapsed_ticks": tick - previous["tick"],
                },
                separators=(",", ":"),
            )
        )
    else:
        lines.append("Previous action feedback: unavailable in this room.")
    request["parts"]["essential"] = ["\n".join(lines)]
    return request
