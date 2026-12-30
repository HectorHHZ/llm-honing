"""The Warden movement menu uses only visible geometry, enemies and existing bullets."""

from __future__ import annotations

import math
from typing import Any

from honing.backends.rea_issac.catalog import DIRECTIONS
from honing.backends.rea_issac_agent.ascii_observation_v2 import first_tick_displacement
from honing.backends.rea_issac_agent.ascii_observation_v3 import _blocked, direct_shot_lanes
from integrations.rea_issac.engine import segment_hits

Plan = tuple[str, str, str]
INSTRUCTIONS = (
    "Choose the movement plan whose first 3 ticks give the best combat position. "
    "The remaining ticks preview where that plan could lead. Preserve health while defeating Warden. "
    "Avoid overlap and maintain at least 35 px of body-to-body gap when possible. "
    "If closer, favor increasing the gap. Preserve a usable shot lane and keep attacking while moving. "
    "Leave the wall when it improves your combat position; lateral movement can create space before "
    "turning inward. Negative gap means overlap. Previews hold Warden stationary and do not predict "
    "new shots. Shooting and bombs are separate choices."
    " Preview distances are in pixels. The minimum is across the entire path after movement starts. "
    "An existing bullet intersection is projected from its current position and velocity."
)


def _walls(observation: dict[str, Any]) -> dict[str, float]:
    player = observation["player"]
    radius = player["radius"]
    return {
        "N": player["y"] - 40 - radius,
        "E": observation["width"] - 32 - radius - player["x"],
        "S": observation["height"] - 40 - radius - player["y"],
        "W": player["x"] - 32 - radius,
    }


def movement_plans(observation: dict[str, Any]) -> dict[str, Plan]:
    """Use the nearest wall to name paths. Every first direction stays selectable."""
    walls = _walls(observation)
    nearest = min(walls, key=walls.__getitem__)
    inward = {"N": "S", "E": "W", "S": "N", "W": "E"}[nearest]
    along_a, along_b = ("W", "E") if nearest in ("N", "S") else ("N", "S")
    plans = {
        name: (direction, direction, direction)
        for name, direction in (("hold", "NONE"), ("inward", inward), ("along_a", along_a), ("along_b", along_b))
    }
    for suffix, along in (("a", along_a), ("b", along_b)):
        plans[f"along_{suffix}_then_in"] = (along, along, inward)
        dx, dy = DIRECTIONS[along]
        ix, iy = DIRECTIONS[inward]
        diagonal = next(name for name, vector in DIRECTIONS.items() if vector == (dx + ix, dy + iy))
        plans[f"diagonal_{suffix}"] = (diagonal, diagonal, diagonal)
    offered = {moves[0] for moves in plans.values()}
    for name in DIRECTIONS:
        if name not in offered:
            plans["toward_" + name] = (name, name, name)
    return plans


def _advance_bullets(state: dict[str, Any], tick: int) -> bool:
    player = state["player"]
    survivors = []
    contact = False
    for bullet in state["bullets"]:
        x, y = bullet["x"], bullet["y"]
        nx, ny = x + bullet["vx"] / state["fps"], y + bullet["vy"] / state["fps"]
        if tick >= bullet["life"] or _blocked(state, nx, ny, bullet["radius"]):
            continue
        if segment_hits(x, y, nx, ny, player, player["radius"] + bullet["radius"]):
            contact = True
            continue
        bullet["x"], bullet["y"] = nx, ny
        survivors.append(bullet)
    state["bullets"] = survivors
    return contact


def _preview(observation: dict[str, Any], moves: Plan) -> tuple[str, str, str, bool]:
    """Describe one path and return its straight-line table entry and first displacement."""
    player = observation["player"].copy()
    bullets = [b.copy() for b in observation["bullets"] if b["hostile"]]
    state: dict[str, Any] = {**observation, "player": player, "bullets": bullets}
    boss = next(enemy for enemy in state["room"]["enemies"] if enemy["kind"] == "boss")

    def gap() -> float:
        return math.hypot(boss["x"] - player["x"], boss["y"] - player["y"]) - boss["radius"] - player["radius"]

    x, y = player["x"], player["y"]
    start_gap = gap()
    minimum = math.inf
    first_hit = None
    steps = []
    for tick in range(1, 10):
        dx, dy = first_tick_displacement(state, DIRECTIONS[moves[(tick - 1) // 3]])
        player["x"] += dx
        player["y"] += dy
        minimum = min(minimum, gap())
        if first_hit is None and _advance_bullets(state, tick):
            first_hit = tick
        if tick % 3 == 0:
            lanes = "/".join(lane["shoot"] for lane in direct_shot_lanes(state) if lane["kind"] == "boss") or "none"
            steps.append((gap(), min(_walls(state).values()), player["x"] - x, player["y"] - y, lanes))
    lines = [
        f"t{i * 3} gap {distance:.1f}, wall {wall:.1f}, dx {dx:.1f}, dy {dy:.1f}, shot lanes {lanes}"
        for i, (distance, wall, dx, dy, lanes) in enumerate(steps, 1)
    ]
    description = (
        f"Start gap {start_gap:.1f}; "
        + "; ".join(lines)
        + f"; minimum gap {minimum:.1f}; existing bullet intersects at tick {first_hit or 'none'}."
    )
    distance, _, dx, dy, lanes = steps[0]
    row = f"{moves[0]} | {first_hit or 'none'} | {distance:.1f} | {lanes}"
    blocked = moves[0] != "NONE" and round(dx, 1) == round(dy, 1) == 0
    kind = "stationary" if moves[0] == "NONE" else "blocked" if blocked else "moving"
    return description, row, f"First 3 ticks: {kind}, dx {dx:.1f}, dy {dy:.1f}. ", blocked


def offer_tactics(request: dict[str, Any], observation: dict[str, Any]) -> dict[str, Plan]:
    """Replace the movement question alone. Only the selected first segment will execute."""
    plans = movement_plans(observation)
    previews = {name: _preview(observation, moves) for name, moves in plans.items()}
    show_displacement = any(preview[3] for preview in previews.values())
    table = [
        "First move | existing bullet contact tick on straight path (through 9) | gap px after 3 | shot lanes after 3"
    ]
    criteria = {}
    for name, moves in plans.items():
        description, row, displacement, _ = previews[name]
        if moves[0] == moves[2]:
            table.append(row)
        criteria[name] = (
            f"Move {moves[0]}, then {moves[1]}, then {moves[2]} for 3 ticks each. "
            + (displacement if show_displacement else "")
            + description
        )
    lines = request["parts"]["essential"][0].splitlines()
    lines[1] = (
        "Choose a movement plan, shooting direction and bomb input. "
        "The controller executes your first 3 ticks of input unchanged, then asks again."
    )
    request["parts"]["essential"] = ["\n".join(lines)]
    request["questions"] = {
        "tactic": {"type": "choice", "instructions": "\n".join([*table, INSTRUCTIONS]), "criteria": criteria},
        "shoot": request["questions"]["shoot"],
        "bomb": request["questions"]["bomb"],
    }
    return plans
