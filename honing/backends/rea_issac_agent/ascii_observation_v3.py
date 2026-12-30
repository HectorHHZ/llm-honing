"""Add static shot lanes and short-horizon bullet warnings to REA-Issac ASCII input."""

from __future__ import annotations

import json
import math
from typing import Any

from honing.backends.rea_issac.catalog import DIRECTIONS
from honing.backends.rea_issac_agent.ascii_observation_v2 import render_ascii_v2_request
from integrations.rea_issac.engine import overlaps, segment_hits

ASCII_OBSERVATION_V3 = "ascii-v3"
SHOT_LIFE_TICKS = 60
SHOT_RADIUS = 3.7
THREAT_HORIZON_TICKS = 12


def _blocked(observation: dict[str, Any], x: float, y: float, radius: float) -> bool:
    return (
        x < 32 + radius
        or x > observation["width"] - 32 - radius
        or y < 40 + radius
        or y > observation["height"] - 40 - radius
        or any(overlaps(x, y, radius, rock) for rock in observation["room"]["rocks"])
    )


def direct_shot_lanes(observation: dict[str, Any]) -> list[dict[str, Any]]:
    """Find the first stationary enemy a hypothetical shot can reach in each direction."""
    player = observation["player"]
    enemies = [enemy for enemy in observation["room"]["enemies"] if enemy["health"] > 0]
    lanes = []
    for direction, (vx, vy) in DIRECTIONS.items():
        if direction == "NONE":
            continue
        norm = math.hypot(vx, vy)
        ux, uy = vx / norm, vy / norm
        x = player["x"] + ux * (player["radius"] + 5)
        y = player["y"] + uy * (player["radius"] + 5)
        for _ in range(SHOT_LIFE_TICKS - 1):
            nx = x + ux * player["shot_speed"] / observation["fps"]
            ny = y + uy * player["shot_speed"] / observation["fps"]
            if _blocked(observation, nx, ny, SHOT_RADIUS):
                break
            hit = next(
                (enemy for enemy in enemies if segment_hits(x, y, nx, ny, enemy, enemy["radius"] + SHOT_RADIUS)),
                None,
            )
            if hit is not None:
                lanes.append(
                    {
                        "shoot": direction,
                        "enemy": hit["id"],
                        "kind": hit["kind"],
                        "dx": round(hit["x"] - player["x"], 1),
                        "dy": round(hit["y"] - player["y"], 1),
                    }
                )
                break
            x, y = nx, ny
    return lanes


def incoming_bullets_if_still(observation: dict[str, Any]) -> list[dict[str, Any]]:
    """Find existing hostile shots that intersect a stationary player soon."""
    player = observation["player"]
    threats = []
    for bullet in observation["bullets"]:
        if not bullet["hostile"]:
            continue
        x, y = bullet["x"], bullet["y"]
        for tick in range(1, min(THREAT_HORIZON_TICKS, bullet["life"] - 1) + 1):
            nx = x + bullet["vx"] / observation["fps"]
            ny = y + bullet["vy"] / observation["fps"]
            if _blocked(observation, nx, ny, bullet["radius"]):
                break
            if segment_hits(x, y, nx, ny, player, player["radius"] + bullet["radius"]):
                angle = math.atan2(bullet["y"] - player["y"], bullet["x"] - player["x"])
                octant = round(angle / (math.pi / 4)) % 8
                from_direction = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")[octant]
                threats.append({"from": from_direction, "hit_in_ticks": tick})
                break
            x, y = nx, ny
    return sorted(threats, key=lambda item: item["hit_in_ticks"])


def render_ascii_v3_request(
    model_request: dict[str, Any], observation: dict[str, Any], previous: dict[str, Any] | None
) -> dict[str, Any]:
    request = render_ascii_v2_request(model_request, observation, previous)
    lines = request["parts"]["essential"][0].splitlines()
    lanes = direct_shot_lanes(observation)
    previous_observation = (
        previous.get("observation") if previous and previous["room"] == observation["room"]["id"] else None
    )
    old_lanes = direct_shot_lanes(previous_observation) if previous_observation is not None else None
    prior = {(lane["shoot"], lane["enemy"]) for lane in old_lanes} if old_lanes is not None else None
    new_lanes = [lane for lane in lanes if prior is not None and (lane["shoot"], lane["enemy"]) not in prior]
    enemy_index = next(i for i, line in enumerate(lines) if line.startswith("Enemies relative to player"))
    lines[enemy_index + 1 : enemy_index + 1] = [
        "Direct shot lanes now (stationary enemies; existing rocks/walls): "
        + json.dumps(lanes, separators=(",", ":")),
        "New direct shot lanes since previous decision: "
        + (json.dumps(new_lanes, separators=(",", ":")) if prior is not None else "unavailable"),
    ]
    bullet_index = next(i for i, line in enumerate(lines) if line.startswith("Hostile bullets relative to player"))
    lines.insert(
        bullet_index + 1,
        "Existing hostile bullets that intersect you if you stay still for 12 ticks (0.4 seconds): "
        + json.dumps(incoming_bullets_if_still(observation), separators=(",", ":")),
    )
    request["parts"]["essential"] = ["\n".join(lines)]
    return request
