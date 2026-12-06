"""Show enemy spacing and its observed trend alongside the three ASCII maps."""

from __future__ import annotations

import json
import math
from typing import Any

from honing.backends.rea_issac_agent.ascii_observation_v4 import render_ascii_v4_request

ASCII_OBSERVATION_V5 = "ascii-v5"


def nearest_enemy_spacing(observation: dict[str, Any], previous: dict[str, Any] | None) -> dict[str, Any] | None:
    """Describe the nearest enemy using only current and previous public observations."""
    player = observation["player"]
    enemies = observation["room"]["enemies"]
    if not enemies:
        return None

    def gap(enemy: dict[str, Any], observed_player: dict[str, Any]) -> float:
        return (
            math.hypot(enemy["x"] - observed_player["x"], enemy["y"] - observed_player["y"])
            - enemy["radius"]
            - observed_player["radius"]
        )

    enemy = min(enemies, key=lambda item: gap(item, player))
    surface_gap = gap(enemy, player)
    spacing: dict[str, Any] = {
        "id": enemy["id"],
        "kind": enemy["kind"],
        "surface_gap_px": round(surface_gap, 1),
        "gap_change_px_per_second": None,
        "time_to_contact_seconds_if_trend_holds": None,
    }
    if previous is None or previous["room"] != observation["room"]["id"]:
        return spacing
    prior = previous["observation"]
    prior_enemy = next((item for item in prior["room"]["enemies"] if item["id"] == enemy["id"]), None)
    elapsed_ticks = observation["tick"] - prior["tick"]
    if prior_enemy is None or elapsed_ticks <= 0:
        return spacing
    change_per_second = (surface_gap - gap(prior_enemy, prior["player"])) * observation["fps"] / elapsed_ticks
    spacing["gap_change_px_per_second"] = round(change_per_second, 1)
    if surface_gap <= 0:
        spacing["time_to_contact_seconds_if_trend_holds"] = 0.0
    elif change_per_second < 0:
        spacing["time_to_contact_seconds_if_trend_holds"] = round(surface_gap / -change_per_second, 2)
    return spacing


def render_ascii_v5_request(
    model_request: dict[str, Any], observation: dict[str, Any], previous: dict[str, Any] | None
) -> dict[str, Any]:
    request = render_ascii_v4_request(model_request, observation, previous)
    lines = request["parts"]["essential"][0].splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith("Enemies relative to player"))
    lines.insert(
        index + 1,
        "Nearest enemy spacing (surface gap; negative means overlap; trend is observed, not a prediction): "
        + json.dumps(nearest_enemy_spacing(observation, previous), separators=(",", ":")),
    )
    request["parts"]["essential"] = ["\n".join(lines)]
    return request
