"""Repeat the 20 matched validation episodes for each current policy and each temporary probe."""

from __future__ import annotations

from statistics import mean

from ..benchmark import GAMES, Record, indexed, require
from ..replay import engine, policy, scenario
from .pipeline import TOOLS, load


def parameters(profile: str, tool: str, bank: Record, plan: Record, current: list[float]) -> Record:
    edit = 0
    table = current
    if tool == "GEPA":
        style = ("risk_first", "safety").index(bank[tool]["edit"]) + 1
        table = current[420 * style :]
    elif tool == "Meta":
        edit = ("path", "aim", "danger").index(plan["meta"]) + 1
    elif tool != "current":
        table = plan["scores"][tool]
    return dict(scenario(profile, plan["seeds"], table, edit), log=False)


def validate() -> int:
    policies = indexed("policies.jsonl.gz", "key")
    plans = load("validation.json.gz")
    catalog = load("catalog.json")
    count = 0
    require(len(catalog) == 32 and plans.keys() == catalog.keys(), "Missing profile")
    for game in GAMES:
        with engine(game) as play:
            for profile, bank in catalog.items():
                if not profile.startswith(game + "-"):
                    continue
                current = policies[policy(profile)]["table"]
                for tool in ("current", *TOOLS):
                    result = play(parameters(profile, tool, bank, plans[profile], current))
                    wins = sum(r["win"] for r in result)
                    score = mean(round(r["score"], 7) for r in result)
                    expected = bank[tool]
                    require(
                        len(result) == expected["n"] == 20
                        and wins == expected["wins"]
                        and abs(round(score, 6) - expected["score"]) <= 1.01e-6,
                        f"Mismatch: {profile} {tool}",
                    )
                    count += len(result)
    return count
