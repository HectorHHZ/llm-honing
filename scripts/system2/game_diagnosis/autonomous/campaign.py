"""Replay the four-round study. Only the scorer reads held-out rewards."""

from __future__ import annotations

import gzip
import json
import math
from collections.abc import Sequence
from pathlib import Path

from ..benchmark import Record, require
from .pipeline import METHODS

PRIORITY = ("WSP", "SFT", "GRPO")
POLICIES = (
    "Diagnosed",
    "Alternating",
    "Prompt",
    "ScoreOnly",
    "Weights",
    "Threshold",
    "AltThreshold",
    "SFT",
    "WSP",
    "GRPO",
)
ONCE = ("OneShot", "Pooled")
BANK_FLOPS = 22_687_360
ARMS = ("Frozen", *PRIORITY, "Meta")


def menu(method: str, used: Sequence[str]) -> list[str]:
    """Expose the next weight probe. Harness probes remain independent."""
    allowed = METHODS[method]
    choices = [p for p in ("GEPA", "Meta") if p in allowed and p not in used]
    return choices + [p for p in PRIORITY if p in allowed and p not in used][:1]


def select(policy: str, round_no: int, probes: Record, training: Sequence[int], component: str | None = None) -> str:
    require(policy in POLICIES and 1 <= round_no <= 4, "Invalid schedule")
    if policy in PRIORITY:
        return policy
    if policy == "ScoreOnly":
        return max((*PRIORITY, "Meta"), key=lambda m: (probes[m]["count"], probes[m]["score"]))
    if policy in ("Alternating", "AltThreshold"):
        component = "harness" if round_no % 2 else "weights"
    elif policy == "Weights":
        component = "weights"
    require(component in ("harness", "weights"), "Missing component")
    if component == "harness":
        return "Meta"
    if policy in ("Threshold", "AltThreshold"):
        return "GRPO" if sum(training) / len(training) >= 0.2 else "SFT"
    for metric in ("count", "score"):
        for method in PRIORITY:
            if probes[method][metric] > probes["Frozen"][metric]:
                return method
    return "WSP"


def binary(values: list[int], n: int) -> int:
    require(len(values) == n and all(type(x) is int and x in (0, 1) for x in values), "Invalid outcomes")
    return sum(values)


def validate(bank: Record) -> None:
    arms = bank["arms"]
    require(set(arms) == set(ARMS) and arms["Frozen"]["node"] == bank["parent"], "Wrong candidates")
    binary(bank["training"], 6)
    for value in arms.values():
        binary(value["gate"], 12)
        binary(value["probe"], 12)
        require(math.isfinite(value["score"]) and 0 <= value["score"] <= 1, "Invalid return")
    require([arms[m]["flops"] for m in ARMS] == [0, 901120, 14421120, 7365120, 0], "Unequal budget")


def releases(profile: Record) -> dict[str, list[str]]:
    nodes = {m: [profile["root"]] for m in (*POLICIES, *ONCE)}
    for index, stage in enumerate(profile["stages"], 1):
        for policy in POLICIES:
            parent = nodes[policy][-1]
            bank = stage["banks"][parent]
            require(bank["parent"] == parent, "Stale parent")
            validate(bank)
            arms = bank["arms"]
            probes = {k: {"count": sum(v["probe"]), "score": v["score"]} for k, v in arms.items()}
            component = None
            if policy in ("Diagnosed", "Threshold", "Prompt"):
                component = bank["Pure" if policy == "Prompt" else "Full"]
            choice = select(policy, index, probes, bank["training"], component)
            proposed = arms[choice]
            accepted = sum(proposed["gate"]) > sum(arms["Frozen"]["gate"])
            nodes[policy].append(proposed["node"] if accepted else parent)
        for policy in ONCE:
            single = stage[policy]
            require(single["parent"] == profile["root"], "Single fit must restart")
            require(abs(single["flops"] - index * BANK_FLOPS) <= 352800, "Single fit exceeds tolerance")
            nodes[policy].append(single["node"])
    return nodes


def score(profile: Record) -> dict[str, list[int]]:
    require(len(profile["stages"]) == 4, "Expected four rounds")
    seen = set(profile["seeds"])
    require(len(seen) == len(profile["seeds"]) == 24, "Invalid test set")
    for stage in profile["stages"]:
        for key, n in (("train", 6), ("probe", 12), ("gate", 12)):
            ids = set(stage[key])
            require(len(ids) == len(stage[key]) == n and ids.isdisjoint(seen), "Overlapping seeds")
            seen.update(ids)
    paths = releases(profile)
    return {m: [binary(profile["tests"][node], 24) for node in path] for m, path in paths.items()}


def replay(file: Path) -> Record:
    """Sum wins for each round, including the common starting policy."""
    with gzip.open(file, "rt", encoding="utf-8") as f:
        records = json.load(f)
    names = {v["profile"] for v in records}
    require(len(names) == len(records) > 0, "Empty or duplicate profile")
    curves = [score(p) for p in records]
    return {
        "episodes_per_round": len(records) * 24,
        "bank_flops": BANK_FLOPS,
        "wins": {m: [sum(x[m][i] for x in curves) for i in range(5)] for m in (*POLICIES, *ONCE)},
    }
