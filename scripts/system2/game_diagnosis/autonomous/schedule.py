"""Choose one training method after diagnosis and validate a candidate on paired seeds."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from ..benchmark import SIDES, Record, require
from .audit import rows, verify
from .pipeline import METHODS, load

Scores = Mapping[str, int]


@dataclass(frozen=True)
class Release:
    harness: str
    weights: str


@dataclass(frozen=True)
class Choice:
    method: str
    candidate: Release
    accepted: bool
    release: Release
    gain: float


def select(component: str, training: Sequence[int], share: float = 0.2) -> str:
    require(component in SIDES and 0 <= share <= 1, "Invalid component or threshold")
    require(bool(training) and all(x in (0, 1) for x in training), "Expected binary training outcomes")
    if component == "harness":
        return "Meta"
    return "GRPO" if sum(training) / len(training) >= share else "Distill"


def gain(before: Scores, after: Scores) -> Fraction:
    require(bool(before) and before.keys() == after.keys(), "Expected matched seeds")
    require(all(x in (0, 1) for r in (before, after) for x in r.values()), "Expected binary rewards")
    return Fraction(sum(after.values()) - sum(before.values()), len(before))


def step(
    current: Release,
    component: str,
    training: Sequence[int],
    propose: Callable[[Release, str], Release],
    evaluate: Callable[[Release], Scores],
    *,
    share: float = 0.2,
    delta: float = 0,
) -> Choice:
    """Run the selected method once. Only the gate determines which release survives."""
    require(0 <= delta <= 1, "Invalid validation margin")
    method = select(component, training, share)
    candidate = propose(current, method)
    if component == "harness":
        require(candidate.weights == current.weights, "Harness proposal changed weights")
    else:
        require(candidate.harness == current.harness, "Weight proposal changed harness")
    change = gain(evaluate(current), evaluate(candidate))
    accepted = change > Fraction(str(delta))
    return Choice(method, candidate, accepted, candidate if accepted else current, float(change))


def replay(component: str, data: Record) -> Record:
    """Read held-out outcomes only after the method and release are fixed."""
    train, probe = data["train"], data["probe"]
    require(len(train) == len(data["training"]) == 10 and len(probe) == 20, "Incomplete calibration")
    folds = [train, probe, list(data["gate"]["current"]), list(data["test"]["current"])]
    require(len(folds[2]) == len(folds[3]) == 20 and len({int(s) for f in folds for s in f}) == 70, "Invalid splits")

    def propose(current: Release, method: str) -> Release:
        if method == "Meta":
            return Release(method, current.weights)
        return Release(current.harness, method)

    def key(release: Release) -> str:
        return release.weights if release.weights != "current" else release.harness

    chosen = step(
        Release("current", "current"), component, data["training"], propose, lambda release: data["gate"][key(release)]
    )
    before = data["test"]["current"]
    deployed = data["test"][key(chosen.release)]
    change = gain(before, deployed)
    return {
        "method": chosen.method,
        "accepted": chosen.accepted,
        "gate_gain": chosen.gain,
        "deployed": key(chosen.release),
        "before": sum(before.values()),
        "after": sum(deployed.values()),
        "improved": change > 0,
        "regressed": change < 0,
        "n": len(before),
    }


def summarize(decisions: list[Record], policies: Record) -> list[Record]:
    groups: dict[tuple[str, str], Counter] = {}
    for d in decisions:
        outcome = replay(d["pred"], policies[d["profile"]])
        for game in (d["game"], "all"):
            counts = groups.setdefault((game, d["method"]), Counter())
            counts.update({k: int(outcome[k]) for k in ("accepted", "improved", "regressed", "before", "after", "n")})
            counts[outcome["method"]] += 1
            counts["episodes"] += 1
    return [
        {"game": game, "diagnosis": method, **c, "gain_pp": round(100 * (c["after"] - c["before"]) / c["n"], 3)}
        for (game, method), c in sorted(groups.items())
    ]


def study() -> list[Record]:
    verify()
    policies = load("scheduler.json.gz")
    decisions = rows("decisions.csv")
    require(len(policies) == 32 and {r["method"] for r in decisions} == set(METHODS), "Missing study data")
    return summarize(decisions, policies)
