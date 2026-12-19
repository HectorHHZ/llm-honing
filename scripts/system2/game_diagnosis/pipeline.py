"""Route validation evidence to the judge and score the two decisions separately."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterator
from pathlib import Path

from .benchmark import (
    DATA,
    GAMES,
    MODES,
    PROBES,
    SIDES,
    H,
    Record,
    W,
    dataset,
    escalate,
    indexed,
    prompt,
    records,
    require,
    view,
)
from .replay import check_gate

RULES = ("NoRepair", "FixedH", "FixedW", "Gain2", "MaxGain", "DirectH")


def rule(mode: str, v: Record, plan: Record, row: int) -> str:
    if mode == "DirectH":
        return "weights" if escalate(v) else "harness"
    if mode in ("Gain2", "MaxGain"):

        def best(options: tuple[str, ...]) -> tuple[int, float]:
            return max((v[k]["wins"], v[k]["score"]) for k in options)

        h, w = (best(H), best(W)) if mode == "MaxGain" else (best((plan["H"],)), best((plan["W"],)))
        if h == w:
            return random.Random(54872 + row).choice(SIDES)
        return "harness" if h > w else "weights"
    return {"NoRepair": "current", "FixedH": "harness", "FixedW": "weights"}[mode]


def predictions(path: Path) -> dict[int, Record]:
    rows = records(path)
    result = {row["batch"]: row["answer"] for row in rows}
    require(len(rows) == 96 and set(result) == set(range(96)), "Expected exactly one answer for each of 96 batches")
    require(all(set(x) == set(GAMES) for x in result.values()), "Missing game")
    return result


def validate_profiles(profiles: Record, index: list[Record]) -> None:
    require(set(profiles) == {item["profile"] for item in index}, "Missing profiles")
    splits = indexed("seeds.jsonl", "block")
    seen = {item["seed"] for item in index}
    for block in splits.values():
        for key, size in (("train", 10), ("val", 20), ("fit", 20), ("gate", 24), ("test", 48)):
            seeds = set(block[key])
            require(len(seeds) == len(block[key]) == size and not seeds & seen, "Repeated or missing seed")
            seen.update(seeds)
    for profile in profiles.values():
        for m in ("current", *PROBES):
            evidence = profile["validation"][m]
            require(evidence["n"] == 20 and 0 <= evidence["wins"] <= 20, "Invalid validation results")
            require(len(profile["gate"][m]) == len(profile["gate_score"][m]) == 24, "Missing selection results")
        for side in ("current", *SIDES):
            test = profile["test"][side]
            require(len(test) == 48 and set(test) <= {0, 1}, "Invalid test results")
        check_gate(profile)


class Benchmark:
    """One candidate bank, the paired trajectories and their frozen judge responses."""

    def __init__(self, backend: str):
        self.rows = dataset()
        self.index = records(DATA / "index.jsonl")
        self.profiles = indexed(f"{backend}-profiles.jsonl", "profile")
        validate_profiles(self.profiles, self.index)
        self.batches = records(DATA / f"{backend}-votes.jsonl")
        require([r["batch"] for r in self.batches] == list(range(96)), "Incomplete batches")
        ids = [i for batch in self.batches for i in batch["rows"].values()]
        require(sorted(ids) == list(range(192)), "Missing or repeated row")
        self.views = [view(r["trajectory"]) for r in self.rows]

    def profile(self, i: int) -> Record:
        return self.profiles[self.index[i]["profile"]]

    def requests(self, mode: str, plans: dict[int, Record] | None = None) -> Iterator[Record]:
        """Send only prompt and schema to a model. Keep batch numbers for joining answers locally."""
        schema = "plan" if mode == "plan" else "diagnose"

        shape = json.loads((DATA / f"{schema}.json").read_text(encoding="utf8"))
        for b in self.batches:
            n = b["batch"]
            views = {g: self.views[i] for g, i in b["rows"].items()}
            validation = {g: self.profile(i)["validation"] for g, i in b["rows"].items()}
            plan = b["votes"]["plan"] if plans is None else plans[n]
            text = prompt(mode, views, validation, plan)
            if plans is None:
                require(hashlib.sha256(text.encode()).hexdigest() == b["hashes"][mode], f"Prompt mismatch {n} {mode}")
            yield {"batch": n, "prompt": text, "schema": shape}

    def decisions(self, mode: str, answers: dict[int, Record] | None = None) -> Iterator[Record]:
        for b in self.batches:
            for game, i in b["rows"].items():
                policy = self.profile(i)
                v = policy["validation"]
                if mode in RULES:
                    cause = None
                    choice = rule(mode, v, b["votes"]["plan"][game], i)
                else:
                    result = (b["votes"][mode] if answers is None else answers[b["batch"]])[game]
                    cause, choice = result["cause"], result["repair"]
                    require(cause in SIDES and choice in SIDES, "Unknown diagnosis or repair")
                test = policy["test"]
                base = sum(test["current"])
                wins = sum(test[choice])
                gain = sum(a < b for a, b in zip(test["current"], test[choice], strict=True))
                label = self.rows[i]["label"]
                yield {
                    "row": i + 1,
                    "game": game,
                    "profile": policy["profile"],
                    "method": mode,
                    "label": label,
                    "cause": cause,
                    "repair": choice,
                    "selected": policy["locked"].get(choice, "current"),
                    "correct": None if cause is None else int(cause == label),
                    "base": base,
                    "wins": wins,
                    "added": gain,
                    "lost": base + gain - wins,
                    "success": int(wins - base >= 5),
                    "regressed": int(wins < base),
                    "escalated": mode == "Adaptive" and escalate(v),
                }

    def summary(self) -> Iterator[Record]:
        for mode in (*MODES, *RULES):
            rows = list(self.decisions(mode))
            for g in ("both", *GAMES):
                yield aggregate([r for r in rows if g == "both" or r["game"] == g], g)


def aggregate(rows: list[Record], game: str) -> Record:
    def total(key: str) -> int:
        return sum(r[key] for r in rows)

    cases = len(rows)
    n = 48 * cases
    method = rows[0]["method"]
    return {
        "game": game,
        "method": method,
        "cases": cases,
        "correct": total("correct") if method in MODES else None,
        "wins": total("wins"),
        "tests": n,
        "win_pct": round(100 * total("wins") / n, 3),
        "gain_pp": round(100 * (total("wins") - total("base")) / n, 3),
        "success": total("success"),
        "regressed": total("regressed"),
        "escalated_profiles": len({r["profile"] for r in rows if r["escalated"]}),
    }
