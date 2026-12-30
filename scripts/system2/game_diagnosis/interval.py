"""Pair both diagnoses and both interventions when resampling a scenario."""

from __future__ import annotations

import random
from collections import defaultdict

from .benchmark import GAMES, Record, require
from .pipeline import success


def comparison(rows: list[Record], game: str, draws: int = 10000) -> Record:
    """Percentile interval for the change in the fraction of repaired decisions."""
    rng = random.Random(8472)
    groups = defaultdict(list)
    for r in rows:
        if r["label"] != "none" and game in ("both", r["game"]):
            groups[(r["game"], r["seed"])].append(int(success(r, "replay")) - int(success(r, "record")))
    require(bool(groups) and all(len(v) == 2 for v in groups.values()), "Expected paired interventions")
    strata = [[sum(groups[k]) for k in sorted(groups) if k[0] == g] for g in GAMES if game in ("both", g)]
    size = 2 * len(groups)
    counts = [d for pair in groups.values() for d in pair]
    deltas = sorted(sum(sum(rng.choices(v, k=len(v))) for v in strata) / size for _ in range(draws))
    return {
        "game": game,
        "seeds": len(groups),
        "gained": counts.count(1),
        "lost": counts.count(-1),
        "delta": sum(counts) / size,
        "lower": deltas[draws // 40],
        "upper": deltas[-1 - draws // 40],
    }
