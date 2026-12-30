"""Estimate uncertainty for paired differences in recovery and full-game wins."""

from __future__ import annotations

import argparse
import random
from collections import defaultdict

from .ablation import ROOT, compare
from .benchmark import GAMES, Record, encode, require


def interval(rows: list[Record], game: str, method: str, baseline: str, metric: str, draws: int = 10000) -> Record:
    """Resample the two faults together. Keep all reused scenarios within their block."""
    require(metric in {"local", "original", "new", "oracle"}, "Unknown endpoint")
    selected = [r for r in rows if game in ("both", r["game"]) and r["method"] in (method, baseline)]
    by_id = {(r["batch"], r["method"]): r for r in selected}
    require(len(by_id) == len(selected) > 0 and method != baseline, "Invalid comparison")
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for batch in {r["batch"] for r in selected}:
        require((batch, method) in by_id and (batch, baseline) in by_id, "Missing paired outcome")
        a, b = by_id[batch, method], by_id[batch, baseline]
        key = a["block"] if metric == "new" else str(a["seed"])
        groups[a["game"], key].append(a[metric] - b[metric])
    width, count = (12, 32) if metric == "new" else (2, 1)
    require(all(len(v) == width for v in groups.values()), "Incomplete resampling group")
    strata = [[sum(groups[k]) for k in sorted(groups) if k[0] == g] for g in GAMES if game in ("both", g)]
    rng = random.Random(8472)
    total = count * width * len(groups)
    samples = sorted(sum(sum(rng.choices(v, k=len(v))) for v in strata) / total for _ in range(draws))
    return {
        "game": game,
        "method": method,
        "baseline": baseline,
        "metric": metric,
        "groups": len(groups),
        "delta": sum(map(sum, groups.values())) / total,
        "lower": samples[draws // 40],
        "upper": samples[-1 - draws // 40],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", choices=("codex", "api"), default="codex")
    parser.add_argument("--baseline", default="direct")
    parser.add_argument("--method", default="prob")
    args = parser.parse_args()
    results = compare(args.bank, ROOT / f"{args.bank}.answers.jsonl")
    for g in ("both", *GAMES):
        for column in ("local", "original", "new"):
            print(encode(interval(results, g, args.method, args.baseline, column)))
