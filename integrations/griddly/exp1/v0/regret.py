"""Pilot regret: what each chooser would have picked from each start, scored against the hindsight table.

This reads the ``table.json`` that ``pilot.py table`` writes in each work directory and asks the choice
functions of :mod:`honing.campaign.baselines` for one move per start, the release reset for each start.

The pilot has no frozen warm-up history and no GPU price yet (both are set after it, PROTOCOL.md, Budget
and cost), so two stand-ins are used, and the results say so:

- The warm-up for a start is the other starts' pilot moves, leave one start out. What a move earned there is
  its gate gain (candidate gate wins less the start's, over the gate tasks) when it was published, else 0.
  Its cost is the method's GPU time and LLM dollars plus the candidate's gate evaluation.
- GPU time is priced at an assumed rate per device, given on the command line, and the choices are checked
  over a grid of rates.

Round-robin, alternation, UCB and always-cheapest depend on a seeded order of the arms. Every order is
enumerated, so each gives an expected gain and the range over orders instead of one seed's draw. System 2
has not diagnosed yet; it is shown as the choice it would make with a correct diagnosis (an upper bound for
it), with the cause of each start taken from how the start was built.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path
from typing import Any

from honing.campaign.baselines import (
    UCB1_C,
    Pull,
    alternation_choice,
    cheapest_choice,
    cost_estimates,
    gain_per_cost,
    round_robin_choice,
    tally,
    ucb_choice,
)
from honing.core import MoveCost

LEVERS = {
    "gepa": "harness",
    "meta_harness": "harness",
    "sft": "weights",
    "grpo": "weights",
    "direction_edit": "weights",
}
ARMS = tuple(LEVERS)
#: How each start was built (PROTOCOL.md, Starts): the cause a correct diagnosis names, None for the clean control.
CAUSES = {"clean": None, "weights-early": "weights", "weights-untrained": "weights", "harness": "harness"}


def _rows(paths: list[Path]) -> dict[tuple[str, str], dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for path in paths:
        for row in json.loads(path.read_text(encoding="utf-8"))["rows"]:
            if row["method"] in LEVERS:
                key = (row["start"], row["method"])
                if key in rows:
                    raise SystemExit(f"{key} appears in more than one table")
                rows[key] = row
    return rows


def _usd(row: dict[str, Any], server: float, laptop: float) -> float:
    cost = row["cost"]
    server_seconds = sum(cost.get(k) or 0.0 for k in ("train_gpu_seconds", "rollout_gpu_seconds", "gate_gpu_seconds"))
    return (
        server * server_seconds / 3600
        + laptop * (cost.get("harness_method_gpu_seconds") or 0.0) / 3600
        + (cost.get("llm_usd") or 0.0)
    )


def _pull(row: dict[str, Any], server: float, laptop: float) -> Pull:
    verdict = row["gate"]
    usd = _usd(row, server, laptop)
    cost = MoveCost(usd=usd, api_usd=row["cost"].get("llm_usd") or 0.0)
    if verdict is None:  # failed or nothing proposed: the method found nothing to gate
        return Pull(row["method"], "nothing_found", 0.0, cost)
    if verdict["outcome"] != "select":
        return Pull(row["method"], "rejected", 0.0, cost)
    gain = (verdict["candidate_wins"] - verdict["start_wins"]) / verdict["tasks"]
    return Pull(row["method"], "published", gain, cost)


def _always(_: str) -> bool:
    return True


def choices(
    rows: dict[tuple[str, str], dict[str, Any]], start: str, server: float, laptop: float
) -> dict[str, list[str]]:
    """Each chooser's pick from ``start`` under every seeded order of the arms."""
    others = [s for s in CAUSES if s != start]
    prior = tally([_pull(rows[(s, a)], server, laptop) for s in others for a in ARMS], ARMS)
    estimates = cost_estimates(prior)
    picks: dict[str, list[str]] = {"round_robin": [], "alternation": [], "ucb": [], "always_cheapest": []}
    for order in itertools.permutations(ARMS):
        picks["round_robin"].append(round_robin_choice(order, None, _always) or "keep_current")
        plan = tuple((lever, tuple(a for a in order if LEVERS[a] == lever)) for lever in ("harness", "weights"))
        picks["alternation"].append(alternation_choice(plan, None, {}, _always) or "keep_current")
        picks["ucb"].append(ucb_choice(prior, order, UCB1_C, _always) or "keep_current")
        picks["always_cheapest"].append(cheapest_choice(estimates, order, _always) or "keep_current")
    cause = CAUSES[start]
    if cause is None:
        picks["system2_if_correct"] = ["keep_current"]
    else:  # within the lever: the higher warm-up gain per dollar, the cheaper on a tie (PROTOCOL.md, Choosers)
        lever = [a for a in ARMS if LEVERS[a] == cause]
        picks["system2_if_correct"] = [min(lever, key=lambda a: (-gain_per_cost(prior[a]), estimates[a]))]
    return picks


def analyse(rows: dict[tuple[str, str], dict[str, Any]], server: float, laptop: float) -> dict[str, Any]:
    out: dict[str, Any] = {"server_gpu_hour_usd": server, "laptop_gpu_hour_usd": laptop, "starts": {}}
    for start in CAUSES:
        gains = {a: rows[(start, a)]["gain"] for a in ARMS}
        gains["keep_current"] = 0.0
        best = max(gains.values())
        per: dict[str, Any] = {}
        for chooser, picked in choices(rows, start, server, laptop).items():
            got = [gains[p] for p in picked]
            per[chooser] = {
                "picks": {p: picked.count(p) for p in sorted(set(picked))},
                "expected_gain": statistics.fmean(got),
                "expected_regret": best - statistics.fmean(got),
                "worst_regret": best - min(got),
            }
        out["starts"][start] = {
            "gains": gains,
            "best": best,
            "best_methods": [a for a, g in gains.items() if g == best],
            "cost_usd": {a: _usd(rows[(start, a)], server, laptop) for a in ARMS},
            "choosers": per,
        }
    return out


def _markdown(result: dict[str, Any]) -> str:
    choosers = list(next(iter(result["starts"].values()))["choosers"])
    lines = [
        f"Assumed GPU-hour prices: server ${result['server_gpu_hour_usd']:g}, "
        f"laptop ${result['laptop_gpu_hour_usd']:g}.",
        "",
        "| Start | Best gain (method) | " + " | ".join(choosers) + " |",
        "| --- | --- | " + " | ".join("---" for _ in choosers) + " |",
    ]
    total = dict.fromkeys(choosers, 0.0)
    for start, entry in result["starts"].items():
        cells = []
        for chooser in choosers:
            c = entry["choosers"][chooser]
            total[chooser] += c["expected_regret"]
            picks = ", ".join(f"{p} {n}/{sum(c['picks'].values())}" for p, n in c["picks"].items())
            cells.append(f"{c['expected_regret']:+.2f} ({picks})")
        best = f"{entry['best']:+.2f} ({', '.join(entry['best_methods'])})"
        lines.append(f"| {start} | {best} | " + " | ".join(cells) + " |")
    lines.append("| **sum of expected regret** | | " + " | ".join(f"**{total[c]:+.2f}**" for c in choosers) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", type=Path, action="append", required=True, help="a table.json; give each one")
    parser.add_argument("--server-gpu-hour-usd", type=float, default=1.0)
    parser.add_argument("--laptop-gpu-hour-usd", type=float, default=0.25)
    parser.add_argument("--out", type=Path, required=True, help="directory for regret.json and regret.md")
    args = parser.parse_args()
    rows = _rows(args.table)
    missing = [(s, a) for s in CAUSES for a in ARMS if (s, a) not in rows or rows[(s, a)]["gain"] is None]
    if missing:
        raise SystemExit(f"the tables lack a scored cell for {missing}")
    result = analyse(rows, args.server_gpu_hour_usd, args.laptop_gpu_hour_usd)
    grid = {}
    for server, laptop in itertools.product((0.25, 0.5, 1.0, 2.0, 4.0), (0.0, 0.1, 0.25, 0.5, 1.0)):
        other = analyse(rows, server, laptop)
        grid[f"{server:g}/{laptop:g}"] = {
            s: {c: e["choosers"][c]["picks"] for c in e["choosers"]} for s, e in other["starts"].items()
        }
    reference = grid[f"{args.server_gpu_hour_usd:g}/{args.laptop_gpu_hour_usd:g}"]
    result["picks_differ_at_prices"] = sorted(k for k, v in grid.items() if v != reference)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "regret.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    text = _markdown(result)
    differ = result["picks_differ_at_prices"]
    text += (
        "\nThe picks are the same at every server/laptop price pair tried.\n"
        if not differ
        else f"\nThe picks differ at server/laptop prices: {', '.join(differ)}.\n"
    )
    (args.out / "regret.md").write_text(text, encoding="utf-8")
    print(text)
    if not math.isfinite(sum(e["best"] for e in result["starts"].values())):
        raise SystemExit("a gain is not finite")


if __name__ == "__main__":
    main()
