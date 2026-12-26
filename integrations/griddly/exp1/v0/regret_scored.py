"""Scored regret: every chooser's pick from each start of each group, scored against that group's hindsight table.

PROTOCOL.md, Choosers and Analysis. The warm-up (the ``warmup`` and ``warmup-gem`` work directories, one group of
the clean, weights-early, weights-untrained and gem-hidden starts) is written as a frozen ``honing-warmup``
version 1 file and loaded through :func:`honing.campaign.warmup.load_warmup`, so every chooser reads the same
pinned history, and the release and every chooser are reset for each scored start. A warm-up move's reward is its
gate gain when it was published, else 0; its cost is the method's GPU time and LLM dollars plus its candidate's
gate evaluation, priced at the GPU-hour rates given on the command line (the manifest leaves them unset).

Round-robin, alternation, UCB and always-cheapest depend on a seeded order of the arms; every order is
enumerated, so each has an expected gain. System 2 picks from its diagnosis of the start's layout 2 diagnostic
episode (the layout 3 episode is a second reading, reported beside it): a harness cause takes the harness lever and
a weights cause the weights lever, and within the lever the higher warm-up gain per dollar, the cheaper on a tie;
any other cause keeps the release. ``system2_if_correct`` is the same rule fed the cause each start was built with.

Regret is the best gain in the group's table less the chosen gain. The contrasts are System 2 minus each baseline,
summed over the three fault starts per group, with a paired bootstrap over groups (10,000 draws) and two-sided 95%
intervals Bonferroni-adjusted over the four contrasts. The clean control is reported separately.

It writes regret.json, regret.md, choices.json (every chooser's pick) and warmup.json (the frozen warm-up) to
``--out``.

Usage: python regret_scored.py --tables DIR [--system2 DIR] [--system2-gpu-usd FILE] --out DIR
       [--server-gpu-hour-usd X] [--laptop-gpu-hour-usd Y]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import regret  # type: ignore[import-not-found]  # the pilot's module beside this file

from honing.campaign.baselines import (
    UCB1_C,
    alternation_choice,
    cheapest_choice,
    cost_estimates,
    gain_per_cost,
    round_robin_choice,
    ucb_choice,
)
from honing.campaign.warmup import WARMUP_FORMAT, WARMUP_VERSION, load_warmup

STARTS = ("clean", "weights-early", "weights-untrained", "harness")
FAULTS = STARTS[1:]
GROUPS = tuple(range(1, 9))
BASELINES = ("round_robin", "alternation", "ucb", "always_cheapest")
WARMUP_DIRS = {"clean": "warmup", "weights-early": "warmup", "weights-untrained": "warmup", "gem-hidden": "warmup-gem"}
DRAWS, CONTRASTS, SEED = 10_000, 4, 289


def _table(tables: Path, directory: str) -> list[dict[str, Any]]:
    return json.loads((tables / directory / "table.json").read_text(encoding="utf-8"))["rows"]


def _row(rows: list[dict[str, Any]], start: str, arm: str) -> dict[str, Any]:
    found = [r for r in rows if r["start"] == start and r["method"] == arm]
    if len(found) != 1:
        raise SystemExit(f"{start}-{arm}: {len(found)} rows")
    return found[0]


def warmup_document(tables: Path, server: float, laptop: float) -> dict[str, Any]:
    pulls = []
    for start, directory in WARMUP_DIRS.items():
        rows = _table(tables, directory)
        for arm in regret.ARMS:
            pull = regret._pull(_row(rows, start, arm), server, laptop)
            pulls.append(
                {
                    "start": f"warmup/{start}",
                    "arm": arm,
                    "outcome": pull.outcome,
                    "gain": pull.gain,
                    "cost": pull.cost.to_record(),
                }
            )
    return {
        "format": WARMUP_FORMAT,
        "version": WARMUP_VERSION,
        "starts": [f"warmup/{s}" for s in WARMUP_DIRS],
        "pulls": pulls,
        "game": "griddly-spiders",
        "source": {
            "note": "Exp 1 warm-up group: gate gain when published, else 0; cost priced in USD",
            "server_gpu_hour_usd": server,
            "laptop_gpu_hour_usd": laptop,
        },
    }


def frozen_prior(tables: Path, server: float, laptop: float, directory: Path, keep: bool) -> tuple[dict, str]:
    """The warm-up prior every chooser reads, loaded through the pinned file (kept as warmup.json when ``keep``)."""
    data = (json.dumps(warmup_document(tables, server, laptop), indent=1, sort_keys=True) + "\n").encode("utf-8")
    sha = hashlib.sha256(data).hexdigest()
    path = directory / ("warmup.json" if keep else f".warmup-{sha[:12]}.json")
    path.write_bytes(data)
    try:
        prior = {}
        for k in GROUPS:  # the same file for every scored start; each load checks the start is not a warm-up one
            for start in STARTS:
                prior = load_warmup(path, sha256=sha, arms=regret.ARMS, scored_start=f"g{k}/{start}").prior(
                    regret.ARMS
                )
    finally:
        if not keep:
            path.unlink()
    return prior, sha


def baseline_picks(prior: dict) -> dict[str, list[str]]:
    """Each baseline's pick from a fresh start under every seeded order of the arms."""
    estimates = cost_estimates(prior)
    picks: dict[str, list[str]] = {name: [] for name in BASELINES}
    for order in itertools.permutations(regret.ARMS):
        picks["round_robin"].append(round_robin_choice(order, None, regret._always) or "keep_current")
        plan = tuple((lever, tuple(a for a in order if regret.LEVERS[a] == lever)) for lever in ("harness", "weights"))
        picks["alternation"].append(alternation_choice(plan, None, {}, regret._always) or "keep_current")
        picks["ucb"].append(ucb_choice(prior, order, UCB1_C, regret._always) or "keep_current")
        picks["always_cheapest"].append(cheapest_choice(estimates, order, regret._always) or "keep_current")
    return picks


def lever_pick(prior: dict, cause: str | None) -> str:
    if cause not in ("harness", "weights"):
        return "keep_current"  # controller, uncertain or no answer: an abstention keeps the release
    lever = [a for a in regret.ARMS if regret.LEVERS[a] == cause]
    estimates = cost_estimates(prior)
    return min(lever, key=lambda a: (-gain_per_cost(prior[a]), estimates[a]))


def read_system2(directory: Path) -> dict[tuple[int, str], dict[str, Any]]:
    """Each group's diagnoses, by group and start: the layout 2 reading and the layout 3 one beside it."""
    found: dict[tuple[int, str], dict[str, Any]] = {}
    for k in GROUPS:
        group = directory / f"g{k}"
        key = json.loads((group / "key.json").read_text(encoding="utf-8"))
        rows = [
            json.loads(line)
            for line in (group / "diagnosis-probe" / "diagnoses.jsonl").read_text("utf-8").splitlines()
            if line.strip()
        ]
        answers = {row["episode_id"]: row for row in rows}
        summary = json.loads((group / "diagnosis-probe" / "summary.json").read_text(encoding="utf-8"))
        for episode_id, entry in key.items():
            answer = answers.get(episode_id) or {}
            reading = {"episode_id": episode_id, "cause": answer.get("cause"), "confidence": answer.get("confidence")}
            slot = found.setdefault((k, entry["start"]), {"llm_usd": 0.0})
            slot[f"layout{entry['layout']}"] = reading
            slot["llm_usd"] += summary["cost_usd"] / max(1, summary["episodes"])
    return found


def analyse(tables: Path, server: float, laptop: float, system2: dict | None, out: Path, keep: bool) -> dict[str, Any]:
    prior, sha = frozen_prior(tables, server, laptop, out, keep)
    picks = baseline_picks(prior)
    expected = {s: lever_pick(prior, regret.CAUSES[s]) for s in STARTS}
    cells: dict[str, Any] = {}
    for k in GROUPS:
        for start in STARTS:
            rows = _table(tables, f"g{k}-harness" if start == "harness" else f"g{k}")
            row = {a: _row(rows, start, a) for a in regret.ARMS}
            gains = {a: row[a]["gain"] for a in regret.ARMS} | {"keep_current": 0.0}
            if any(g is None for g in gains.values()):
                raise SystemExit(f"g{k} {start}: a gain is missing")
            usd = {a: regret._usd(row[a], server, laptop) for a in regret.ARMS} | {"keep_current": 0.0}
            best = max(gains.values())
            choosers: dict[str, Any] = {}
            for name, picked in picks.items():
                got = [gains[p] for p in picked]
                choosers[name] = {
                    "picks": {p: picked.count(p) for p in sorted(set(picked))},
                    "gain": statistics.fmean(got),
                    "regret": best - statistics.fmean(got),
                    "cost_usd": statistics.fmean(usd[p] for p in picked),
                }
            ideal = expected[start]
            choosers["system2_if_correct"] = {
                "picks": {ideal: 1},
                "gain": gains[ideal],
                "regret": best - gains[ideal],
                "cost_usd": usd[ideal],
            }
            if system2 is not None:
                diagnosis = system2[(k, start)]
                method = lever_pick(prior, diagnosis["layout2"]["cause"])
                second = lever_pick(prior, diagnosis.get("layout3", {}).get("cause"))
                choosers["system2"] = {
                    "picks": {method: 1},
                    "cause": diagnosis["layout2"]["cause"],
                    "second_reading": {
                        "cause": diagnosis.get("layout3", {}).get("cause"),
                        "method": second,
                        "regret": best - gains[second],
                    },
                    "gain": gains[method],
                    "regret": best - gains[method],
                    "cost_usd": usd[method] + diagnosis["llm_usd"] + diagnosis.get("gpu_usd", 0.0),
                }
            cells[f"g{k}/{start}"] = {"group": k, "start": start, "gains": gains, "best": best, "choosers": choosers}
    names = [*BASELINES, "system2_if_correct", *([] if system2 is None else ["system2"])]
    totals = {
        name: {
            "fault_regret_per_group": statistics.fmean(
                sum(cells[f"g{k}/{s}"]["choosers"][name]["regret"] for s in FAULTS) for k in GROUPS
            ),
            "fault_gain": sum(cells[f"g{k}/{s}"]["choosers"][name]["gain"] for k in GROUPS for s in FAULTS),
            "fault_cost_usd": sum(cells[f"g{k}/{s}"]["choosers"][name]["cost_usd"] for k in GROUPS for s in FAULTS),
            "clean_regret_per_group": statistics.fmean(
                cells[f"g{k}/clean"]["choosers"][name]["regret"] for k in GROUPS
            ),
        }
        for name in names
    }
    for t in totals.values():
        t["fault_gain_per_usd"] = t["fault_gain"] / t["fault_cost_usd"] if t["fault_cost_usd"] else None
    contrasts = {}
    for subject in [n for n in ("system2", "system2_if_correct") if n in names]:
        for base in BASELINES:
            diffs = [
                sum(
                    cells[f"g{k}/{s}"]["choosers"][subject]["regret"] - cells[f"g{k}/{s}"]["choosers"][base]["regret"]
                    for s in FAULTS
                )
                for k in GROUPS
            ]
            draw = random.Random(SEED)
            means = sorted(statistics.fmean(draw.choice(diffs) for _ in GROUPS) for _ in range(DRAWS))
            tail = 0.05 / CONTRASTS / 2
            contrasts[f"{subject} - {base}"] = {
                "mean": statistics.fmean(diffs),
                "per_group": diffs,
                "interval": [means[int(tail * DRAWS)], means[int((1 - tail) * DRAWS) - 1]],
                "level": 1 - 0.05 / CONTRASTS,
            }
    return {
        "server_gpu_hour_usd": server,
        "laptop_gpu_hour_usd": laptop,
        "warmup_sha256": sha,
        "prior": {a: {"scored": t.scored, "gain_per_usd": gain_per_cost(t)} for a, t in prior.items()},
        "baseline_picks": {n: {p: v.count(p) for p in sorted(set(v))} for n, v in picks.items()},
        "cells": cells,
        "totals": totals,
        "contrasts": contrasts,
    }


def choices(result: dict[str, Any]) -> dict[str, Any]:
    """Every chooser's pick from each scored start, by group: the record ``choices.json`` keeps.

    A baseline's pick is its count over the 120 arm orders. System 2's carries the cause it read on layout 2 and
    the layout 3 reading beside it.
    """
    picks: dict[str, Any] = {}
    for name, cell in result["cells"].items():
        entry: dict[str, Any] = {n: c["picks"] for n, c in cell["choosers"].items() if n in BASELINES}
        if "system2" in cell["choosers"]:
            s2 = cell["choosers"]["system2"]
            entry["system2"] = {
                "method": next(iter(s2["picks"])),
                "cause": s2["cause"],
                "second_reading": {"cause": s2["second_reading"]["cause"], "method": s2["second_reading"]["method"]},
            }
        entry["system2_if_correct"] = next(iter(cell["choosers"]["system2_if_correct"]["picks"]))
        picks[name] = entry
    return {
        "experiment": "griddly-spiders exp1 (#289)",
        "computed_after_the_hindsight_tables": True,
        "inputs": {
            "warmup_sha256": result["warmup_sha256"],
            "server_gpu_hour_usd": result["server_gpu_hour_usd"],
            "laptop_gpu_hour_usd": result["laptop_gpu_hour_usd"],
            "arm_orders": "all 120 orders of the five methods",
        },
        "picks": picks,
    }


def markdown(result: dict[str, Any], grid: dict[str, dict[str, float]]) -> str:
    totals = result["totals"]
    lines = [
        f"GPU-hour prices (assumed): server ${result['server_gpu_hour_usd']:g},"
        f" laptop ${result['laptop_gpu_hour_usd']:g}."
        f" Warm-up sha256 `{result['warmup_sha256']}`.",
        "",
        "Baseline picks over the 120 arm orders: "
        + "; ".join(
            f"{n}: " + ", ".join(f"{p} {c}" for p, c in v.items()) for n, v in result["baseline_picks"].items()
        ),
        "",
        "| Chooser | Regret per group (3 fault starts) | Clean regret per group | Gain (24 fault cells) | Cost USD"
        " | Gain per USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, t in totals.items():
        per = "n/a" if t["fault_gain_per_usd"] is None else f"{t['fault_gain_per_usd']:.3f}"
        lines.append(
            f"| {name} | {t['fault_regret_per_group']:.3f} | {t['clean_regret_per_group']:.3f} | {t['fault_gain']:.2f}"
            f" | {t['fault_cost_usd']:.2f} | {per} |"
        )
    if result["contrasts"]:
        lines += ["", "| Contrast (regret, per group) | Mean | Bonferroni 95% interval |", "| --- | ---: | --- |"]
        for name, c in result["contrasts"].items():
            lines.append(f"| {name} | {c['mean']:+.3f} | [{c['interval'][0]:+.3f}, {c['interval'][1]:+.3f}] |")
    lines += ["", "Regret per group over the 3 fault starts, by GPU-hour prices (server, laptop):", ""]
    names = list(next(iter(grid.values())))
    lines += ["| Prices | " + " | ".join(names) + " |", "| --- | " + " | ".join("---:" for _ in names) + " |"]
    for prices, row in grid.items():
        lines.append(f"| {prices} | " + " | ".join(f"{row[n]:.3f}" for n in names) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tables", type=Path, required=True, help="g1..g8, g1-harness..g8-harness, warmup, warmup-gem"
    )
    parser.add_argument("--system2", type=Path, help="g<k>/key.json and g<k>/diagnosis-probe/ per group")
    parser.add_argument(
        "--system2-gpu-usd", type=Path, help="JSON: per 'g<k>/<start>', the USD of its episodes and probes"
    )
    parser.add_argument("--server-gpu-hour-usd", type=float, default=1.0)
    parser.add_argument("--laptop-gpu-hour-usd", type=float, default=0.25)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    system2 = None if args.system2 is None else read_system2(args.system2)
    if system2 is not None and args.system2_gpu_usd is not None:
        for name, usd in json.loads(args.system2_gpu_usd.read_text(encoding="utf-8")).items():
            k, start = name.split("/")
            system2[(int(k.lstrip("g")), start)]["gpu_usd"] = usd
    result = analyse(args.tables, args.server_gpu_hour_usd, args.laptop_gpu_hour_usd, system2, args.out, True)
    grid = {}
    for server, laptop in itertools.product((0.25, 0.5, 1.0, 2.0, 4.0), (0.0, 0.25, 1.0)):
        other = analyse(args.tables, server, laptop, system2, args.out, False)
        grid[f"${server:g}, ${laptop:g}"] = {n: t["fault_regret_per_group"] for n, t in other["totals"].items()}
    result["price_grid"] = grid
    (args.out / "regret.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    (args.out / "choices.json").write_text(json.dumps(choices(result), indent=1) + "\n", encoding="utf-8")
    text = markdown(result, grid)
    (args.out / "regret.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
