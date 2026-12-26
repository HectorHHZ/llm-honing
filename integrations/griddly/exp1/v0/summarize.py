"""Exp 1 scored run: gain and cost of every start and method over the 8 groups.

Reads the table.json that ``pilot.py table`` wrote in each group directory (g1..g8 for the clean, weights-early
and weights-untrained starts, g1-harness..g8-harness for the harness start) and writes summary.md and
summary.json in the output directory, the tables directory unless ``--out`` names another.

Usage: python summarize.py TABLES [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

STARTS = {"clean": "g{k}", "weights-early": "g{k}", "weights-untrained": "g{k}", "harness": "g{k}-harness"}
METHODS = ["sft", "grpo", "direction_edit", "gepa", "meta_harness"]
GROUPS = range(1, 9)
T975 = {7: 2.365}  # Student t, 97.5 %, for n - 1 = 7


def _hours(value: float | None) -> float:
    return 0.0 if value is None else value / 3600


def _interval(values: list[float]) -> tuple[float, float, float]:
    mean = statistics.fmean(values)
    if len(values) < 2 or len({round(v, 9) for v in values}) == 1:
        return mean, mean, mean
    half = T975.get(len(values) - 1, 1.96) * statistics.stdev(values) / math.sqrt(len(values))
    return mean, mean - half, mean + half


def summarize(tables: Path, out: Path) -> list[dict]:
    """Write summary.json and summary.md for the tables in ``tables`` to ``out`` and return the summary rows."""
    cells: dict[tuple[str, str], list[dict]] = {}
    for start, pattern in STARTS.items():
        for k in GROUPS:
            rows = json.loads((tables / pattern.format(k=k) / "table.json").read_text(encoding="utf-8"))["rows"]
            for row in rows:
                if row["start"] == start and row["method"] in METHODS:
                    cells.setdefault((start, row["method"]), []).append({"group": k, **row})
    summary: list[dict[str, Any]] = []
    for (start, method), rows in cells.items():
        if len(rows) != len(GROUPS):
            raise SystemExit(f"{start}-{method}: {len(rows)} groups, expected {len(GROUPS)}")
        if any(r["gain"] is None for r in rows):
            raise SystemExit(
                f"{start}-{method}: a gain is missing in group {[r['group'] for r in rows if r['gain'] is None]}"
            )
        gains = [r["gain"] for r in rows]
        # When the gate keeps the start, the start stays in place on layout 4 as well: its transfer gain is 0, even
        # where the start's own transfer evaluation was skipped because nothing in that group was selected.
        kept = [r["gain"] == 0.0 and (r["gate"] or {}).get("outcome") != "select" for r in rows]
        transfers = [
            0.0 if k else r["transfer_gain"]
            for r, k in zip(rows, kept, strict=True)
            if k or r["transfer_gain"] is not None
        ]
        statuses = {s: sum(r["status"] == s for r in rows) for s in ("candidate", "no_candidate", "failed")}
        selected = [r for r in rows if (r["gate"] or {}).get("outcome") == "select"]
        server = [
            _hours(r["cost"]["train_gpu_seconds"])
            + _hours(r["cost"]["rollout_gpu_seconds"])
            + _hours(r["cost"]["gate_gpu_seconds"])
            for r in rows
        ]
        laptop = [_hours(r["cost"]["harness_method_gpu_seconds"]) for r in rows]
        usd = [r["cost"]["llm_usd"] or 0.0 for r in rows]
        mean, low, high = _interval(gains)
        summary.append(
            {
                "start": start,
                "method": method,
                "statuses": statuses,
                "selected": len(selected),
                "selected_groups": [r["group"] for r in selected],
                "gate_wins": [[r["gate"]["candidate_wins"], r["gate"]["start_wins"]] for r in selected],
                "report_wins": [[r["report_wins"], r["baseline_report_wins"]] for r in selected],
                "gains": gains,
                "gain_mean": mean,
                "gain_ci95": [low, high],
                "transfer_gains": transfers,
                "transfer_mean": statistics.fmean(transfers) if len(transfers) == len(GROUPS) else None,
                "server_gpu_hours_mean": statistics.fmean(server),
                "laptop_gpu_hours_mean": statistics.fmean(laptop),
                "llm_usd_mean": statistics.fmean(usd),
                "server_gpu_hours_total": sum(server),
                "laptop_gpu_hours_total": sum(laptop),
                "llm_usd_total": sum(usd),
            }
        )
    order = {s: i for i, s in enumerate(STARTS)}
    summary.sort(key=lambda s: (order[s["start"]], METHODS.index(s["method"])))
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    lines = [
        "| Start | Method | Selected | Gain, mean [95% CI] | Gain per group (g1..g8) | Transfer gain, mean |"
        " Server GPU-h | Laptop GPU-h | LLM $ |",
        "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for s in summary:
        found = s["statuses"]
        note = (
            ""
            if found["candidate"] == len(GROUPS)
            else f" ({found['no_candidate']} no candidate, {found['failed']} failed)"
        )
        transfer = "n/a" if s["transfer_mean"] is None else f"{s['transfer_mean']:+.2f}"
        lines.append(
            f"| {s['start']} | {s['method']} | {s['selected']}/8{note} | {s['gain_mean']:+.3f}"
            f" [{s['gain_ci95'][0]:+.3f}, {s['gain_ci95'][1]:+.3f}] | {' '.join(f'{g:+.2f}' for g in s['gains'])}"
            f" | {transfer} | {s['server_gpu_hours_mean']:.2f} | {s['laptop_gpu_hours_mean']:.2f}"
            f" | {s['llm_usd_mean']:.2f} |"
        )
    totals = (
        sum(s["server_gpu_hours_total"] for s in summary),
        sum(s["laptop_gpu_hours_total"] for s in summary),
        sum(s["llm_usd_total"] for s in summary),
    )
    lines += [
        "",
        "Gain: report wins of the candidate less the start's, over the 50 report tasks, and 0 when the gate keeps the",
        "start. Transfer gain: the same on 50 layout-4 tasks no method trained or was gated on,"
        " 0 when the start is kept.",
        "Costs are means per group and count the method's own run and its candidate's gate evaluation.",
        f"Totals over the 8 groups: server GPU {totals[0]:.1f} h, laptop GPU {totals[1]:.1f} h, LLM ${totals[2]:.2f}.",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tables", type=Path, help="g1..g8 and g1-harness..g8-harness, each with its table.json")
    parser.add_argument(
        "--out", type=Path, help="where summary.json and summary.md go; the tables directory if left out"
    )
    args = parser.parse_args()
    summarize(args.tables, args.out or args.tables)


if __name__ == "__main__":
    main()
