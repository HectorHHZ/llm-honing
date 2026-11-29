"""Check that campaign runs held to one budget spent alike: within one move's cost of each other.

Usage: python scripts/e2e/check_equal_budget.py <work-dir> <work-dir> [...]

Each run's summary.json must report a budget, the same unit and limit in every
run, and a stop at that limit. A run admits no move once its spend reaches the
limit, so each overshoots it by less than its last move's cost, and two runs'
totals can differ by at most the most expensive single move of either. That is
what this checks, so arms compared at one budget (#178) got the same money.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def problems(work_dirs: list[Path]) -> list[str]:
    """What is wrong with these runs as arms held to one budget; empty when nothing is."""
    if len(work_dirs) < 2:
        return ["compare at least two runs"]
    found: list[str] = []
    totals: dict[Path, float] = {}
    largest = 0.0
    budgets = set()
    for work in work_dirs:
        summary = json.loads((work / "summary.json").read_text(encoding="utf-8"))
        budget = summary.get("budget")
        if not isinstance(budget, dict):
            found.append(f"{work}: the run has no budget")
            continue
        unit, limit, spent = budget["unit"], budget["limit"], budget["spent"]
        budgets.add((unit, limit))
        if budget["stopped"] != "limit" or spent is None:
            found.append(f"{work}: the run was not stopped at its limit: {budget['stopped']} ({budget['reason']})")
            continue
        totals[work] = spent
        key = "usd" if unit == "usd" else "wall_seconds"
        for step in summary["steps"]:
            cost = step["cost"][key]
            if cost is None:
                found.append(f"{work}: a {step['move']} move's {key} is unknown")
            else:
                largest = max(largest, cost)
    if len(budgets) > 1:
        found.append(f"the runs have different budgets: {sorted(budgets)}")
    if totals and not found:
        spread = max(totals.values()) - min(totals.values())
        if spread > largest:
            listing = ", ".join(f"{work.name} {total:.6g}" for work, total in totals.items())
            found.append(
                f"the runs' totals differ by {spread:.6g}, more than the largest move's {largest:.6g}: {listing}"
            )
    return found


def main(argv: list[str]) -> int:
    work_dirs = [Path(arg) for arg in argv]
    found = problems(work_dirs)
    for problem in found:
        print(problem, file=sys.stderr)
    if found:
        return 1
    totals = [json.loads((work / "summary.json").read_text())["budget"]["spent"] for work in work_dirs]
    spent = ", ".join(f"{total:.6g}" for total in totals)
    print(f"{len(work_dirs)} runs spent {spent}: within one move of each other")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
