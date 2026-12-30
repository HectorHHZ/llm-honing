"""Replay proposed edits at one decision. Keep reference restoration in the evaluator."""

from __future__ import annotations

from math import exp, fsum
from pathlib import Path

from .benchmark import DATA, EDITS, GAMES, SIDES, Record, dataset, indexed, records, requests, require, stream
from .replay import policy

RESULTS = DATA.parent / "results"
MARGIN = 0.05


def validate_answer(answer: Record) -> list[str]:
    keys = ("first", "second", "third")
    require(set(answer) == {"part", "flag", *keys}, "Unexpected fields")
    require(answer["flag"] in ("yes", "no") and answer["part"] in SIDES, "Invalid choice")
    edits = [answer[k] for k in keys]
    require(len(set(edits)) == 3 and set(edits) <= set(EDITS), "Select three distinct edits")
    return edits


def score(table: list[float], ids: list[int], target: int, offset: int = 0) -> Record:
    """Normalize one score per legal action, preserving ties and duplicate reports."""
    values = [table[i + offset] for i in ids]
    action = max(range(len(ids)), key=values.__getitem__)
    masses = [exp(x - values[action]) for x in values]
    return {"action": action, "p": masses[target] / fsum(masses)}


def diagnose(
    table: list[float], ids: list[int], target: int, variants: Record, edits: list[str], margin: float = MARGIN
) -> Record:
    """The diagnosis receives only the active policy, a labeled state and the proposed edits."""
    before = score(table, ids, target)
    trials = {}
    for edit in edits:
        if edit in ("risk_first", "safety"):
            trials[edit] = score(table, ids, target, 420 if edit == "risk_first" else 840)
        else:
            trials[edit] = score(table, variants[edit], target)
    best = max(edits, key=lambda k: trials[k]["p"])
    gain = trials[best]["p"] - before["p"]
    return {
        "before": before,
        "trials": trials,
        "best": best,
        "gain": gain,
        "replay": "harness" if gain > margin else "weights",
    }


def evaluate(row: Record, meta: Record, event: Record, policies: Record, answer: Record) -> Record:
    edits = validate_answer(answer)
    t = row["trajectory"]
    focus = t["trace"][meta["at"]]
    tick, ids, current, _ = focus
    game = t["game"]
    active = policies[policy(meta["profile"])]["table"]
    target = event["target"]
    result = diagnose(active, ids, target, event["variants"], edits)
    require(result["before"]["action"] == current, "Recorded action mismatch")
    require((current == target) == (row["label"] == "none"), "Reference action mismatch")
    # The evaluator alone may restore the clean head or the clean observation.
    base = policies[game + "-base"]["table"]
    require(score(base, event["original"], target)["action"] == target, "Invalid reference")
    after_h = result["trials"][result["best"]]["action"]
    after_w = score(base, ids, target)["action"]
    restored_h = score(active, event["original"], target)["action"]
    return dict(
        game=game,
        tick=tick,
        stream=stream(game, focus)[0],
        seed=meta["seed"],
        label=row["label"],
        flag=answer["flag"] == "yes",
        record=answer["part"],
        target=target,
        after_h=after_h,
        after_w=after_w,
        restored_h=restored_h,
        **result,
    )


def decisions(path: Path) -> list[Record]:
    votes = records(path)
    jobs = requests()
    require(len(votes) == len(jobs), "Expected one answer per batch")
    policies = indexed("policies.jsonl.gz", "key")
    rows = dataset()
    meta = records(DATA / "index.jsonl")
    events = records(DATA / "events.jsonl")
    result = []
    for job, vote, row, m, event in zip(jobs, votes, rows, meta, events, strict=True):
        require(job["batch"] == vote["batch"] and job["sha256"] == vote["sha256"], "Stale or reordered answer")
        result.append(dict(batch=job["batch"], **evaluate(row, m, event, policies, vote["answer"])))
    return result


def choice(row: Record, method: str) -> str:
    if method in SIDES:
        return method
    if method in ("record", "replay"):
        return row[method]
    return "harness" if row["gain"] > float(method) else "weights"


def success(row: Record, method: str, restore: bool = False) -> bool:
    if row["label"] == "none":
        return False
    if choice(row, method) == "weights":
        return bool(row["after_w"] == row["target"])
    return bool(row["after_h"] == row["target"] or (restore and row["restored_h"] == row["target"]))


def summary(rows: list[Record]) -> list[Record]:
    out = []
    for game in ("both", *GAMES):
        selected = [r for r in rows if game == "both" or r["game"] == game]
        h, w, c = ([r for r in selected if r["label"] == label] for label in (*SIDES, "none"))
        for name in ("record", "replay", *SIDES, "0", "0.01", "0.10"):
            repaired = sum(success(r, name) for r in h + w)
            out.append(
                {
                    "game": game,
                    "method": name,
                    "n": len(h + w),
                    "fixed": repaired,
                    "harness_n": len(h),
                    "harness_fixed": sum(success(r, name) for r in h),
                    "weights_n": len(w),
                    "weights_fixed": sum(success(r, name) for r in w),
                    "compensated": sum(choice(r, name) == "harness" and success(r, name) for r in w),
                    "harness_calls": sum(choice(r, name) == "harness" for r in h + w),
                    "flagged": sum(r["flag"] for r in h + w),
                    "flagged_fixed": sum(r["flag"] and success(r, name) for r in h + w),
                    "controls": len(c),
                    "false_flags": sum(r["flag"] for r in c),
                    "with_restoration": sum(success(r, name, True) for r in h + w),
                }
            )
    return out


def verify(bank: str) -> None:
    result = summary(decisions(RESULTS / f"{bank}-votes.jsonl"))
    require(result == records(RESULTS / f"{bank}.jsonl"), "Result mismatch")
