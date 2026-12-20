"""Validate proposed locations and rerun each current policy at its proposed decision."""

from __future__ import annotations

import argparse
from pathlib import Path

from .benchmark import DATA, GAMES, Record, dataset, encode, indexed, records, require
from .pipeline import validate_answer
from .replay import engine, inspect
from .trajectory import jobs

RUN = DATA.parent / "full_episode"


def location(trace: list, answer: Record) -> tuple[int, int]:
    """A malformed or unchanged alternative counts as an abstention. Never consult the label."""
    vals = [answer["row"], answer["alternative"]]
    require(all(isinstance(v, str) for v in vals), "Expected string indices")
    if answer["flag"] != "yes" or not all(v.isdecimal() and len(v) <= 6 for v in vals):
        return -1, -1
    at, alt = map(int, vals)
    if at >= len(trace) or alt >= len(trace[at][1]) or alt == trace[at][2]:
        return -1, -1
    return at, alt


def proposal(answer: Record) -> Record:
    component = {k: v for k, v in answer.items() if k not in ("row", "alternative")}
    validate_answer(component)
    return component


def responses(path: Path) -> list[Record]:
    answers = []
    for req, vote in zip(jobs(), records(path), strict=True):
        require(req["batch"] == vote["batch"] and req["sha256"] == vote["sha256"], "Prompt mismatch")
        ans = vote["answer"]
        proposal(ans)
        answers.append(ans)
    return answers


def probes(path: Path) -> list[Record]:
    """Read only the current policy and scenario when reconstructing a proposed edit."""
    policies = indexed("policies.jsonl.gz", "key")
    items = list(zip(dataset(), records(DATA / "index.jsonl"), responses(path), strict=True))
    result = {}
    for game in GAMES:
        with engine(game) as play:
            for i, (row, m, answer) in enumerate(items):
                t = row["trajectory"]
                if t["game"] != game:
                    continue
                at, _ = location(t["trace"], answer)
                item: Record = {"batch": i, "at": at, "variants": {}}
                if at >= 0:
                    run = inspect(play, policies, m["seed"], m["profile"], at)
                    require([x[:3] for x in run["trace"]] == [x[:3] for x in t["trace"]], "Changed actions or reports")
                    item["variants"] = run["variants"]
                result[i] = item
    return [result[i] for i in range(len(items))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path)
    args = parser.parse_args()
    for row in probes(args.answers):
        print(encode(row))
