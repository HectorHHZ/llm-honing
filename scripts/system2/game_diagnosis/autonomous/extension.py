"""Check a recorded pilot and run its one-round scheduler without network access."""

from __future__ import annotations

import gzip
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from ..benchmark import Record, require
from .audit import recorded
from .pipeline import METHODS, diagnose
from .schedule import summarize


def inspect(path: Path) -> list[Record]:
    with gzip.open(path, "rt", encoding="utf8") as stream:
        data = json.load(stream)
    bank = data["policies"]
    catalog = {k: v["catalog"] for k, v in bank.items()}
    for p, policy in bank.items():
        for method, scores in policy["validation"].items():
            require(
                set(map(int, scores)) == set(policy["probe"])
                and len(scores) == 20
                and sum(scores.values()) == catalog[p][method]["wins"],
                "Invalid probe evidence",
            )
    decisions = []
    costs: dict[str, Counter] = {}
    rows: set[int] = set()
    for number, batch in enumerate(data["batches"]):
        require(len({r["seed"] for r in batch.values()}) == len(batch), "Repeated seed in batch")
        for r in batch.values():
            policy = bank[r["profile"]]
            seeds = [*policy["train"], *policy["probe"], *policy["gate"]["current"], *policy["test"]["current"]]
            require(r["row"] not in rows and int(r["seed"]) not in set(map(int, seeds)), "Invalid failure split")
            rows.add(r["row"])
        for method in METHODS:
            counts = costs.setdefault(method, Counter())
            calls = iter(data["receipts"][method][number])

            def judge(
                prompt: str, schema: Record, stream_calls: Iterator[Record] = calls, usage: Counter = counts
            ) -> Record:
                return recorded(next(stream_calls), prompt, schema, usage)

            results = diagnose(method, number, batch, catalog, judge, pilot_prompt=data["prompt"])
            require(next(calls, None) is None, "Unused model call")
            for d in results:
                case = batch[d["game"]]
                d.update(game=case["game"], profile=case["profile"])
                counts["correct"] += d["correct"]
                counts["probes"] += len(d["probes"])
                decisions.append(d)
    require(bool(rows) and len({d["game"] for d in decisions}) == 1, "Expected one game")
    report = [r for r in summarize(decisions, bank) if r["game"] != "all"]
    for r in report:
        r.update(costs[r["diagnosis"]])
    return report
