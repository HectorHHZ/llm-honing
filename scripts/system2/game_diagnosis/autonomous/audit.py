"""Rebuild the original prompts and cost totals without running a model."""

from __future__ import annotations

import csv
import hashlib
from collections import Counter

from ..benchmark import GAMES, Record, encode, require
from .pipeline import HERE, METHODS, batches, diagnose, load


def digest(prompt: str, schema: Record, model: str) -> str:
    return hashlib.sha256(encode([prompt, schema, model]).encode()).hexdigest()


def rows(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def recorded(call: Record, prompt: str, schema: Record, counts: Counter) -> Record:
    require(
        call["model"] == "gpt-6.2-sol" and call["sha"] == digest(prompt, schema, call["model"]),
        f"Request mismatch at {call['tag']}",
    )
    counts.update(call["usage"])
    counts["codex_requests"] += 1
    return call["answer"]


def check(method: str, results: list[Record], counts: Counter) -> Record:
    expected = {int(r["row"]): r for r in rows("decisions.csv") if r["method"] == method}
    require(len(results) == len(expected) == 192, "Incomplete decisions")
    for result in results:
        row = expected.pop(result["row"])
        require(
            row["pred"] == result["pred"]
            and int(row["correct"]) == result["correct"]
            and row["path"] == (">".join(result["probes"]) or "none"),
            "Incorrect decision or probe path",
        )
    counts["tool_requests"] = sum(len(r["probes"]) for r in results)
    counts["total_tokens"] = counts["input_tokens"] + counts["output_tokens"]
    cost = next(r for r in rows("cost.csv") if r["method"] == method)
    fields = [
        "codex_requests",
        "tool_requests",
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "reasoning_output_tokens",
        "total_tokens",
    ]
    require(all(counts[k] == int(cost[k]) for k in fields), "Usage mismatch")
    hits = Counter(r["game"] for r in results if r["correct"])
    summary = {r["game"]: r for r in rows("summary.csv") if r["method"] == method}
    hits["both"] = sum(hits.values())
    for game in (*GAMES, "both"):
        require(hits[game] == int(summary[game]["correct"]), "Accuracy mismatch")
    return dict(method=method, correct=hits, episodes=len(results), **{k: counts[k] for k in fields})


def replay_batch(
    method: str, number: int, batch: Record, catalog: Record, pending: Record, counts: Counter
) -> list[Record]:
    turn = 0

    def reply(prompt: str, schema: Record) -> Record:
        nonlocal turn
        tag = f"{method}-{number:03}-{turn}"
        turn += 1
        require(tag in pending, f"Missing request {tag}")
        return recorded(pending.pop(tag), prompt, schema, counts)

    return diagnose(method, number, batch, catalog, reply)


def verify() -> list[Record]:
    calls = load("calls.json.gz")
    require(len(calls) == 997, "Unexpected request count")
    jobs = list(batches())
    catalog = load("catalog.json")
    report = []
    pending = {c["tag"]: c for c in calls}
    require(len(pending) == len(calls), "Duplicate request")
    for method in METHODS:
        counts: Counter = Counter()
        results = []
        for number, batch in enumerate(jobs):
            results.extend(replay_batch(method, number, batch, catalog, pending, counts))
        report.append(check(method, results, counts))
    require(not pending, "Unused request")
    return report
