"""Reconstruct the ordered diagnostic requests and check each recorded answer."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

from ..benchmark import Record, encode, require
from .campaign import menu
from .pipeline import METHODS

LABELS = ["harness", "weights"]


def request(prefix: str, method: str, history: Record, cases: Record, bank: Record) -> tuple[str, Record]:
    payload: Record = {}
    props: Record = {}
    for key, seen in history.items():
        allowed = menu(method, seen)
        case = cases[key]
        validation = bank[case["profile"]]
        visible = {p: validation[p] for p in ("current", *seen)} if seen else None
        payload[key] = {"record": case["record"], "validation": visible, "remaining": allowed}
        props[key] = {"type": "string", "enum": LABELS + allowed}
    text = prefix + encode(payload)
    for field in ("label", "seed", "profile", "block", "test", "gate", "target", "row"):
        require(f'"{field}":' not in text, "Evaluator data in request")
    return text, {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def check(prefix: str, method: str, cases: Record, bank: Record, calls: list[Record]) -> Record:
    active: Record = {k: [] for k in cases}
    decisions: Record = {}
    for call in calls:
        require(bool(active) and call["answer"].keys() == active.keys(), "Invalid active set")
        text, schema = request(prefix, method, active, cases, bank)
        digest = hashlib.sha256(encode([text, schema, call["model"]]).encode()).hexdigest()
        require(digest == call["sha"], "Request mismatch")
        for k, action in call["answer"].items():
            require(action in schema["properties"][k]["enum"], "Unavailable action")
            if action in LABELS:
                decisions[k] = {"pred": action, "probes": active.pop(k)}
            else:
                active[k].append(action)
    require(not active, "Missing decision")
    return decisions


def audit(file: Path) -> Record:
    with gzip.open(file, "rt", encoding="utf-8") as f:
        data = json.load(f)
    result: Record = {}
    for m in METHODS:
        correct = total = tools = tokens = 0
        require(data["runs"][m].keys() == data["cases"].keys(), "Incomplete condition")
        for name, cases in data["cases"].items():
            calls = data["runs"][m][name]
            outcomes = check(data["prompt"], m, cases, data["bank"], calls)
            for key, row in cases.items():
                require(row["label"] in LABELS, "Invalid reference")
                correct += int(outcomes[key]["pred"] == row["label"])
                tools += len(outcomes[key]["probes"])
                total += 1
            tokens += sum(c["usage"]["input_tokens"] + c["usage"]["output_tokens"] for c in calls)
        result[m] = {"correct": correct, "total": total, "probes": tools, "tokens": tokens}
    return result
