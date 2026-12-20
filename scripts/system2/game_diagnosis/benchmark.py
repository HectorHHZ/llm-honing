"""Validate the paired sample and expose only the observations available to the judge."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from itertools import groupby, product
from pathlib import Path
from typing import Any

Record = dict[str, Any]
DATA = Path(__file__).with_name("data")
DATA_SHA = "cc03546ac7f61d871595a425dc65dfda872b16795d3edbc3bff3febe54d7b3e4"
GAMES = ("tank", "issac")
SIDES = ("harness", "weights")
EDITS = ("path", "aim", "danger", "risk_first", "safety")
LABELS = {"a": "harness", "b": "weights", "c": "none"}
FEATURES = list(product(range(7), range(5), range(3), range(4)))
TASK = {
    "tank": "Win this tank duel. Reach a firing lane, avoid shells and self hits, destroy the opponent.",
    "issac": "Explore the dungeon and defeat the Warden. Avoid damage, align attacks and clear rooms.",
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def encode(data: object) -> str:
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def records(path: Path) -> list[Record]:
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return [json.loads(line) for line in raw.splitlines()]


def indexed(filename: str, key: str) -> dict[str, Record]:
    rows = records(DATA / filename)
    result = {row[key]: row for row in rows}
    require(len(result) == len(rows), f"Duplicate {key} in {filename}")
    return result


def dataset() -> list[Record]:
    raw = gzip.decompress((DATA / "dataset.jsonl.gz").read_bytes())
    require(hashlib.sha256(raw).hexdigest() == DATA_SHA, "Dataset checksum mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    index = records(DATA / "index.jsonl")
    groups = defaultdict(list)
    for row, meta in zip(rows, index, strict=True):
        game, hard, family, side = meta["profile"].split("-")
        t = row["trajectory"]
        require(row["label"] == LABELS[side], "Label mismatch")
        require(t["game"] == game and t["hard"] == int(hard) and t["win"] == int(side == "c"), "Scenario mismatch")
        require(0 <= meta["at"] < len(t["trace"]) == t["steps"], "Invalid decision index")
        groups[(game, hard, family, meta["seed"])].append(side)
    require(len(groups) == 96 and all(sorted(g) == sorted(LABELS) for g in groups.values()), "Invalid triples")
    counts = Counter(x["profile"] for x in index)
    require(len(counts) == 48 and set(counts.values()) == {6}, "Unbalanced sample")
    return rows


def stream(game: str, row: list) -> tuple[str, int]:
    _, ids, choice, state = row
    if game == "issac" and len(state) > 9:
        return "motion", state[9][choice]
    if game == "issac" and len(ids) == 5:
        return "shoot", choice
    return "motion", choice


def actions(sequence: list[str]) -> str:
    result = []
    for letter, run in groupby(sequence):
        count = len(list(run))
        result.append(letter + (str(count) if count > 1 else ""))
    return "".join(result)


def sample(game: str, row: list) -> list:
    tick, ids, choice, state = row
    name, action = stream(game, row)
    reports = [FEATURES[i] for i in ids]
    best = [f(xs) for f, xs in zip((max, max, min, max), zip(*reports, strict=True), strict=True)]
    return [
        tick,
        ("S" if name == "shoot" else "M") + str(action),
        "".join(map(str, reports[choice])),
        "".join(map(str, best)),
        *state[: 11 if game == "tank" else 9],
    ]


def view(t: Record, at: int | None) -> Record:
    """Keep all actions. Sample at most thirteen combat observations in time order."""
    game = t["game"]
    trace = t["trace"]
    sequences: dict[str, list[str]] = {"motion": [], "shoot": []}
    for row in trace:
        name, action = stream(game, row)
        sequences[name].append(chr(65 + action))
    combat = [r for r in trace if game == "tank" or r[3][4] > 0] or trace
    indices = sorted({i * (len(combat) - 1) // 12 for i in range(13)})
    if at is None:
        detail = {"outcome": t["outcome"]}
    else:
        row = trace[at]
        name, action = stream(game, row)
        focus = {
            "tick": row[0],
            "stream": name,
            "chosen": action,
            "reports": ["".join(map(str, FEATURES[x])) for x in row[1]],
            "state": row[3][: 11 if game == "tank" else 9],
        }
        detail = {"focus": focus}
    return {
        "game": game,
        "instruction": TASK[game],
        "difficulty": t["hard"],
        **detail,
        "decisions": len(trace),
        "samples": [sample(game, combat[i]) for i in indices],
        "actions": {name: actions(seq) for name, seq in sequences.items() if seq},
    }


def requests() -> list[Record]:
    instruction = (DATA / "diagnose.txt").read_text(encoding="utf8")
    schema = json.loads((DATA / "diagnose.json").read_text())
    result = []
    for i, (row, meta) in enumerate(zip(dataset(), records(DATA / "index.jsonl"), strict=True)):
        prompt = instruction + encode(view(row["trajectory"], meta["at"]))
        digest = hashlib.sha256(encode([prompt, schema]).encode()).hexdigest()
        result.append({"batch": i, "prompt": prompt, "schema": schema, "sha256": digest})
    return result
