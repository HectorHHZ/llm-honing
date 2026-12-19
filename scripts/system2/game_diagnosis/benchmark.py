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
DATA_SHA = "1dcfae06c4fe796e3d5bf55c5de95d6e6113cf85d2aee671917df93ac340b9c5"
GAMES = ("tank", "issac")
SIDES = ("harness", "weights")
H = ("GEPA", "Meta")
W = ("SFT", "GRPO")
PROBES = (*H, *W)
MODES = ("Pure", "H", "W", "Full", "All4", "Adaptive")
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
    pairs = defaultdict(list)
    for row, meta in zip(rows, index, strict=True):
        game, hard, _, side = meta["profile"].split("-")
        t = row["trajectory"]
        require(row["label"] == {"a": "harness", "b": "weights"}[side], "Label mismatch")
        require(t["game"] == game and t["hard"] == int(hard) and not t["win"], "Scenario mismatch")
        pairs[meta["seed"]].append((row["label"], t["outcome"]))
    require(
        len(pairs) == 96
        and all(len(v) == 2 and {s for s, _ in v} == set(SIDES) and v[0][1] == v[1][1] for v in pairs.values()),
        "Invalid matched pairs",
    )
    counts = Counter(x["profile"] for x in index)
    require(len(counts) == 32 and set(counts.values()) == {6}, "Unbalanced profiles")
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


def view(t: Record) -> Record:
    """Keep all actions. Sample at most thirteen combat observations in time order."""
    game = t["game"]
    trace = t["trace"]
    sequences: dict[str, list[str]] = {"motion": [], "shoot": []}
    for row in trace:
        name, action = stream(game, row)
        sequences[name].append(chr(65 + action))
    combat = [r for r in trace if game == "tank" or r[3][4] > 0] or trace
    indices = sorted({i * (len(combat) - 1) // 12 for i in range(13)})
    return {
        "game": game,
        "instruction": TASK[game],
        "difficulty": t["hard"],
        "outcome": t["outcome"],
        "decisions": len(trace),
        "samples": [sample(game, combat[i]) for i in indices],
        "actions": {name: actions(seq) for name, seq in sequences.items() if seq},
    }


def escalate(validation: Record) -> bool:
    """Ask for the weight probes when neither harness edit adds two wins in twenty."""
    return max(validation[m]["wins"] for m in H) - validation["current"]["wins"] < 2


def probes(mode: str, validation: Record, plan: Record) -> tuple[str, ...]:
    if mode == "Adaptive":
        return PROBES if escalate(validation) else H
    if mode == "Full":
        require(plan["H"] in H and plan["W"] in W, "Invalid plan")
        return plan["H"], plan["W"]
    return {"plan": (), "Pure": (), "H": H, "W": W, "All4": PROBES}[mode]


def prompt(mode: str, views: dict[str, Record], validation: dict[str, Record], plans: dict[str, Record]) -> str:
    """The scorer's labels, gate and holdout vectors stay outside this function."""
    payload = {}
    for game in GAMES:
        v = validation[game]
        selected = probes(mode, v, plans[game])
        evidence = {k: v[k] for k in ("current", *selected)} if selected else None
        payload[game] = {"record": views[game], "validation": evidence}
    prefix = "plan" if mode == "plan" else "diagnose"
    return (DATA / f"{prefix}.txt").read_text(encoding="utf8") + encode(payload)
