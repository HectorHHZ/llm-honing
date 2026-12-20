"""Reconstruct paired episodes and evaluate temporary edits before the focal action."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .benchmark import DATA, GAMES, LABELS, Record, dataset, encode, indexed, records, require

Play = Callable[[Record], list[Record]]


def policy(profile: str) -> str:
    game, _, family, side = profile.split("-")
    return game + ("-w" + family if side == "b" else "-base")


@contextmanager
def engine(game: str) -> Iterator[Play]:
    root = Path(__file__).resolve().parents[3]
    if game == "tank":
        if not shutil.which("node"):
            raise RuntimeError("Tank War replay requires Node.js")
        command = ["node", str(Path(__file__).with_name("tank.mjs"))]
    else:
        command = [sys.executable, "-m", "scripts.system2.game_diagnosis.issac"]
    with subprocess.Popen(command, cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:

        def play(args: Record) -> list[Record]:
            if proc.stdin is None or proc.stdout is None:
                raise RuntimeError("Missing game pipes")
            proc.stdin.write(encode(args) + "\n")
            proc.stdin.flush()
            result: list[Record] = json.loads(proc.stdout.readline())
            require(len(result) == len(args["seeds"]), "Missing episodes")
            return result

        try:
            yield play
        finally:
            if proc.stdin:
                proc.stdin.close()


def scenario(profile: str, seeds: list[int], table: list[float], edit: int = 0) -> Record:
    _, hard, family, side = profile.split("-")
    return {
        "seeds": seeds,
        "hard": int(hard),
        "h": int(family) if side == "a" else 0,
        "edit": edit,
        "table": table[:420],
    }


def inspect(play: Play, policies: Record, seed: int, profile: str, at: int) -> Record:
    params = scenario(profile, [seed], policies[policy(profile)]["table"])
    (row,) = play(dict(params, log=True, inspect_at=at))
    row["score"] = round(row["score"], 7)
    return row


def align(current: Record, clean: Record, at: int, control: bool) -> Record:
    """Match the physical state and all earlier choices, including same-tick motion."""
    trace = current["trace"]
    reference = clean["trace"]
    require(clean["win"] == 1 and current["win"] == int(control), "Unexpected outcome")
    require(current["state_key"] == clean["state_key"], "State mismatch")
    require(all(trace[j][2] == reference[j][2] for j in range(at)), "Earlier divergence")
    tick, ids, chosen, state = trace[at]
    time, original, target, public = reference[at]
    require(tick == time and public == state and len(ids) == len(original), "Different decision")
    require((chosen == target) == control, "Wrong focal index")
    variants = current.pop("variants")
    require(all(len(v) == len(ids) for v in variants.values()), "Action set changed")
    return {"state_key": current.pop("state_key"), "target": target, "original": original, "variants": variants}


def rebuild() -> tuple[list[Record], list[Record]]:
    policies = indexed("policies.jsonl.gz", "key")
    index = records(DATA / "index.jsonl")
    rows: dict[int, Record] = {}
    events: dict[int, Record] = {}
    for game in GAMES:
        with engine(game) as play:
            for i, m in enumerate(index):
                key, seed, at = m["profile"], m["seed"], m["at"]
                name, hard, _, side = key.split("-")
                if game != name:
                    continue
                current = inspect(play, policies, seed, key, at)
                clean = current.copy() if side == "c" else inspect(play, policies, seed, key[:-1] + "c", at)
                events[i] = align(current, clean, at, side == "c")
                rows[i] = {"trajectory": dict(game=game, hard=int(hard), **current), "label": LABELS[side]}
    return [rows[i] for i in range(len(index))], [events[i] for i in range(len(index))]


# V8 and libm differ in the last bits of sin/cos on x86 Linux and arm64 macOS.
# Pin the complete ordered sequence for each engine. align still requires exact
# equality of the two native state hashes in every pair on the running engine.
LINUX_KEYS = {
    "tank": "f96cd97f3a9952fb42c27aa85707d2a154992887ac35d7ce008bf155e6a168f9",
    "issac": "a1378a40639885f0d82449cfb9390b532e921f61926e6f410ca274465e14c39f",
}


def validate_replay(rows: list[Record], events: list[Record]) -> list[Record]:
    expected = dataset()
    frozen = records(DATA / "events.jsonl")
    require(
        hashlib.sha256((DATA / "events.jsonl").read_bytes()).hexdigest()
        == "890adb1bc024d9f4d8a9781b700eca47d244a96319bcdb5ff4c5553684ce34a1",
        "Events checksum mismatch",
    )
    for game in GAMES:
        indices = [i for i, r in enumerate(expected) if r["trajectory"]["game"] == game]
        keys = [events[i]["state_key"] for i in indices]
        digest = hashlib.sha256("\n".join(keys).encode()).hexdigest()
        require(
            keys == [frozen[i]["state_key"] for i in indices] or digest == LINUX_KEYS[game],
            "Native state digest mismatch",
        )
    for row, original, actual, event in zip(rows, expected, events, frozen, strict=True):
        require({**actual, "state_key": event["state_key"]} == event, "Native event mismatch")
        if row == original or original["trajectory"]["game"] != "tank":
            continue
        for step, ref in zip(row["trajectory"]["trace"], original["trajectory"]["trace"], strict=True):
            for angle in (2, 5):
                if abs(step[3][angle]) == abs(ref[3][angle]) == 180:
                    step[3][angle] = ref[3][angle]
    require(rows == expected, "Native replay mismatch")
    return expected
