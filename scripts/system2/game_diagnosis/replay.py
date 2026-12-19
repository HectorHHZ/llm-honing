"""Reconstruct paired episodes and evaluate temporary edits before the focal action."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .benchmark import DATA, GAMES, LABELS, Record, encode, indexed, records, require

Play = Callable[[int, str, int], Record]


def policy(profile: str) -> str:
    game, _, family, side = profile.split("-")
    return game + ("-w" + family if side == "b" else "-base")


@contextmanager
def engine(game: str, policies: Record) -> Iterator[Play]:
    root = Path(__file__).resolve().parents[3]
    if game == "tank":
        if not shutil.which("node"):
            raise RuntimeError("Tank War replay requires Node.js")
        command = ["node", str(Path(__file__).with_name("tank.mjs"))]
    else:
        command = [sys.executable, "-m", "scripts.system2.game_diagnosis.issac"]
    with subprocess.Popen(command, cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:

        def play(seed: int, profile: str, at: int) -> Record:
            _, hard, family, side = profile.split("-")
            args = {
                "seeds": [seed],
                "log": True,
                "hard": int(hard),
                "h": int(family) if side == "a" else 0,
                "edit": 0,
                "table": policies[policy(profile)]["table"][:420],
                "inspect_at": at,
            }
            if proc.stdin is None or proc.stdout is None:
                raise RuntimeError("Missing game pipes")
            proc.stdin.write(encode(args) + "\n")
            proc.stdin.flush()
            (row,) = json.loads(proc.stdout.readline())
            row["score"] = round(row["score"], 7)
            return row

        try:
            yield play
        finally:
            if proc.stdin:
                proc.stdin.close()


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
        with engine(game, policies) as play:
            for i, m in enumerate(index):
                key, seed, at = m["profile"], m["seed"], m["at"]
                name, hard, _, side = key.split("-")
                if game != name:
                    continue
                current = play(seed, key, at)
                clean = current.copy() if side == "c" else play(seed, key[:-1] + "c", at)
                events[i] = align(current, clean, at, side == "c")
                rows[i] = {"trajectory": dict(game=game, hard=int(hard), **current), "label": LABELS[side]}
    return [rows[i] for i in range(len(index))], [events[i] for i in range(len(index))]
