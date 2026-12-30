"""Run a judge on two independent games. The judge can stop each game separately."""

from __future__ import annotations

import gzip
import json
import random
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from ..benchmark import DATA, GAMES, SIDES, Record, dataset, encode, records, require, view

HERE = Path(__file__).with_name("data")
TOOLS = ("GEPA", "Meta", "SFT", "GRPO", "WSP")
METHODS = {"Pure": (), "H": TOOLS[:2], "W": TOOLS[2:], "Full": TOOLS}
Judge = Callable[[str, Record], Record]


def load(name: str) -> Any:
    path = HERE / name
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def batches() -> Iterator[Record]:
    rows = dataset()
    meta = records(DATA / "index.jsonl")
    pairs = load("pairs.json")
    expected = [i for i, row in enumerate(rows, 1) if row["label"] in SIDES]
    require(sorted(i for pair in pairs for i in pair) == expected, "Missing or repeated failure")
    for pair in pairs:
        batch = {}
        for game, i in zip(GAMES, pair, strict=True):
            row = rows[i - 1]
            require(row["trajectory"]["game"] == game, "Wrong game in pair")
            batch[game] = {
                "row": i,
                "label": row["label"],
                "profile": meta[i - 1]["profile"],
                "record": view(row["trajectory"], None),
            }
        yield batch


def request(
    method: str,
    number: int,
    batch: Record,
    history: Record,
    catalog: Record,
    *,
    pilot_prompt: str | None = None,
    cap: int = 5,
    exclude: tuple[str, ...] = (),
) -> tuple[str, Record]:
    payload, properties = {}, {}
    for game, seen in history.items():
        menu = list(TOOLS)
        seed = 23450 + number * 2 + GAMES.index(game) if pilot_prompt is None else 14450 + 4 * number + ord(game)
        random.Random(seed).shuffle(menu)
        remaining = [
            t for t in menu if t in METHODS[method] and t not in seen and t not in exclude and len(seen) < cap
        ]
        bank = catalog[batch[game]["profile"]]
        evidence = {t: bank[t] for t in ["current", *seen]} if seen else None
        payload[game] = {"record": batch[game]["record"], "validation": evidence, "remaining": remaining}
        properties[game] = {"type": "string", "enum": [*SIDES, *remaining]}
    schema = {"type": "object", "properties": properties, "required": list(payload), "additionalProperties": False}
    prefix = (HERE / "prompt.txt").read_text(encoding="utf8") if pilot_prompt is None else pilot_prompt
    return prefix + encode(payload), schema


def diagnose(
    method: str,
    number: int,
    batch: Record,
    catalog: Record,
    judge: Judge,
    *,
    pilot_prompt: str | None = None,
    cap: int = 5,
    exclude: tuple[str, ...] = (),
) -> list[Record]:
    """The callback only gets the prompt and response schema. A label ends the game."""
    require(0 <= cap <= len(TOOLS) and set(exclude) <= set(TOOLS), "Invalid probe budget")
    history: dict[str, list[str]] = {g: [] for g in batch}
    results = []
    while history:
        prompt, schema = request(
            method, number, batch, history, catalog, pilot_prompt=pilot_prompt, cap=cap, exclude=exclude
        )
        options = {g: prop["enum"].copy() for g, prop in schema["properties"].items()}
        answer = judge(prompt, schema)
        require(isinstance(answer, dict) and answer.keys() == history.keys(), "Expected all active games only")
        for game, action in answer.items():
            require(action in options[game], f"Unavailable action for {game}")
            if action in SIDES:
                case = batch[game]
                results.append(
                    {
                        "method": method,
                        "batch": number,
                        "game": game,
                        "row": case["row"],
                        "pred": action,
                        "correct": int(case["label"] == action),
                        "probes": history.pop(game),
                    }
                )
            else:
                history[game].append(action)
    return results
