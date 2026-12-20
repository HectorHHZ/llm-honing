"""Explore outcomes of applying the existing recommendations on winning controls."""

from __future__ import annotations

import argparse
from pathlib import Path

from .benchmark import DATA, EDITS, GAMES, Record, dataset, encode, indexed, records, require
from .full import RULES, blind_choices, fixtures
from .locate import RUN, responses
from .replay import engine, scenario


def replay_controls(root: Path) -> list[Record]:
    """Use the clean controls' own current heads. Preference fitting is independent of the harness."""
    tables = indexed("policies.jsonl.gz", "key")
    trials = fixtures(root)
    controls = [(i, m) for i, m in enumerate(records(DATA / "index.jsonl")) if m["profile"].endswith("-c")]
    out = []
    for game in GAMES:
        base = tables[game + "-base"]["table"]
        fitted = {
            tuple(t["tables"]["sft"]) for p, t in trials.items() if p.startswith(game + "-") and p.endswith("-a")
        }
        require(len(fitted) == 1, "Expected the same preference fit for identical current scores")
        sft = list(fitted.pop())
        with engine(game) as play:
            for i, m in controls:
                if not m["profile"].startswith(game + "-"):
                    continue
                wins = {}
                for name in ("current", *EDITS, "sft"):
                    start = {"risk_first": 420, "safety": 840}.get(name, 0)
                    table = sft if name == "sft" else base[start : start + 420]
                    change = {"path": 1, "aim": 2, "danger": 3}.get(name, 0)
                    (row,) = play(scenario(m["profile"], [m["seed"]], table, change))
                    wins[name] = row["win"]
                require(wins["current"] == 1, "Control must win")
                out.append({"batch": i, "wins": wins})
    return sorted(out, key=lambda r: r["batch"])


def cases(bank: str, root: Path = RUN) -> list[Record]:
    tables = indexed("policies.jsonl.gz", "key")
    outcomes = records(root / "controls.jsonl")
    wins = {r["batch"]: r["wins"] for r in outcomes}
    require(len(outcomes) == len(wins) == 96, "Missing controls")
    answers = responses(root / f"{bank}.answers.jsonl")
    probes = records(root / f"{bank}.probes.jsonl")
    out = []
    for i, (r, a, p) in enumerate(zip(dataset(), answers, probes, strict=True)):
        if r["label"] != "none":
            continue
        game = r["trajectory"]["game"]
        choices = blind_choices(r["trajectory"]["trace"], a, p, tables[game + "-base"]["table"])
        require(p["batch"] == i and wins[i]["current"] == 1, "Control mismatch")
        for method in RULES:
            edit = choices[method]
            out.append(
                {
                    "batch": i,
                    "game": game,
                    "method": method,
                    "flag": int(a["flag"] == "yes"),
                    "edit": edit,
                    "changed": int(edit != "current"),
                    "lost_win": 1 - wins[i][edit],
                }
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "cases"))
    parser.add_argument("--bank", choices=("codex", "api"), default="codex")
    args = parser.parse_args()
    for record in replay_controls(RUN) if args.action == "replay" else cases(args.bank):
        print(encode(record))
