"""Play the paired scenarios and evaluate frozen candidates in the two game engines."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

from .benchmark import DATA, PROBES, H, Record, W, encode, indexed, records, require

Play = Callable[[str, list[int], str, bool], list[Record]]


def arguments(profile: str, method: str, edits: Record, policies: Record, stage: str) -> Record:
    game, hard, family, side = profile.split("-")
    key = game + ("-base" if side == "a" else "-w" + family)
    edit = style = 0
    if method == "GEPA":
        style = {"risk_first": 1, "safety": 2}[edits[method]]
    elif method == "Meta":
        edit = {"path": 1, "aim": 2, "danger": 3}[edits[method]]
    elif method in W:
        key = f"{profile}-{stage}-{method}"
    elif method == "clean":
        key = game + "-base"
    else:
        require(method == "current", "Unknown candidate")
    start = 420 * style
    return {
        "hard": int(hard),
        "h": int(family) if side == "a" and method != "clean" else 0,
        "table": policies[key]["table"][start : start + 420],
        "edit": edit,
    }


@contextmanager
def engine(game: str, profiles: Record, policies: Record) -> Iterator[Play]:
    root = Path(__file__).resolve().parents[3]
    if game == "tank":
        if not shutil.which("node"):
            raise RuntimeError("Tank War replay requires Node.js")
        command = ["node", str(Path(__file__).with_name("tank.mjs"))]
    else:
        command = [sys.executable, "-m", "scripts.system2.game_diagnosis.issac"]
    with subprocess.Popen(command, cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:

        def play(profile: str, seeds: list[int], method: str, log: bool = False) -> list[Record]:
            stage = "train" if seeds == splits[profile.rsplit("-", 1)[0]]["val"] else "fit"
            args = arguments(profile, method, profiles[profile]["edits"], policies, stage)
            if proc.stdin is None or proc.stdout is None:
                raise RuntimeError("Missing game pipes")
            proc.stdin.write(encode(dict(seeds=seeds, log=log, **args)) + "\n")
            proc.stdin.flush()
            result = json.loads(proc.stdout.readline())
            require(len(result) == len(seeds), "Incomplete replay")
            for row in result:
                row["score"] = round(row["score"], 7)
            return result

        splits = indexed("seeds.jsonl", "block")
        try:
            yield play
        finally:
            if proc.stdin:
                proc.stdin.close()


def rebuild() -> list[Record]:
    """Recreate the original row order from the selected seeds and score tables."""
    profiles = indexed("codex-profiles.jsonl", "profile")
    policies = indexed("policies.jsonl.gz", "key")
    index = records(DATA / "index.jsonl")
    groups = defaultdict(list)
    for i, item in enumerate(index):
        groups[item["profile"]].append((i, item["seed"]))
    result: dict[int, Record] = {}
    outcomes: dict[int, str] = {}
    for game in ("tank", "issac"):
        with engine(game, profiles, policies) as play:
            for key, items in groups.items():
                name, hard, _, side = key.split("-")
                if game != name:
                    continue
                seeds = [seed for _, seed in items]
                if side == "a":
                    require(all(t["win"] for t in play(key, seeds, "clean", False)), "Control failed")
                for (i, seed), episode in zip(items, play(key, seeds, "current", True), strict=True):
                    require(
                        not episode["win"] and outcomes.setdefault(seed, episode["outcome"]) == episode["outcome"],
                        "Unmatched failures",
                    )
                    t = dict(game=game, hard=int(hard), **episode)
                    result[i] = {"trajectory": t, "label": "harness" if side == "a" else "weights"}
    return [result[i] for i in range(len(index))]


def check_gate(profile: Record) -> None:
    for side, options in (("harness", H), ("weights", W)):

        def rank(method: str) -> tuple[int, float]:
            return sum(profile["gate"][method]), sum(profile["gate_score"][method])

        best = max(("current", *options), key=rank)
        require(best == profile["locked"][side], "Selection mismatch")
        if best == "current":
            require(profile["test"][side] == profile["test"]["current"], "Changed a retained policy")


def verify_profile(key: str, profile: Record, seeds: Record, play: Play) -> None:
    for method in ("current", *PROBES):
        val = play(key, seeds["val"], method, False)
        evidence = profile["validation"][method]
        require(
            sum(r["win"] for r in val) == evidence["wins"]
            and round(mean(r["score"] for r in val), 6) == evidence["score"],
            f"{key} {method} validation mismatch",
        )
        gate = play(key, seeds["gate"], method, False)
        require(
            [r["win"] for r in gate] == profile["gate"][method]
            and [r["score"] for r in gate] == profile["gate_score"][method],
            f"{key} {method} gate mismatch",
        )
    check_gate(profile)
    for side, method in dict(current="current", **profile["locked"]).items():
        test = play(key, seeds["test"], method, False)
        require([r["win"] for r in test] == profile["test"][side], f"{key} {side} test mismatch")


def replay(backend: str) -> None:
    profiles = indexed(f"{backend}-profiles.jsonl", "profile")
    policies = indexed("policies.jsonl.gz", "key")
    splits = indexed("seeds.jsonl", "block")
    for game in ("tank", "issac"):
        with engine(game, profiles, policies) as play:
            for key, profile in profiles.items():
                if key.startswith(game):
                    verify_profile(key, profile, splits[key.rsplit("-", 1)[0]], play)


def adaptive_validation(backend: str) -> int:
    """Stop after the harness probes when their measured gain reaches the threshold."""
    from .benchmark import escalate

    profiles = indexed(f"{backend}-profiles.jsonl", "profile")
    policies = indexed("policies.jsonl.gz", "key")
    splits = indexed("seeds.jsonl", "block")
    episodes = 0
    for game in ("tank", "issac"):
        with engine(game, profiles, policies) as play:
            for key, profile in profiles.items():
                if not key.startswith(game):
                    continue
                seeds = splits[key.rsplit("-", 1)[0]]["val"]
                measured: Record = {}
                for method in ("current", *H, *W):
                    if method in W and not escalate(measured):
                        break
                    results = play(key, seeds, method, False)
                    wins = sum(r["win"] for r in results)
                    require(wins == profile["validation"][method]["wins"], f"{key} {method} win count changed")
                    measured[method] = {"wins": wins}
                    episodes += len(results)
    return episodes
