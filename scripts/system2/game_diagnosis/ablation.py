"""Evaluate the same component recommendations at a single state and on fresh games."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from math import exp, fsum
from pathlib import Path

from .benchmark import DATA, EDITS, GAMES, Record, dataset, encode, indexed, records, requests, require, sample, stream
from .pipeline import MARGIN, RESULTS, validate_answer
from .replay import Play, engine, policy, scenario

ROOT = DATA.parent / "comparison"
LABELER = (
    "Use only this pre-decision observation. Never call tools. Choose the single best action for this one "
    "stream and tick. Return a zero-based candidate index as a string. You have no known-good policy. "
    "The report for a candidate can be inaccurate. A four-digit report encodes route progress 0-6, "
    "aim 0-4, danger 0-2 (lower is better), hit opportunity 0-3. Previous rows, if present, are "
    "[tick, action, chosen report, best value of each field across options, public state...]. "
    "The current reports are in candidate index order.\n"
)
REFERENCE = (
    ". Use this as a valid action for comparison. You still need to recommend a component and "
    "three distinct edits. Do not assume which component changed."
)


def prompts() -> tuple[dict[str, Record], list[dict[str, str]]]:
    """Deduplicate model calls, including views shared by controls and interventions."""
    jobs: dict[str, Record] = {}
    mapping = []
    instructions = (DATA / "diagnose.txt").read_text().splitlines()
    for job, m, event, row in zip(
        requests(), records(DATA / "index.jsonl"), records(DATA / "events.jsonl"), dataset(), strict=True
    ):
        obs = json.loads(job["prompt"].rsplit("\n", 1)[-1])
        focus = obs["focus"]
        del focus["chosen"]
        game = obs["game"]
        prior = [sample(game, r) for r in row["trajectory"]["trace"][: m["at"]] if r[0] < focus["tick"]][-4:]
        view = {"instruction": obs["instruction"], "difficulty": obs["difficulty"], "prior": prior, "focus": focus}
        text = LABELER + instructions[2 if game == "tank" else 3].split(" path ")[0] + "\n" + encode(view)
        schema = {
            "type": "object",
            "properties": {"action": {"type": "string", "enum": [str(i) for i in range(len(focus["reports"]))]}},
            "required": ["action"],
            "additionalProperties": False,
        }
        matched = (
            job["prompt"]
            + "\nReference action for focus (zero-based index in that stream): "
            + str(event["target"])
            + REFERENCE
        )
        keys = {}
        for name, prompt, fmt in (("matched", matched, job["schema"]), ("labeler", text, schema)):
            key = name + "-" + hashlib.sha256(encode([prompt, fmt]).encode()).hexdigest()[:22]
            payload = {"key": key, "prompt": prompt, "schema": fmt}
            require(jobs.setdefault(key, payload) == payload, "Request collision")
            keys[name] = key
        mapping.append(keys)
    return jobs, mapping


def measure(scores: list[float], target: int) -> Record:
    order = sorted(range(len(scores)), key=lambda k: -scores[k])
    masses = [exp(s - scores[order[0]]) for s in scores]
    return {"action": order[0], "rank": 1 + order.index(target), "p": masses[target] / fsum(masses)}


def rules(values: Record, target: int, answer: Record) -> dict[str, str]:
    edits = validate_answer(answer)
    probes = {k: measure(values[k], target) for k in edits}
    before = measure(values["current"], target)
    best = max(edits, key=lambda k: probes[k]["p"])
    ranked = min(edits, key=lambda k: (probes[k]["rank"], -probes[k]["p"]))
    direct = answer["part"] == "harness"
    return {
        "direct": best if direct else "sft",
        "first": edits[0] if direct else "sft",
        "prob": best if probes[best]["p"] - before["p"] > MARGIN else "sft",
        "rank": ranked if probes[ranked]["rank"] < before["rank"] else "sft",
        "top1": ranked if probes[ranked]["rank"] == 1 else "sft",
    }


def score_vectors(ids: list[int], event: Record, active: list[float], clean: list[float], sft: list[float]) -> Record:
    result = {k: [active[i] for i in v] for k, v in event["variants"].items()}
    for key, table, start in (
        ("current", active, 0),
        ("risk_first", active, 420),
        ("safety", active, 840),
        ("sft", sft, 0),
        ("clean", clean, 0),
    ):
        result[key] = [table[i + start] for i in ids]
    return result


def interventions(
    values: Record, ref: int, current: int, matched: Record, blind: Record, predicted: int
) -> dict[str, str]:
    selected = rules(values, ref, matched)
    original = rules(values, ref, blind)
    selected["base"] = "current"
    selected["always_sft"] = "sft"
    selected["blind"] = original["direct"]
    selected["fixed_direct"] = rules(values, ref, {**blind, "part": matched["part"]})["direct"]
    for rule in ("prob", "top1", "rank"):
        selected["blind_" + rule] = original[rule]
    # The independent action call sees no reference, current choice or subsequent action.
    predicted_edits = rules(values, predicted, blind)
    for rule in ("direct", "prob", "top1"):
        selected["pred_" + rule] = "current" if predicted == current else predicted_edits[rule]
    return selected


def rollout_bank(path: Path) -> Record:
    by_profile = {}
    seen = set()
    for item in records(path):
        profile = item["profile"]
        seeds = item["seeds"]
        require(profile not in by_profile and len(set(seeds)) == len(seeds) == 38, "Invalid scenario bank")
        require(not set(seeds).intersection(item["train_seeds"]), "Overlapping training seeds")
        require(set(item["wins"]) == {"current", "sft", *EDITS}, "Incomplete intervention bank")
        require(all(len(v) == 38 and set(v) <= {0, 1} for v in item["wins"].values()), "Malformed wins")
        if profile.endswith("-a"):
            seen.update(seeds[6:])
        by_profile[profile] = item
    require(len(seen) == 512 and len(by_profile) == 32, "Unexpected test set")
    for p, r in by_profile.items():
        require(r["seeds"] == by_profile[p[:-1] + "a"]["seeds"], "Unpaired scenarios")
        require(seen.isdisjoint(r["seeds"][:6] + r["train_seeds"]), "Leakage between splits")
    return by_profile


def replay_profile(play: Play, profile: str, active: list[float], trial: Record) -> int:
    """Apply interventions from episode start with one fixed observation or head change."""
    count = 0
    for name, wins in trial["wins"].items():
        start = {"risk_first": 420, "safety": 840}.get(name, 0)
        table = trial["sft_table"] if name == "sft" else active[start : start + 420]
        edit = {"path": 1, "aim": 2, "danger": 3}.get(name, 0)
        games = play(scenario(profile, trial["seeds"], table, edit))
        require([r["win"] for r in games] == wins, f"Replay mismatch for {profile} {name}")
        count += len(games)
    return count


def replay_games() -> int:
    bank = rollout_bank(ROOT / "rollouts.jsonl")
    policies = indexed("policies.jsonl.gz", "key")
    count = 0
    for game in GAMES:
        with engine(game) as play:
            for key, r in bank.items():
                if key.startswith(game + "-"):
                    count += replay_profile(play, key, policies[policy(key)]["table"], r)
    return count


def compare(bank: str, answers: Path, other: Path | None = None) -> list[Record]:
    """Score actions before reading wins. The test seeds never enter a recommendation."""
    policies = indexed("policies.jsonl.gz", "key")
    rollouts = rollout_bank(ROOT / "rollouts.jsonl")
    jobs, mapping = prompts()
    responses = records(answers)
    teachers = responses if other is None else records(other)
    seen: Record = {}
    out = []
    inputs = zip(
        dataset(),
        records(DATA / "index.jsonl"),
        records(DATA / "events.jsonl"),
        records(RESULTS / f"{bank}-votes.jsonl"),
        mapping,
        responses,
        teachers,
        strict=True,
    )
    for i, (row, meta, event, old, keys, response, teacher) in enumerate(inputs):
        require(
            old["batch"] == response["batch"] == teacher["batch"] == i and keys == response["keys"] == teacher["keys"],
            "Changed prompt or order",
        )
        for k, key in keys.items():
            answer = (teacher if k == "labeler" else response)[k]
            require(key in jobs and seen.setdefault(key, answer) == answer, "Inconsistent duplicate")
        profile = meta["profile"]
        r = rollouts[profile] if row["label"] != "none" else {}
        idx = r["seeds"][:6].index(meta["seed"]) if row["label"] != "none" else -1
        t = row["trajectory"]
        game = t["game"]
        focus = t["trace"][meta["at"]]
        _, ids, current, _ = focus
        ref = event["target"]
        predicted = int(teacher["labeler"]["action"])
        require(0 <= predicted < len(ids), "Out-of-range action")
        info = {
            "batch": i,
            "game": game,
            "seed": meta["seed"],
            "block": profile[:-2],
            "stream": stream(game, focus)[0],
            "label": row["label"],
            "target": ref,
            "predicted": predicted,
            "current": current,
        }
        if idx < 0:
            out.append({**info, "method": "control", "flag": int(current != predicted)})
            continue
        values = score_vectors(
            ids, event, policies[policy(profile)]["table"], policies[game + "-base"]["table"], r["sft_table"]
        )
        require(measure(values["current"], ref)["action"] == current != ref, "Unexpected focal choice")
        edits = interventions(values, ref, current, response["matched"], old["answer"], predicted)
        for method, edit in edits.items():
            after = measure(values[edit], ref)
            restored = measure(values["clean"], ref) if edit == "sft" else after
            wins = r["wins"][edit]
            out.append(
                {
                    **info,
                    "method": method,
                    "edit": edit,
                    "local": int(after["action"] == ref),
                    "oracle": int(restored["action"] == ref),
                    "original": wins[idx],
                    "new": sum(wins[6:]),
                    "rank": after["rank"],
                    "gain": after["p"] - measure(values["current"], ref)["p"],
                }
            )
    require(len(seen) == len(jobs), "Incomplete requests")
    return out


def summaries(rows: list[Record]) -> list[Record]:
    output = []
    for game in ("both", *GAMES):
        cases = [r for r in rows if game in ("both", r["game"])]
        for name in sorted({r["method"] for r in cases} - {"control"}):
            group = [r for r in cases if r["method"] == name]
            counts = Counter(r["edit"] for r in group)
            output.append(
                {
                    "game": game,
                    "method": name,
                    "n": len(group),
                    "local": sum(r["local"] for r in group),
                    "oracle": sum(r["oracle"] for r in group),
                    "original": sum(r["original"] for r in group),
                    "new": sum(r["new"] for r in group),
                    "new_rate": sum(r["new"] for r in group) / (32 * len(group)),
                    "sft": counts["sft"],
                    "unchanged": counts["current"],
                }
            )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("requests", "cases", "results", "verify", "replay"))
    parser.add_argument("--bank", choices=("codex", "api"), default="codex")
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--other-labels", type=Path)
    args = parser.parse_args()
    if args.action == "replay":
        print(f"Verified {replay_games()} complete games")
        return
    if args.action == "requests":
        rows = list(prompts()[0].values())
    else:
        rows = compare(args.bank, args.answers or ROOT / f"{args.bank}.answers.jsonl", args.other_labels)
        if args.action != "cases":
            rows = summaries(rows)
        if args.action == "verify":
            require(rows == records(ROOT / f"{args.bank}.summary.jsonl"), "Summary mismatch")
            print("Matched 288 cases and 512 new scenarios")
            return
    for row in rows:
        print(encode(row))


if __name__ == "__main__":
    main()
