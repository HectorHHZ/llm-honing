"""Compare retrospective diagnoses with and without a supplied reference."""

from __future__ import annotations

import argparse
from collections import Counter
from math import isfinite
from pathlib import Path

from .ablation import ROOT, measure, rollout_bank, rules, score_vectors
from .benchmark import DATA, EDITS, GAMES, Record, dataset, encode, indexed, records, require
from .locate import RUN, location, probes, proposal, responses
from .paired import interval
from .replay import engine, policy, scenario

UPDATES = ("old_sft", "sft", "grpo")
RULES = ("first", "direct", "prob", "rank", "top1")


def fixtures(root: Path) -> dict[str, Record]:
    """Verify both intervention sides and the separation of all test maps."""
    old = rollout_bank(ROOT / "rollouts.jsonl")
    trial_rows = records(root / "episodes.jsonl")
    head_rows = records(root / "heads.jsonl")
    heads = {r["profile"]: r for r in head_rows}
    trials = {r["profile"]: r for r in trial_rows}
    require(
        len(trial_rows) == len(head_rows) == 32 and trials.keys() == heads.keys() == old.keys(), "Profile mismatch"
    )
    reserved = {s for r in old.values() for s in r["seeds"] + r["train_seeds"]}
    for profile, r in trials.items():
        head = heads[profile]
        reserved.update(head["train_seeds"])
        seeds = r["seeds"]
        g, d, k, _ = profile.split("-")
        start = 70000000 + GAMES.index(g) * 1000000 + int(d) * 100000 + int(k) * 1000
        prev = old[profile]
        require(seeds == prev["seeds"][:6] + list(range(start, start + 32)), "Test map mismatch")
        require(set(r["wins"]) == {"current", *EDITS, *UPDATES}, "Missing policy")
        for name, wins in r["wins"].items():
            require(len(wins) == 38 and set(wins) <= {0, 1}, "Invalid game outcomes")
            if name not in ("sft", "grpo"):
                prior = prev["wins"]["sft" if name == "old_sft" else name]
                require(wins[:6] == prior[:6], "Changed original outcomes")
        r["tables"] = {"old_sft": prev["sft_table"], "sft": head["sft"], "grpo": head["grpo"]}
        require(all(len(t) == 420 and all(map(isfinite, t)) for t in r["tables"].values()), "Bad head")
    fresh = {s for r in trials.values() for s in r["seeds"][6:]}
    require(len(fresh) == 512 and fresh.isdisjoint(reserved), "Leaked map")
    return trials


def replay(root: Path) -> int:
    tables = indexed("policies.jsonl.gz", "key")
    trials = fixtures(root)
    total = 0
    for g in GAMES:
        with engine(g) as play:
            for profile, r in trials.items():
                if not profile.startswith(g + "-"):
                    continue
                active = tables[policy(profile)]["table"]
                for name, wins in r["wins"].items():
                    offset = {"risk_first": 420, "safety": 840}.get(name, 0)
                    table = r["tables"].get(name, active[offset : offset + 420])
                    edit = {"path": 1, "aim": 2, "danger": 3}.get(name, 0)
                    outcomes = play(scenario(profile, r["seeds"], table, edit))
                    require([v["win"] for v in outcomes] == wins, f"Wrong outcomes for {profile} {name}")
                    total += len(outcomes)
    return total


def blind_choices(trace: list, answer: Record, probe: Record, active: list[float]) -> dict[str, str]:
    """Use one current trace, the LLM answer and temporary edits. No reference is available."""
    at, alt = location(trace, answer)
    require(at == probe["at"], "Wrong probe location")
    vote = proposal(answer)
    if at < 0:
        require(not probe["variants"], "Unexpected probe")
        return dict.fromkeys((*RULES, "harness_first", "harness_best"), "current")
    _, ids, current, _ = trace[at]
    variants = probe["variants"]
    require(
        set(variants) == {"path", "aim", "danger"} and all(len(v) == len(ids) for v in variants.values()), "Bad probe"
    )
    values = score_vectors(ids, probe, active, active, active)
    require(measure(values["current"], alt)["action"] == current, "Inconsistent current policy")
    choices = rules(values, alt, vote)
    harness = rules(values, alt, {**vote, "part": "harness"})
    return {**choices, "harness_first": harness["first"], "harness_best": harness["direct"]}


def expand(blind: dict[str, str], known: dict[str, str]) -> dict[str, str]:
    edits = {"base": "current", "harness_first": blind["harness_first"], "harness_best": blind["harness_best"]}
    for update in UPDATES:
        edits["always_" + update] = update
        for variant, choices in (("blind", blind), ("known", known)):
            for rule in RULES:
                edit = choices[rule]
                edits[f"{variant}_{rule}_{update}"] = update if edit == "sft" else edit
    return edits


def outcomes(info: Record, trial: Record, values: Record, edits: dict[str, str]) -> list[Record]:
    idx = trial["seeds"][:6].index(info["seed"])
    target = info["target"]
    out = []
    for method, edit in edits.items():
        wins = trial["wins"][edit]
        part = "weights" if edit in UPDATES else "harness" if edit in EDITS else "none"
        out.append(
            {
                **info,
                "method": method,
                "edit": edit,
                "part": part,
                "correct": int(part == info["label"]),
                "local": int(measure(values[edit], target)["action"] == target),
                "original": wins[idx],
                "new": sum(wins[6:]),
            }
        )
    return out


def compare(bank: str, root: Path = RUN) -> list[Record]:
    tables = indexed("policies.jsonl.gz", "key")
    tests = fixtures(root)
    items = zip(
        dataset(),
        records(DATA / "index.jsonl"),
        records(DATA / "events.jsonl"),
        responses(root / f"{bank}.answers.jsonl"),
        records(root / f"{bank}.probes.jsonl"),
        records(ROOT / f"{bank}.answers.jsonl"),
        strict=True,
    )
    out = []
    for i, (row, meta, event, ans, probe, previous) in enumerate(items):
        require(i == probe["batch"] == previous["batch"], "Order mismatch")
        trace = row["trajectory"]["trace"]
        profile = meta["profile"]
        active = tables[policy(profile)]["table"]
        blind = blind_choices(trace, ans, probe, active)
        at, alt = location(trace, ans)
        info = {
            "batch": i,
            "game": row["trajectory"]["game"],
            "seed": meta["seed"],
            "block": profile[:-2],
            "label": row["label"],
            "flag": int(ans["flag"] == "yes"),
            "at": at,
            "alternative": alt,
            "valid": int(at >= 0),
        }
        if row["label"] == "none":
            out.append({**info, "method": "control"})
            continue
        ref = meta["at"]
        target = event["target"]
        info.update(
            reference_at=ref,
            target=target,
            exact=int(at == ref),
            early=int(0 <= at <= ref),
            exact_action=int(at == ref and alt == target),
        )
        trial = tests[profile]
        ids = trace[ref][1]
        values = score_vectors(ids, event, active, active, active)
        values.update({k: [t[j] for j in ids] for k, t in trial["tables"].items()})
        known = rules(values, target, previous["matched"])
        out.extend(outcomes(info, trial, values, expand(blind, known)))
    return out


def summary(rows: list[Record]) -> list[Record]:
    out = []
    for game in ("both", *GAMES):
        subset = [r for r in rows if game in ("both", r["game"])]
        for name in sorted({r["method"] for r in subset}):
            group = [r for r in subset if r["method"] == name]
            fields = ["flag", "valid"]
            item: Record = {"game": game, "method": name, "n": len(group)}
            if name != "control":
                fields.extend(["exact", "early", "exact_action", "correct", "local", "original", "new"])
                item["new_rate"] = sum(r["new"] for r in group) / (32 * len(group))
                item.update(Counter(r["part"] for r in group))
            item.update({k: sum(r[k] for r in group) for k in fields})
            out.append(item)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cases", "results", "interval", "verify", "replay", "probes"))
    parser.add_argument("--root", type=Path, default=RUN)
    parser.add_argument("--bank", choices=("codex", "api"), default="codex")
    parser.add_argument("--method", default="blind_prob_sft")
    parser.add_argument("--baseline", default="blind_first_sft")
    args = parser.parse_args()
    if args.action == "replay":
        print(f"Verified {replay(args.root)} games")
        return
    if args.action == "probes":
        rows = probes(args.root / f"{args.bank}.answers.jsonl")
    else:
        rows = compare(args.bank, args.root)
    if args.action == "interval":
        rows = [
            interval(rows, g, args.method, args.baseline, k)
            for g in ("both", *GAMES)
            for k in ("local", "original", "new")
        ]
    if args.action in ("verify", "results"):
        rows = summary(rows)
    if args.action == "verify":
        require(rows == records(args.root / f"{args.bank}.summary.jsonl"), "Unexpected results")
        print("Verified 288 full records, 192 failures, 96 controls and 512 fresh scenarios")
        return
    for r in rows:
        print(encode(r))


if __name__ == "__main__":
    main()
