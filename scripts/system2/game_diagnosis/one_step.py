"""Test a single reference action and then resume the unchanged policy."""

from __future__ import annotations

from .ablation import ROOT
from .benchmark import DATA, GAMES, Record, dataset, indexed, records, require
from .replay import engine, policy, scenario


def evaluate() -> list[Record]:
    policies = indexed("policies.jsonl.gz", "key")
    items = list(zip(dataset(), records(DATA / "index.jsonl"), records(DATA / "events.jsonl"), strict=True))
    out = {}
    for game in GAMES:
        with engine(game) as play:
            for i, (row, meta, event) in enumerate(items):
                if row["label"] == "none" or row["trajectory"]["game"] != game:
                    continue
                at, profile, seed = meta["at"], meta["profile"], meta["seed"]
                table = policies[policy(profile)]["table"]
                args = scenario(profile, [seed], table)
                target = event["target"]
                (result,) = play(dict(args, log=True, inspect_at=at, override=target))
                before, after = row["trajectory"]["trace"], result["trace"]
                require([x[2] for x in before[:at]] == [x[2] for x in after[:at]], "Changed prefix")
                require(before[at][0:2] == after[at][0:2] and before[at][2] != target, "Changed decision")
                for j, (_, ids, action, _) in enumerate(after):
                    expected = target if at == j else max(range(len(ids)), key=lambda k: table[ids[k]])
                    require(action == expected, "Unexpected override")
                out[i] = {
                    "batch": i,
                    "game": game,
                    "label": row["label"],
                    "seed": seed,
                    "win": result["win"],
                    "score": round(result["score"], 7),
                    "outcome": result["outcome"],
                }
    return [out[i] for i in sorted(out)]


if __name__ == "__main__":
    require(evaluate() == records(ROOT / "one_step.jsonl"), "Override result mismatch")
    print("Verified 192 single-action interventions")
