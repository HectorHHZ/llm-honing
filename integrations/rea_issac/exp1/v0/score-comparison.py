"""Reproduce #290's paired regret metrics offline from frozen game and chooser records."""

import argparse
import json
import random
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from statistics import mean
from typing import Any

CHOOSERS = ("system2", "round_robin", "alternation", "ucb", "cheapest")
ARMS = ("gepa", "sft")
JsonObject = dict[str, Any]


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write(path: Path, data: JsonObject) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def interval(values: list[float], draws: int, rng: random.Random, alpha: float) -> list[float] | None:
    if len(values) < 2:
        return None
    samples = sorted(mean(rng.choices(values, k=len(values))) for _ in range(draws))
    return [samples[int(draws * alpha / 2)], samples[min(draws - 1, int(draws * (1 - alpha / 2)))]]


def game_audit(directory: Path) -> tuple[list[JsonObject], list[JsonObject], list[JsonObject], list[JsonObject]]:
    controls = []
    wrong_doors = []
    ambiguous = []
    all_games = []
    for path in sorted(directory.glob("**/comparison-game.json")):
        game = read(path)
        marker = str(path.relative_to(directory))
        score = game["score"]
        all_games.append(
            {
                "record": marker,
                "seed": game["task"]["seed"],
                "score": score,
                "checkpoint": game["checkpoint"],
                "harness_id": game["harness_id"],
            }
        )
        if "clean-control" in path.parts:
            controls.append(
                {
                    "record": marker,
                    "task": game["task"]["task"],
                    "seed": game["task"]["seed"],
                    "score": score,
                    "comparable": game["comparable"],
                }
            )
        for event in game["doors"]["transitions"]:
            if event["component"] == "controller":
                wrong_doors.append({"record": marker, "seed": game["task"]["seed"], **event})
            elif event.get("disposition") == "unresolved_door_choice":
                ambiguous.append({"record": marker, "seed": game["task"]["seed"], **event})
    return controls, wrong_doors, ambiguous, all_games


def score(directory: Path, manifest_path: Path) -> JsonObject:
    manifest = read(manifest_path)
    choices = read(directory / "choices.json")
    if (
        digest(manifest_path) != choices["manifest_sha256"]
        or digest(directory / "warmup.json") != choices["warmup_sha256"]
    ):
        raise ValueError("Manifest, chooser lock or warm-up digest does not match")
    evidence = read(directory / "warmup-evidence.json")
    groups = manifest["groups"]
    warmup_move_seconds = sum(row["cost"]["wall_seconds"] for row in evidence)
    warmup_incumbent_seconds = sum(
        read(path)["wall_seconds"] for path in directory.glob("warmup/*/incumbent/gate-*/comparison-game.json")
    )
    warmup_seconds = warmup_move_seconds + warmup_incumbent_seconds
    warmup_per_choice = warmup_seconds / (len(groups) * len(CHOOSERS))
    rows = []
    failures = []
    for group in groups:
        name = group["id"]
        block = read(directory / "scored" / name / "hindsight.json")
        lock = choices["groups"][name]
        incumbent = block["methods"]["keep-current"]
        gains = {
            "keep-current": 0.0 if incumbent["report_score"] is not None else None,
            **{method: block["methods"][method]["gain"] for method in ARMS},
        }
        controller_diagnostic = lock["diagnosis"]["cause"] == "controller"
        oracle = (
            max(gains.values()) if not controller_diagnostic and all(v is not None for v in gains.values()) else None
        )
        if oracle is None:
            failures.append(
                {
                    "id": name,
                    "methods": {m: block["methods"][m]["status"] for m in ARMS},
                    "available_gains": gains,
                    "controller_diagnostic": controller_diagnostic,
                }
            )
        outcomes = {}
        for chooser, selected in lock["choices"].items():
            model_cost = lock["diagnosis"]["wall_seconds"] if chooser == "system2" else 0.0
            additional = block["methods"][selected]["cost"]["wall_seconds"] if selected in ARMS else 0.0
            cost = incumbent["cost"]["wall_seconds"] + add_or_zero(additional) + model_cost + warmup_per_choice
            unused = manifest["budget"]["total_seconds"] - cost
            gain = gains.get(selected) if unused >= 0 and not controller_diagnostic else None
            regret = oracle - gain if oracle is not None and gain is not None else None
            outcomes[chooser] = {
                "method": selected,
                "gain": gain,
                "raw_regret": regret,
                "wall_seconds": cost,
                "unused_budget_seconds": unused,
                "gain_per_1000_wall_seconds": None if gain is None else gain / cost * 1000,
            }
        rows.append(
            {
                "group": name,
                "task": group["gate"][0]["task"],
                "starting_lever": group["planned_start"],
                "oracle_gain": oracle,
                "choices": outcomes,
                "diagnosis": lock["diagnosis"],
                "hindsight": block,
            }
        )
    config = manifest["analysis"]
    paired = {}
    for baseline in CHOOSERS[1:]:
        values = [
            row["choices"][baseline]["raw_regret"] - row["choices"]["system2"]["raw_regret"]
            for row in rows
            if row["choices"][baseline]["raw_regret"] is not None
            and row["choices"]["system2"]["raw_regret"] is not None
        ]
        rng = random.Random(config["bootstrap_seed"])
        alpha = config["familywise_two_sided_alpha"]
        draws = config["bootstrap_draws"]
        paired[baseline] = {
            "paired_groups": len(values),
            "mean_regret_improvement": mean(values) if values else None,
            "paired_95_interval": interval(values, draws, rng, alpha),
            "bonferroni_interval": interval(values, draws, rng, alpha / (len(CHOOSERS) - 1)),
        }
    selected_summary = {}
    for chooser in CHOOSERS:
        entries = [row["choices"][chooser] for row in rows]
        regrets = [entry["raw_regret"] for entry in entries if entry["raw_regret"] is not None]
        selected_summary[chooser] = {
            "scored_groups": len(regrets),
            "mean_regret": mean(regrets) if regrets else None,
            "mean_cost_seconds": mean(entry["wall_seconds"] for entry in entries),
            "mean_gain_per_1000_wall_seconds": mean_or_none(entry["gain_per_1000_wall_seconds"] for entry in entries),
        }
    controls, wrong_doors, ambiguous, games = game_audit(directory)
    readiness = [
        failure
        for failure in failures
        if "infrastructure" in failure["methods"].values() or "exhausted" in failure["methods"].values()
    ]
    result = {
        "status": "completed_with_readiness_failures" if readiness else "complete",
        "manifest_sha256": digest(manifest_path),
        "chooser_lock_sha256": digest(directory / "choices.json"),
        "warmup_sha256": choices["warmup_sha256"],
        "warmup_total_move_wall_seconds": warmup_move_seconds,
        "warmup_incumbent_evaluation_wall_seconds": warmup_incumbent_seconds,
        "warmup_wall_seconds_allocated_per_chooser_start": warmup_per_choice,
        "groups": rows,
        "summary": selected_summary,
        "paired_comparisons": paired,
        "non_comparable_groups": failures,
        "readiness_failures": readiness,
        "clean_controls": controls,
        "controller_cases": wrong_doors,
        "unresolved_native_transitions": ambiguous,
        "episode_inventory": games,
    }
    write(directory / "report.json", result)
    return result


def add_or_zero(value: float | None) -> float:
    return 0.0 if value is None else value


def mean_or_none(values: Iterable[float | None]) -> float | None:
    observed = [value for value in values if value is not None]
    return mean(observed) if observed else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    manifest_path = args.manifest or args.directory.parent / "comparison-manifest.json"
    result = score(args.directory, manifest_path)
    print(
        json.dumps(
            {
                "status": result["status"],
                "groups": len(result["groups"]),
                "controller_cases": len(result["controller_cases"]),
                "report": str(args.directory / "report.json"),
            }
        )
    )
