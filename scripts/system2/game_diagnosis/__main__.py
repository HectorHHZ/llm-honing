"""Run the two-game diagnosis benchmark. No command calls a model service."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path

from .benchmark import MODES, Record, dataset, encode, require
from .pipeline import RULES, Benchmark, aggregate, predictions
from .replay import adaptive_validation, rebuild, replay


def emit(rows: Iterable[Record]) -> None:
    for row in rows:
        print(encode(row))


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("dataset", "build", "probe", "replay", "verify", "requests", "results", "decisions", "score"),
    )
    parser.add_argument("--bank", choices=("codex", "api"), default="codex")
    parser.add_argument("--mode", choices=("plan", *MODES, *RULES), default="Adaptive")
    parser.add_argument("--plans", type=Path)
    parser.add_argument("--answers", type=Path)
    args = parser.parse_args(argv)
    if args.plans and (args.mode != "Full" or args.action != "requests"):
        parser.error("--plans applies to requests --mode Full")
    if args.answers and args.action != "score":
        parser.error("--answers applies to score")
    if args.action == "requests" and args.mode in RULES:
        parser.error("Repair rules do not use a judge")
    if args.action == "decisions" and args.mode == "plan":
        parser.error("Plans do not contain judgments")
    if args.action == "score" and (not args.answers or args.mode not in MODES):
        parser.error("score needs --answers and a diagnosis mode")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.action == "dataset":
        emit(dataset())
        return
    if args.action == "build":
        rows = rebuild()
        require(rows == dataset(), "Rebuilt trajectories differ from the pinned dataset")
        emit(rows)
        return
    benchmark = Benchmark(args.bank)
    if args.action == "results":
        emit(benchmark.summary())
    elif args.action == "probe":
        print(f"Adaptive used {adaptive_validation(args.bank)} validation episodes")
    elif args.action == "replay":
        replay(args.bank)
        print("Verified 32 profiles and 11648 validation, selection and test episodes")
    elif args.action == "verify":
        for mode in ("plan", *MODES):
            list(benchmark.requests(mode))
        list(benchmark.summary())
        print("Verified 192 trajectories, 672 prompts and 1152 judgments")
    elif args.action == "requests":
        emit(benchmark.requests(args.mode, predictions(args.plans) if args.plans else None))
    elif args.action == "decisions":
        emit(benchmark.decisions(args.mode))
    else:
        rows = list(benchmark.decisions(args.mode, predictions(args.answers)))
        emit([aggregate(rows, "both")])


if __name__ == "__main__":
    main()
