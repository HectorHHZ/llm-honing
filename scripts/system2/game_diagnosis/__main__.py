"""Compare a blind recommendation with a fixed-state replay."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path

from .benchmark import DATA, GAMES, Record, dataset, encode, records, requests, require
from .interval import comparison
from .pipeline import RESULTS, decisions, summary, verify
from .replay import rebuild


def emit(rows: Iterable[Record]) -> None:
    for row in rows:
        print(encode(row))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("interval", "dataset", "build", "verify", "requests", "results", "decisions", "score")
    )
    parser.add_argument("--bank", choices=("codex", "api"), default="codex")
    parser.add_argument("--answers", type=Path)
    args = parser.parse_args(argv)
    if (args.action == "score") != (args.answers is not None):
        parser.error("Use --answers with score")
    if args.action == "dataset":
        emit(dataset())
    elif args.action == "build":
        rows, events = rebuild()
        require(rows == dataset() and events == records(DATA / "events.jsonl"), "Native replay mismatch")
        emit(rows)
    elif args.action == "requests":
        emit(requests())
    elif args.action == "verify":
        verify(args.bank)
        print("Verified 288 episodes, 288 judgments and 192 paired method comparisons")
    else:
        rows = decisions(args.answers or RESULTS / f"{args.bank}-votes.jsonl")
        if args.action == "interval":
            emit(comparison(rows, g) for g in ("both", *GAMES))
        else:
            emit(rows if args.action == "decisions" else summary(rows))


if __name__ == "__main__":
    main()
