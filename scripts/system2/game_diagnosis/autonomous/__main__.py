"""Replay the recorded study, validate the probes or run a new judge."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ..benchmark import encode
from .audit import verify
from .campaign import replay
from .extension import inspect
from .live import run
from .ordered import audit
from .pipeline import METHODS
from .schedule import study
from .validation import validate


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Check decisions and usage offline")
    commands.add_parser("pilot", help="Audit a recorded pilot and run its scheduler").add_argument("file", type=Path)
    commands.add_parser("validate", help="Run both game engines on validation seeds")
    commands.add_parser("schedule", help="Replay the paired one-round scheduler study")
    commands.add_parser("campaign", help="Score the four-round scheduler study").add_argument("file", type=Path)
    commands.add_parser("ordered", help="Check the ordered RQ2 judgments").add_argument("file", type=Path)
    live = commands.add_parser("live", help="Use the Codex CLI and consume quota")
    live.add_argument(
        "--schedule", action="store_true", help="Apply the frozen one-round evaluation after the new decisions"
    )
    live.add_argument("--method", choices=METHODS, required=True)
    live.add_argument("--model", required=True)
    live.add_argument("--out", type=Path, required=True)
    live.add_argument("--batches", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "live":
        run(args.method, args.model, args.out, args.batches, schedule=args.schedule)
    elif args.command == "pilot":
        print(encode(inspect(args.file)))
    elif args.command == "ordered":
        print(encode(audit(args.file)))
    elif args.command == "campaign":
        print(encode(replay(args.file)))
    elif args.command == "schedule":
        print(encode(study()))
    elif args.command == "validate":
        print(encode({"episodes": validate()}))
    else:
        print(encode(verify()))


if __name__ == "__main__":
    main()
