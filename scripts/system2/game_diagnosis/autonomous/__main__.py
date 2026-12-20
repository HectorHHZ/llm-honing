"""Replay the recorded study, validate the probes or run a new judge."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ..benchmark import encode
from .audit import verify
from .live import run
from .pipeline import METHODS
from .validation import validate


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Check decisions and usage offline")
    commands.add_parser("validate", help="Run both game engines on validation seeds")
    live = commands.add_parser("live", help="Use the Codex CLI and consume quota")
    live.add_argument("--method", choices=METHODS, required=True)
    live.add_argument("--model", required=True)
    live.add_argument("--out", type=Path, required=True)
    live.add_argument("--batches", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "live":
        run(args.method, args.model, args.out, args.batches)
    elif args.command == "validate":
        print(encode({"episodes": validate()}))
    else:
        print(encode(verify()))


if __name__ == "__main__":
    main()
