"""Build a warm-up history file (honing-warmup version 1, #180) from commit records of development starts.

Usage:
    python scripts/e2e/make_warmup.py --out FILE --record START RECORD [ARM] [--record ...] [--game G] [--note TEXT]

Each ``--record`` names a development start's id and a commit record
(``releases/commits.jsonl``) run on it. Every move line in the record (a
publish with a decision, a reject or a skip) becomes one pull, in record order.
With ``ARM``, every move in that record is that arm's, which fits a record that
ran one method from a start; a line whose baseline scheduler's state names
another arm is refused. Without it, each line must carry a baseline
scheduler's state, whose pending choice names the arm. The file is written,
and its sha256, which a config's ``warmup`` block pins, is printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping
from pathlib import Path

from honing.campaign.baselines import pull_from_line
from honing.campaign.warmup import WARMUP_FORMAT, WARMUP_VERSION
from honing.core import ContractError
from honing.release import read_record


def pulls_from_record(start: str, record: Path, arm: str | None) -> list[dict[str, object]]:
    """The warm-up pulls a commit record holds, every move charged whatever its result."""
    pulls = []
    for number, line in enumerate(read_record(record), start=1):
        op = line.get("op")
        if op not in ("publish", "reject", "skip") or (op == "publish" and line.get("decision") is None):
            continue
        pending = _pending_arm(line)
        if arm is not None and pending is not None and pending != arm:
            raise ContractError(
                f"{record} line {number} ({op}) is the scheduler's {pending!r} move, not the given arm {arm!r}"
            )
        name = arm if arm is not None else pending
        if name is None:
            raise ContractError(f"{record} line {number} ({op}) names no arm; give the record's arm after its path")
        pull = pull_from_line(name, line)
        pulls.append(
            {
                "start": start,
                "arm": pull.arm,
                "outcome": pull.outcome,
                "gain": pull.gain,
                "cost": pull.cost.to_record(),
            }
        )
    return pulls


def _pending_arm(line: Mapping[str, object]) -> str | None:
    state = line.get("scheduler_state")
    pending = state.get("pending") if isinstance(state, Mapping) else None
    arm = pending.get("arm") if isinstance(pending, Mapping) else None
    return arm if isinstance(arm, str) else None


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="the warm-up file to write")
    parser.add_argument(
        "--record",
        nargs="+",
        action="append",
        required=True,
        metavar="START RECORD [ARM]",
        help="a development start's id, a commit record run on it, and optionally the arm of all its moves",
    )
    parser.add_argument("--game", help="the game the starts are from, for the reader")
    parser.add_argument("--note", help="how the records were made, for the reader")
    args = parser.parse_args(argv)
    starts: list[str] = []
    pulls: list[dict[str, object]] = []
    for entry in args.record:
        if len(entry) not in (2, 3):
            parser.error(f"--record takes START RECORD [ARM], got {entry}")
        start, record = entry[0], Path(entry[1])
        if not record.is_file():
            parser.error(f"no commit record at {record}")
        if start not in starts:
            starts.append(start)
        pulls.extend(pulls_from_record(start, record, entry[2] if len(entry) == 3 else None))
    document: dict[str, object] = {
        "format": WARMUP_FORMAT,
        "version": WARMUP_VERSION,
        "starts": starts,
        "pulls": pulls,
    }
    if args.game is not None:
        document["game"] = args.game
    if args.note is not None:
        document["source"] = {"note": args.note}
    data = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
    args.out.write_bytes(data)
    print(f"{args.out}: {len(pulls)} pulls from {len(starts)} starts, sha256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
