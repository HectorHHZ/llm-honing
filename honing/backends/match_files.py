"""What every native game match writes into its run directory.

A match is a game integration's ``scripts/match.py``, which :class:`~honing.backends.match_runner.MatchRunner`
starts once per episode. It writes ``manifest.json`` first, then one JSON line per step and per decision, then
``result.json``. When it fails it writes ``error.json`` instead, which the runner reads.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import TracebackType
from typing import Any

from honing.core import CampaignRuleError


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def json_line(row: object) -> str:
    return json.dumps(row, sort_keys=True, allow_nan=False)


def read_lines(path: Path) -> list[Any]:
    """Every row of a JSON lines file, skipping blank lines."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class Lines:
    """A new JSON lines file, flushed after every row, so a killed match still leaves whole rows."""

    def __init__(self, path: Path, encode: Callable[[object], str] = json_line) -> None:
        self._file = path.open("x", encoding="utf-8")
        self._encode = encode

    def write(self, row: object) -> None:
        self._file.write(self._encode(row) + "\n")
        self._file.flush()

    def __enter__(self) -> Lines:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self._file.close()


def progress(**fields: Any) -> None:
    """One progress line on stdout, which the runner keeps in the run's log."""
    print(json.dumps({"event": "progress", **fields}), flush=True)


@contextlib.contextmanager
def reports_errors(out: Path) -> Iterator[None]:
    """Write ``out/error.json`` when the match fails or is interrupted, and let the error go on.

    Its ``kind`` is ``harness`` when the harness broke a campaign rule, which the runner turns back into that rule,
    and ``match`` for anything else.
    """
    try:
        yield
    except (Exception, KeyboardInterrupt) as error:
        report = {
            "kind": "harness" if isinstance(error, CampaignRuleError) else "match",
            "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "error",
            "error": f"{type(error).__name__}: {error}",
        }
        write_json(out / "error.json", report)
        raise
