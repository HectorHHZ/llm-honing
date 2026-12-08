"""A frozen warm-up history: what each method gained and cost on development starts, read before a scored start.

Exp 1 (#180) resets the release and every chooser for each scored start, and
hands each chooser the same history from development starts, so UCB starts
from measured rewards and always-cheapest from measured costs. The history is
a file, checked against a pinned sha256 of its bytes, and loaded into a
chooser when it is built. A chooser keeps it apart from its own moves: it is
never exported with the scheduler's state and never folded into, so a scored
outcome cannot reach it. The state carries the file's checksum instead, on
every commit record line, so a run says which warm-up it read.

The file is one JSON object, format ``honing-warmup`` version 1::

    {
      "format": "honing-warmup",
      "version": 1,
      "starts": ["dev-tank-01", "dev-tank-02"],
      "pulls": [
        {"start": "dev-tank-01", "arm": "gepa", "outcome": "published", "gain": 0.125, "cost": {...}},
        {"start": "dev-tank-01", "arm": "sft", "outcome": "rejected", "gain": 0.0, "cost": {...}}
      ],
      "game": "tank",
      "source": {"note": "how the pulls were made"}
    }

A pull is a :class:`~honing.campaign.baselines.Pull` plus the development
start it was measured on, and ``cost`` is a
:meth:`~honing.core.MoveCost.to_record`. ``game`` and ``source`` are optional
and read by no chooser. Every arm needs at least one pull that ran (neither an
infrastructure nor an exhausted skip), and the scored start may not be one of
the ``starts``.

The scored start's id is a label the config declares (``warmup.scored_start``).
Nothing yet checks it against the start the campaign actually runs from, or
against its scenario group, so a config can name any id absent from
``starts`` and pass.

An exhausted pull says a method could not run again under one development
run's settings, not that it cannot run here, so the warm-up counts it as an
infrastructure skip: a pull, with no gain or cost, and the arm stays
available.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from honing.campaign.baselines import ArmTally, Pull, tally
from honing.core import ContractError, MoveCost

WARMUP_FORMAT = "honing-warmup"
WARMUP_VERSION = 1
_REQUIRED_KEYS = {"format", "version", "starts", "pulls"}
_OPTIONAL_KEYS = {"game", "source"}
_PULL_KEYS = {"start", "arm", "outcome", "gain", "cost"}
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class WarmupPull:
    """One warm-up observation: the development start it was measured on, and the pull."""

    start: str
    pull: Pull


@dataclass(frozen=True)
class WarmupHistory:
    """A loaded warm-up file: its checksum, its development starts, and its pulls in file order."""

    sha256: str
    starts: tuple[str, ...]
    pulls: tuple[WarmupPull, ...]

    def prior(self, arms: Sequence[str]) -> dict[str, ArmTally]:
        """Each arm's tally over the warm-up, an exhausted pull counted as an infrastructure skip."""
        pulls = [
            (
                dataclasses.replace(entry.pull, outcome="infrastructure")
                if entry.pull.outcome == "exhausted"
                else entry.pull
            )
            for entry in self.pulls
        ]
        return tally(pulls, arms)

    def record(self) -> dict[str, object]:
        """What a scheduler's state says about the warm-up it read."""
        return {"sha256": self.sha256, "pulls": len(self.pulls)}


def load_warmup(path: Path, *, sha256: str, arms: Sequence[str], scored_start: str) -> WarmupHistory:
    """Read a warm-up file for a chooser over ``arms`` on ``scored_start``, refusing anything not as pinned.

    Refused: a file whose bytes do not hash to ``sha256``; one that is not
    ``honing-warmup`` version 1 (the integer: ``true`` and ``1.0`` are not), or
    has an unknown key; a pull naming an arm not in
    ``arms`` or a start not in ``starts``; an arm with no pull that ran; and a
    ``scored_start`` that is one of the development starts.
    """
    if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256):
        raise ContractError(f"a warm-up's sha256 is 64 lowercase hex digits, got {sha256!r}")
    if not isinstance(scored_start, str) or not scored_start:
        raise ContractError(f"a warm-up needs the scored start's id, got {scored_start!r}")
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != sha256:
        raise ContractError(f"the warm-up {path} has sha256 {found}, not the pinned {sha256}")
    try:
        document = json.loads(data)
    except ValueError as error:  # a >4300-digit integer raises a plain ValueError, not a JSONDecodeError
        raise ContractError(f"the warm-up {path} is not JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise ContractError(f"the warm-up {path} must be a JSON object")
    keys = set(document)
    if not keys >= _REQUIRED_KEYS or keys - _REQUIRED_KEYS - _OPTIONAL_KEYS:
        raise ContractError(
            f"the warm-up {path} has keys {sorted(keys)}; it needs {sorted(_REQUIRED_KEYS)}"
            f" and may add {sorted(_OPTIONAL_KEYS)}"
        )
    _check_format(document, path)
    starts = document["starts"]
    if (
        not isinstance(starts, list)
        or not starts
        or not all(isinstance(start, str) and start for start in starts)
        or len(set(starts)) != len(starts)
    ):
        raise ContractError(f"the warm-up's starts must be a non-empty list of unique ids, got {starts!r}")
    if scored_start in starts:
        raise ContractError(f"the scored start {scored_start!r} is a development start in the warm-up {path}")
    raw_pulls = document["pulls"]
    if not isinstance(raw_pulls, list):
        raise ContractError(f"the warm-up's pulls must be a list, got {raw_pulls!r}")
    pulls = tuple(_pull(entry, number, set(starts), arms) for number, entry in enumerate(raw_pulls, start=1))
    history = WarmupHistory(sha256=sha256, starts=tuple(starts), pulls=pulls)
    unseen = [name for name, arm in history.prior(arms).items() if arm.scored == 0]
    if unseen:
        raise ContractError(f"the warm-up {path} has no pull that ran for arms {unseen}")
    return history


def _check_format(document: Mapping[str, object], path: Path) -> None:
    if document["format"] != WARMUP_FORMAT:
        raise ContractError(f"the warm-up {path} is format {document['format']!r}, not {WARMUP_FORMAT}")
    version = document["version"]
    # JSON's true and 1.0 compare equal to 1 in Python; a version is the integer itself.
    if type(version) is not int or version != WARMUP_VERSION:
        raise ContractError(
            f"the warm-up {path} is {WARMUP_FORMAT} version {version!r}; this Honing reads {WARMUP_VERSION}"
        )


def _pull(entry: object, number: int, starts: set[str], arms: Sequence[str]) -> WarmupPull:
    if not isinstance(entry, Mapping) or set(entry) != _PULL_KEYS:
        raise ContractError(f"warm-up pull {number} must have exactly the keys {sorted(_PULL_KEYS)}, got {entry!r}")
    start, arm, outcome, gain, cost = (entry[key] for key in ("start", "arm", "outcome", "gain", "cost"))
    if start not in starts:
        raise ContractError(f"warm-up pull {number} names start {start!r}, which is not in the warm-up's starts")
    if arm not in arms:
        raise ContractError(f"warm-up pull {number} names arm {arm!r}, which is not one of {list(arms)}")
    if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain):
        raise ContractError(f"warm-up pull {number}'s gain must be a finite number, got {gain!r}")
    if not isinstance(cost, Mapping):
        raise ContractError(f"warm-up pull {number}'s cost must be a MoveCost record, got {cost!r}")
    pull = Pull(arm, outcome, float(gain), MoveCost.from_record(cost))  # Pull refuses an unknown outcome
    return WarmupPull(start=start, pull=pull)
