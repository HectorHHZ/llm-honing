"""The ordered releases of one campaign, and the commit record written ahead of every change.

The record is an append-only JSON-lines file. Each operation (publish, reject,
skip, rollback) is written and flushed to disk before the in-memory head moves,
so a crash between the two leaves a record describing a change that did not
take effect, never a head that points at something no record describes.

Every value in the record must be one JSON can represent exactly. A value of a
type the encoder does not know is an error, not a string: a record that quietly
stringified a set could not restore it on rollback.

Once a campaign hands the chain a scheduler's state, every line written after
it carries that state under ``scheduler_state`` and the scheduler's name under
``scheduler``, so a restart can resume the scheduler from the last line
(:func:`read_scheduler_state`).

Recovering a chain from its record is not implemented yet; the ordering that
makes recovery possible is.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from honing.core import (
    CandidateKind,
    ContractError,
    HoneRelease,
    MoveCost,
    ReleaseError,
    SelectionDecision,
    SkipKind,
    UpdateCandidate,
    validate_method_state,
    validate_scheduler_state,
)


@dataclass(frozen=True)
class CurvePoint:
    """One point of the honing curve: a release's size and metrics."""

    release_id: str
    kind: CandidateKind
    parameters: int
    metrics: Mapping[str, float]


_SCALARS = (str, int, float, bool)


def _json_default(value: object) -> object:
    """Encode the few non-JSON types the record holds, and refuse everything else."""
    if isinstance(value, MappingProxyType):
        return dict(value)
    if isinstance(value, (set, frozenset)) and all(isinstance(item, _SCALARS) for item in value):
        # Sorted so the same set always writes the same line.
        return sorted(value, key=lambda item: (type(item).__name__, item))
    raise TypeError(f"the commit record cannot hold a {type(value).__name__}: {value!r}")


def _candidate_record(candidate: UpdateCandidate) -> dict[str, object]:
    return dataclasses.asdict(candidate)


def _cost_record(cost: MoveCost | None) -> dict[str, object]:
    # The key is left out, not null, when there is no cost, so a record without it reads as one written before
    # costs were recorded.
    return {} if cost is None else {"cost": cost.to_record()}


class ReleaseChain:
    """Publishes, rejects, and rolls back releases, recording each operation first.

    Invariant: every change to the head is preceded by a flushed record of it.
    """

    RECORD_FILE_NAME = "commits.jsonl"

    def __init__(self, work_dir: Path) -> None:
        work_dir.mkdir(parents=True, exist_ok=True)
        self._record_path = work_dir / self.RECORD_FILE_NAME
        self._releases: dict[str, HoneRelease] = {}
        self._order: list[str] = []
        self._head: str | None = None
        self._scheduler: tuple[str, dict[str, object]] | None = None

    @property
    def record_path(self) -> Path:
        return self._record_path

    def set_scheduler_state(self, scheduler: str, state: Mapping[str, object]) -> None:
        """Write ``state``, and the name of the scheduler it belongs to, into every line from now on.

        The scheduler's state is not part of any release, so a rollback keeps
        it rather than restoring an older one. The chain keeps a deep copy and
        hands it to no one, so nothing a caller holds can change a later line.
        """
        validate_scheduler_state(state)
        # A copy, so a scheduler that keeps changing its own state cannot change what the next line says.
        self._scheduler = (scheduler, copy.deepcopy(dict(state)))

    def initialize(self, candidate: UpdateCandidate) -> HoneRelease:
        """Publish release 0, the model a campaign starts from."""
        if self._order:
            raise ReleaseError("the chain already has an initial release")
        release = HoneRelease(release_id=self._next_id(), candidate=candidate, decision=None)
        self._publish(release)
        return release

    def commit(
        self, candidate: UpdateCandidate, decision: SelectionDecision, *, cost: MoveCost | None = None
    ) -> HoneRelease:
        """Publish a selected candidate as the new head. ``cost``, when given, is written with it."""
        head = self.head()
        if candidate.parent_id != head.release_id:
            raise ReleaseError(
                f"candidate was built on {candidate.parent_id}, but the head is now {head.release_id}; rebuild it"
            )
        if not decision.selected:
            raise ReleaseError(f"a rejected candidate cannot be committed: {decision.reason}")
        release = HoneRelease(release_id=self._next_id(), candidate=candidate, decision=decision)
        self._publish(release, cost)
        return release

    def record_rejection(
        self, candidate: UpdateCandidate, decision: SelectionDecision, *, cost: MoveCost | None = None
    ) -> None:
        """Record a rejected candidate, and what it cost when given. The head does not move."""
        self._append_record(
            {
                "op": "reject",
                "candidate": _candidate_record(candidate),
                "decision": dataclasses.asdict(decision),
                **_cost_record(cost),
            }
        )

    def record_skip(
        self,
        *,
        parent_id: str,
        method: str,
        reason: str,
        state: Mapping[str, object],
        episodes_spent: int,
        label: str | None = None,
        cost: MoveCost | None = None,
        skip: SkipKind | None = None,
    ) -> None:
        """Record a harness attempt that proposed nothing. The head does not move.

        The attempt may still have run episodes and advanced the method, so its
        state and the episodes it spent are recorded the way a rejection's are.
        ``skip`` is why, as the method said; the line's ``skip`` key is ``null``
        when it did not, and a line written before the key existed has none.
        """
        if parent_id != self.head().release_id:
            raise ReleaseError(f"the attempt ran on {parent_id}, but the head is now {self.head().release_id}")
        if episodes_spent < 0:
            raise ContractError(f"episodes_spent must be >= 0, got {episodes_spent}")
        validate_method_state(state)
        self._append_record(
            {
                "op": "skip",
                "parent_id": parent_id,
                "method": method,
                "label": label,
                "reason": reason,
                "skip": skip,
                "episodes_spent": episodes_spent,
                "method_state": dict(state),
                **_cost_record(cost),
            }
        )

    def rollback(self, release_id: str) -> HoneRelease:
        """Make an earlier release the head again, restoring every part of it together."""
        target = self.get(release_id)
        self._append_record({"op": "rollback", "from": self.head().release_id, "to": release_id})
        self._move_head(release_id)
        return target

    def head(self) -> HoneRelease:
        if self._head is None:
            raise ReleaseError("the chain has no releases yet; initialize it first")
        return self._releases[self._head]

    def get(self, release_id: str) -> HoneRelease:
        try:
            return self._releases[release_id]
        except KeyError:
            raise ReleaseError(f"no release {release_id!r} in this chain") from None

    def releases(self) -> tuple[HoneRelease, ...]:
        """Every published release, in publication order. Rollback does not remove any."""
        return tuple(self._releases[release_id] for release_id in self._order)

    def curve(self) -> tuple[CurvePoint, ...]:
        return tuple(
            CurvePoint(
                release_id=release.release_id,
                kind=release.kind,
                parameters=release.master.parameters,
                metrics=release.metrics,
            )
            for release in self.releases()
        )

    def _publish(self, release: HoneRelease, cost: MoveCost | None = None) -> None:
        self._append_record(
            {
                "op": "publish",
                "release_id": release.release_id,
                "candidate": _candidate_record(release.candidate),
                "decision": None if release.decision is None else dataclasses.asdict(release.decision),
                **_cost_record(cost),
            }
        )
        self._releases[release.release_id] = release
        self._order.append(release.release_id)
        self._move_head(release.release_id)

    def _append_record(self, record: Mapping[str, object]) -> None:
        if self._scheduler is not None:
            name, state = self._scheduler
            record = {**record, "scheduler": name, "scheduler_state": state}
        line = json.dumps(record, sort_keys=True, default=_json_default)
        with self._record_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _move_head(self, release_id: str) -> None:
        self._head = release_id

    def _next_id(self) -> str:
        return f"r{len(self._order):04d}"


def read_record(record_path: Path) -> list[dict[str, object]]:
    """Every complete line of a commit record, in order; empty when there is no record.

    A line cut short by a crash is not complete, so it is left out.
    """
    if not record_path.is_file():
        return []
    text = record_path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text[: text.rfind("\n") + 1].splitlines() if line.strip()]


def read_scheduler_state(record_path: Path) -> tuple[str, dict[str, object]] | None:
    """The scheduler name and state on the last complete line of a commit record, or ``None`` when it has none.

    A line cut short by a crash is not complete, so the line before it counts.
    ``None`` means the scheduler starts from its own beginning.
    """
    lines = read_record(record_path)
    if not lines:
        return None
    record = lines[-1]
    if "scheduler_state" not in record:
        return None
    name, state = record.get("scheduler"), record["scheduler_state"]
    if not isinstance(name, str) or not isinstance(state, dict):
        raise ContractError(
            f"{record_path} holds a scheduler state that is not a name and an object: {json.dumps(record)}"
        )
    return name, state
