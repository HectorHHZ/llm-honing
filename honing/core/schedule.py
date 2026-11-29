"""The moves a campaign makes, and the state a scheduler chooses the next one from."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, get_args

from honing.core.compression import CompressionBudget
from honing.core.cost import MoveCost
from honing.core.errors import require, require_choice
from honing.core.harness import HarnessMoveConfig, SkipKind
from honing.core.numerics import QuantScheme
from honing.core.release import HoneRelease
from honing.core.training import RecoverySpec, TrainJobSpec

MoveKind = Literal["train", "prune", "quantize", "harness", "stop"]
StepResult = Literal["published", "rejected", "skipped"]
#: Whose run a step's gate metrics come from.
MetricsSource = Literal["gate", "method"]


@dataclass(frozen=True)
class Move:
    """One step a scheduler asks for.

    The optional fields override the campaign's defaults for this move only, and
    each belongs to exactly one kind of move, except ``trainer``. ``trainer``
    names the registered trainer that runs a train move's job or a prune move's
    recovery; ``None`` means the campaign's default trainer. A harness move
    names its method in ``harness.method``.
    """

    kind: MoveKind
    train: TrainJobSpec | None = None
    budget: CompressionBudget | None = None
    recovery: RecoverySpec | None = None
    scheme: QuantScheme | None = None
    harness: HarnessMoveConfig | None = None
    trainer: str | None = None

    def __post_init__(self) -> None:
        require_choice(self.kind, get_args(MoveKind), "Move.kind")
        require(self.train is None or self.kind == "train", "a train job belongs to a train move")
        require(
            (self.budget is None and self.recovery is None) or self.kind == "prune",
            "a budget and a recovery belong to a prune move",
        )
        require(self.scheme is None or self.kind == "quantize", "a quantization scheme belongs to a quantize move")
        require(self.harness is None or self.kind == "harness", "a harness config belongs to a harness move")
        require(
            self.trainer is None or self.kind in ("train", "prune"),
            "a trainer belongs to a train move, or to a prune move for its recovery",
        )
        require(self.trainer is None or bool(self.trainer), "Move.trainer must name a trainer or be None")


@dataclass(frozen=True)
class StepRecord:
    """One move the campaign advanced, as a scheduler reads it back: published, rejected, or skipped.

    ``step`` is the move's index in the campaign's history. ``parent_id`` is
    the head the move was built on, and ``release_id`` the release it
    published, set only when it was published. ``reason`` is the gate's reason,
    or why a harness method proposed nothing. ``gate_metrics`` are the
    evaluation's numbers that every gated candidate records (the ``gate_*``
    metrics), and ``metrics_from`` says whose run they come from. It is
    ``"gate"`` for the campaign's gate, and ``"method"`` when a harness
    method's own selector rejected the candidate on the method's evaluator
    (``HarnessComponents.method_evaluator``), so the gate never ran. A
    skipped move reached no gate, so it has neither. ``skip`` is why a skipped
    move proposed nothing, as its method said (:class:`~honing.core.SkipKind`);
    ``None`` means the method did not say, which a reader treats as
    ``"nothing_found"``. Only a skipped move has one.

    ``cost`` is what the move spent, the same :class:`~honing.core.MoveCost`
    its commit record line holds, whatever its result: a skipped move still
    spent its method's episodes. An amount that could not be known is ``None``
    inside it, never 0. A campaign always sets it; ``None`` is left for a
    record built by hand.
    """

    step: int
    move: Move
    result: StepResult
    parent_id: str
    reason: str
    label: str | None = None
    release_id: str | None = None
    gate_metrics: Mapping[str, float] = field(default_factory=dict)
    metrics_from: MetricsSource | None = None
    cost: MoveCost | None = None
    skip: SkipKind | None = None

    def __post_init__(self) -> None:
        require(self.step >= 0, f"StepRecord.step must be >= 0, got {self.step}")
        require_choice(self.result, get_args(StepResult), "StepRecord.result")
        require(self.move.kind != "stop", "a stop is not a step, since the campaign advances no move for it")
        require(
            (self.release_id is not None) == (self.result == "published"),
            "a step names a release exactly when it was published",
        )
        require(self.result != "skipped" or not self.gate_metrics, "a skipped step reached no gate")
        require(self.skip is None or self.result == "skipped", "only a skipped step has a skip kind")
        if self.skip is not None:
            require_choice(self.skip, get_args(SkipKind), "StepRecord.skip")
        require(
            (self.metrics_from is None) == (self.result == "skipped"),
            "a step says whose run its gate metrics come from exactly when it was not skipped",
        )
        if self.metrics_from is not None:
            require_choice(self.metrics_from, get_args(MetricsSource), "StepRecord.metrics_from")
        require(all(math.isfinite(value) for value in self.gate_metrics.values()), "gate metrics must be finite")
        require(
            self.cost is None or isinstance(self.cost, MoveCost),
            f"StepRecord.cost must be a MoveCost or None, got {self.cost!r}",
        )


@dataclass(frozen=True)
class CampaignState:
    """What a scheduler sees when it chooses the next move.

    ``head`` and ``releases`` are the published releases. ``history`` is every
    move the campaign advanced, in order, including the rejected and skipped
    ones, and ``step`` is its length. The scheduler's own state is not here:
    the scheduler holds it.
    """

    head: HoneRelease
    releases: tuple[HoneRelease, ...]
    step: int
    history: tuple[StepRecord, ...] = ()
