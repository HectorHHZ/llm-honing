"""Baseline schedulers that choose among a fixed list of moves: round-robin, fixed alternation, UCB, always-cheapest.

Each policy's choice is a pure function of what the arms have done so far
(:class:`Pull`, folded into an :class:`ArmTally` per arm), the arm list, and
the policy's parameters, so a hindsight table can replay it without running a
campaign. The scheduler classes are thin wrappers that turn the campaign's
history into pulls and keep the tallies in their exported state.

An arm is one named move template, and arms are grouped by lever, such as
``harness`` (GEPA, Meta-Harness) and ``weights`` (sft, grpo, a direction
edit). Round-robin and UCB ignore the levers; alternation takes harness, then
weights, in turn. The order the arms are taken in is shuffled once from a
seed, so repeat runs are not the same sequence, and the same seed gives the
same one. Alternation shuffles only the order inside each lever.

What a move earned is its gate gain: the candidate's gate mean less the
incumbent's, which is the mean per-task paired difference, for a published
move. A rejected move and a skip whose method found nothing earn 0. A skip
from infrastructure (a failed chat call, a crashed proposer) earns nothing and
says nothing about the arm, so it counts as a pull but stays out of the arm's
gain and cost. An exhausted skip (the method cannot run again under its
settings) removes the arm from every policy's choices; with every arm
exhausted the scheduler stops. Every move is charged to the spend, whatever
its result.

Only a budget stops these schedulers otherwise. The campaign's own budget stops
admitting moves once the spend reaches the limit. With
``admit_by_expected_cost``, the scheduler also passes over an arm whose
expected cost, the mean of what its moves that ran (not its infrastructure
skips) have cost in the budget's unit, is more than what is left, and stops
once no arm fits. An arm with no such moves yet has no expected cost and is
always admitted.

A scheduler can be given a frozen warm-up history
(:mod:`honing.campaign.warmup`), what each arm gained and cost on development
starts. It is kept apart from the scheduler's own pulls: UCB scores the two
together, always-cheapest estimates costs from the warm-up alone, and
round-robin and alternation do not read it. None of them folds a move into
it, exports it, or counts its cost as spent; the state names its checksum so a
record says which warm-up a run read, and a restore under another warm-up is
refused.

Always-cheapest takes the usable arm with the lowest expected cost, the mean
cost of its warm-up pulls that ran, in the budget's unit. The estimate is fixed
before any move runs, so the ranking never changes; an exhausted arm is passed
over for the next cheapest. Equal estimates go by the seeded order.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

from honing.campaign.cost import BudgetUnit, CampaignBudget
from honing.core import (
    SCHEDULER_STATE_VERSION_KEY,
    CampaignState,
    ContractError,
    Move,
    MoveCost,
    StepRecord,
    require,
)
from honing.release import read_record

if TYPE_CHECKING:
    from honing.campaign.warmup import WarmupHistory

PullOutcome = Literal["published", "rejected", "nothing_found", "infrastructure", "exhausted"]
#: UCB1's exploration constant, sqrt(2), for rewards in [0, 1].
UCB1_C = math.sqrt(2.0)
#: The least an arm's moves are taken to cost, in the budget's unit, so a free arm's ratio stays finite.
COST_FLOOR = 1e-6


@dataclass(frozen=True)
class Arm:
    """One move a baseline can choose, by name, and the lever it belongs to."""

    name: str
    lever: str
    move: Move

    def __post_init__(self) -> None:
        require(bool(self.name) and bool(self.lever), "an arm needs a name and a lever")
        require(self.move.kind != "stop", f"arm {self.name} is a stop; an arm is a move to run")


@dataclass(frozen=True)
class Pull:
    """One move an arm made: how it ended, what it earned, and what it cost."""

    arm: str
    outcome: PullOutcome
    gain: float
    cost: MoveCost

    def __post_init__(self) -> None:
        require(self.outcome in get_args(PullOutcome), f"unknown pull outcome {self.outcome!r}")
        require(math.isfinite(self.gain), f"a pull's gain must be finite, got {self.gain}")
        require(self.outcome == "published" or self.gain == 0.0, "only a published move earns a gain")


@dataclass(frozen=True)
class ArmTally:
    """What one arm's pulls add up to.

    ``pulls`` counts every move, and ``charged_*`` is every move's cost, for
    the budget. ``scored``, ``gain`` and ``scored_*`` leave out the
    infrastructure skips: they are the moves that ran. Costs are kept in both
    budget units, dollars and wall seconds. A dollar amount is ``None`` once
    any of its moves' dollars were unknown.
    """

    pulls: int = 0
    scored: int = 0
    gain: float = 0.0
    scored_usd: float | None = 0.0
    scored_wall_seconds: float = 0.0
    charged_usd: float | None = 0.0
    charged_wall_seconds: float = 0.0
    exhausted: bool = False

    def plus(self, pull: Pull) -> ArmTally:
        usd, wall = pull.cost.usd, pull.cost.wall_seconds
        ran = pull.outcome != "infrastructure"
        return ArmTally(
            pulls=self.pulls + 1,
            scored=self.scored + ran,
            gain=self.gain + (pull.gain if ran else 0.0),
            scored_usd=_plus(self.scored_usd, usd) if ran else self.scored_usd,
            scored_wall_seconds=self.scored_wall_seconds + (wall if ran else 0.0),
            charged_usd=_plus(self.charged_usd, usd),
            charged_wall_seconds=self.charged_wall_seconds + wall,
            exhausted=self.exhausted or pull.outcome == "exhausted",
        )

    def merged(self, other: ArmTally) -> ArmTally:
        """This tally and ``other`` added together, such as a warm-up prior and a run's own pulls."""
        return ArmTally(
            pulls=self.pulls + other.pulls,
            scored=self.scored + other.scored,
            gain=self.gain + other.gain,
            scored_usd=_plus(self.scored_usd, other.scored_usd),
            scored_wall_seconds=self.scored_wall_seconds + other.scored_wall_seconds,
            charged_usd=_plus(self.charged_usd, other.charged_usd),
            charged_wall_seconds=self.charged_wall_seconds + other.charged_wall_seconds,
            exhausted=self.exhausted or other.exhausted,
        )

    def charged(self, unit: BudgetUnit) -> float | None:
        """Every move's cost in ``unit``."""
        return self.charged_usd if unit == "usd" else self.charged_wall_seconds

    def scored_cost(self, unit: BudgetUnit) -> float | None:
        """The cost in ``unit`` of the moves that ran."""
        return self.scored_usd if unit == "usd" else self.scored_wall_seconds

    def to_record(self) -> dict[str, object]:
        return dataclasses.asdict(self)

    @classmethod
    def from_record(cls, record: object) -> ArmTally:
        names = {f.name for f in dataclasses.fields(cls)}
        if not isinstance(record, Mapping) or set(record) != names:
            raise ContractError(f"an arm tally has keys {sorted(names)}, got {record!r}")
        return cls(**record)


def _plus(left: float | None, right: float | None) -> float | None:
    return None if left is None or right is None else left + right


def tally(pulls: Sequence[Pull], arms: Sequence[str]) -> dict[str, ArmTally]:
    """Each arm's tally after ``pulls``. A pull of an arm not in ``arms`` is refused."""
    tallies = dict.fromkeys(arms, ArmTally())
    for pull in pulls:
        if pull.arm not in tallies:
            raise ContractError(f"a pull names arm {pull.arm!r}, which is not one of {list(arms)}")
        tallies[pull.arm] = tallies[pull.arm].plus(pull)
    return tallies


def pull_from_step(arm: str, record: StepRecord) -> Pull:
    """The pull a campaign's history records for one move the scheduler chose."""
    if record.cost is None:
        raise ContractError(f"step {record.step} has no cost, so a baseline cannot charge it")
    return _pull(arm, record.result, record.skip, record.gate_metrics, record.cost)


def pull_from_line(arm: str, line: Mapping[str, object]) -> Pull:
    """The pull a commit record line holds for one move: a publish, a reject or a skip line."""
    op, cost = line.get("op"), line.get("cost")
    if not isinstance(cost, Mapping):
        raise ContractError(f"the {op} line has no cost, so a baseline cannot charge it")
    metrics: Mapping[str, object] = {}
    if op in ("publish", "reject"):
        candidate = line.get("candidate")
        metrics = candidate.get("metrics", {}) if isinstance(candidate, Mapping) else {}
    result = {"publish": "published", "reject": "rejected", "skip": "skipped"}.get(str(op))
    if result is None:
        raise ContractError(f"a {op} line is not a move's result")
    skip = line.get("skip")
    return _pull(arm, result, skip, metrics, MoveCost.from_record(cost))


def _pull(arm: str, result: str, skip: object, metrics: Mapping[str, object], cost: MoveCost) -> Pull:
    if result == "skipped":
        # A method that does not say why proposed nothing is taken to have found nothing.
        outcome = skip if skip in ("infrastructure", "exhausted") else "nothing_found"
        return Pull(arm, outcome, 0.0, cost)  # type: ignore[arg-type]
    if result == "rejected":
        return Pull(arm, "rejected", 0.0, cost)
    candidate, incumbent = metrics.get("gate_candidate_mean"), metrics.get("gate_incumbent_mean")
    if not isinstance(candidate, (int, float)) or not isinstance(incumbent, (int, float)):
        raise ContractError("a published move's record has no gate means, so its gain is unknown")
    # Both means are over the same tasks (EvaluationResult pairs them), so this is the mean paired difference.
    return Pull(arm, "published", float(candidate) - float(incumbent), cost)


# ------------------------------------------------------------------ policies


def shuffled_arms(arms: Sequence[Arm], seed: int) -> tuple[str, ...]:
    """Every arm's name in a seeded order, levers ignored."""
    names = [arm.name for arm in arms]
    random.Random(seed).shuffle(names)
    return tuple(names)


#: Alternation's levers, in the order it takes them.
ALTERNATION_LEVERS = ("harness", "weights")


def alternation_plan(arms: Sequence[Arm], seed: int) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Harness then weights, each lever's arms in a seeded order."""
    rng = random.Random(seed)
    plan = []
    for lever in ALTERNATION_LEVERS:
        names = [arm.name for arm in arms if arm.lever == lever]
        rng.shuffle(names)
        plan.append((lever, tuple(names)))
    return tuple(plan)


def round_robin_choice(order: Sequence[str], last: str | None, usable: Callable[[str], bool]) -> str | None:
    """The next usable arm in ``order`` after the last one chosen, wrapping around; ``None`` if none is usable."""
    start = list(order).index(last) + 1 if last is not None else 0
    for offset in range(len(order)):
        name = order[(start + offset) % len(order)]
        if usable(name):
            return name
    return None


def alternation_choice(
    plan: Sequence[tuple[str, Sequence[str]]],
    last: str | None,
    last_in_lever: Mapping[str, str],
    usable: Callable[[str], bool],
) -> str | None:
    """The next lever after the last one chosen, and in it the next arm after its last; ``None`` if none is usable.

    ``plan`` is the levers in order, each with its arms in order. A lever with
    no usable arm is passed over for the next one.
    """
    lever_of = {name: lever for lever, names in plan for name in names}
    levers = [lever for lever, _ in plan]
    start = levers.index(lever_of[last]) + 1 if last is not None else 0
    for offset in range(len(plan)):
        lever, names = plan[(start + offset) % len(plan)]
        previous = last_in_lever.get(lever)
        first = list(names).index(previous) + 1 if previous is not None else 0
        for inner in range(len(names)):
            name = names[(first + inner) % len(names)]
            if usable(name):
                return name
    return None


def gain_per_cost(arm: ArmTally, unit: BudgetUnit = "usd") -> float:
    """Total gain over total cost in ``unit``, for the moves that ran; 0 for an arm with none."""
    if arm.scored == 0:
        return 0.0
    cost = arm.scored_cost(unit)
    if cost is None:
        raise ContractError(f"UCB scores gain per {unit} of the budget, but a move's {unit} is unknown")
    return arm.gain / max(cost, COST_FLOOR)


def ucb_choice(
    tallies: Mapping[str, ArmTally],
    order: Sequence[str],
    c: float,
    usable: Callable[[str], bool],
    unit: BudgetUnit = "usd",
) -> str | None:
    """UCB1 on gain per unit of cost: an untried arm first, in ``order``; then the highest score.

    ``None`` if no arm is usable. An arm's reward is its ratio of total gain to
    total cost in ``unit``, the budget's, scaled to
    [0, 1] between the lowest and highest ratio of the usable arms (all 0 when
    they are equal). Its bonus is ``c * sqrt(ln N / n)``, ``n`` its pulls and
    ``N`` every arm's. Ties go to the earlier arm in ``order``.
    """
    candidates = [name for name in order if usable(name)]
    if not candidates:
        return None
    for name in candidates:
        if tallies[name].pulls == 0:
            return name
    ratios = {name: gain_per_cost(tallies[name], unit) for name in candidates}
    low, high = min(ratios.values()), max(ratios.values())
    total = sum(arm.pulls for arm in tallies.values())

    def score(name: str) -> float:
        reward = (ratios[name] - low) / (high - low) if high > low else 0.0
        return reward + c * math.sqrt(math.log(total) / tallies[name].pulls)

    return max(candidates, key=lambda name: (score(name), -candidates.index(name)))


def merged(prior: Mapping[str, ArmTally], tallies: Mapping[str, ArmTally]) -> dict[str, ArmTally]:
    """Each arm's warm-up ``prior`` and its run ``tallies`` added together."""
    return {name: prior[name].merged(arm) for name, arm in tallies.items()}


def spent(tallies: Mapping[str, ArmTally], unit: BudgetUnit) -> float:
    """What a run's moves have cost in ``unit``, an unknown amount left out (the campaign stops on one)."""
    charged = [arm.charged(unit) for arm in tallies.values()]
    return sum(value for value in charged if value is not None)


def fits_budget(
    tallies: Mapping[str, ArmTally], budget: CampaignBudget, prior: Mapping[str, ArmTally] | None = None
) -> Callable[[str], bool]:
    """Whether an arm's expected cost fits what is left of the budget.

    The expected cost is the mean, in the budget's unit, of the arm's moves
    that ran, warm-up ``prior`` included: an infrastructure skip says nothing
    about what a move costs. An arm with no such moves, or whose cost is
    unknown, is admitted. What is left counts the run's ``tallies`` only,
    since the warm-up was spent on other starts.
    """
    left = budget.limit - spent(tallies, budget.unit)
    expected = tallies if prior is None else merged(prior, tallies)

    def fits(name: str) -> bool:
        arm = expected[name]
        cost = arm.scored_cost(budget.unit)
        return arm.scored == 0 or cost is None or cost / arm.scored <= left

    return fits


def cost_estimates(prior: Mapping[str, ArmTally], unit: BudgetUnit = "usd") -> dict[str, float]:
    """Each arm's mean cost in ``unit`` over its warm-up pulls that ran.

    Refused for an arm with no such pull, or whose cost in ``unit`` is
    unknown: always-cheapest would otherwise rank it on a number nobody
    measured.
    """
    estimates = {}
    for name, arm in prior.items():
        cost = arm.scored_cost(unit)
        if arm.scored == 0:
            raise ContractError(f"arm {name} has no warm-up pull that ran, so its cost cannot be estimated")
        if cost is None:
            raise ContractError(f"arm {name}'s warm-up {unit} is unknown, so its cost cannot be estimated")
        estimates[name] = cost / arm.scored
    return estimates


def cheapest_choice(estimates: Mapping[str, float], order: Sequence[str], usable: Callable[[str], bool]) -> str | None:
    """The usable arm with the lowest estimate, ties to the earlier in ``order``; ``None`` if none is usable."""
    candidates = [name for name in order if usable(name)]
    if not candidates:
        return None
    return min(candidates, key=lambda name: (estimates[name], candidates.index(name)))


# ---------------------------------------------------------------- schedulers


class _BaselineScheduler:
    """What the three baselines share: the arms, their tallies, the pending choice, and the state."""

    name: str
    #: 2 added the warm-up's checksum (#180).
    state_schema_version = 2

    def __init__(
        self,
        arms: Sequence[Arm],
        *,
        seed: int = 0,
        budget: CampaignBudget | None = None,
        admit_by_expected_cost: bool = False,
        warmup: WarmupHistory | None = None,
    ) -> None:
        require(len(arms) > 0, "a baseline scheduler needs at least one arm")
        names = [arm.name for arm in arms]
        require(len(set(names)) == len(names), f"arm names must be unique, got {names}")
        if admit_by_expected_cost and budget is None:
            raise ContractError("admit_by_expected_cost needs the campaign's budget")
        self._arms = {arm.name: arm for arm in arms}
        self._seed = seed
        self._budget = budget
        self._admit_by_expected_cost = admit_by_expected_cost
        self._digest = _arms_digest(arms)
        self._tallies = tally((), names)
        self._warmup = warmup
        # Frozen: nothing folds into it or exports it, so no scored move can reach it.
        self._prior = warmup.prior(names) if warmup is not None else tally((), names)
        self._last: str | None = None
        self._last_in_lever: dict[str, str] = {}
        self._choices = 0
        self._pending: dict[str, object] | None = None

    @property
    def moves(self) -> tuple[Move, ...]:
        """Every arm's move, so a campaign can refuse one it cannot run before the first move."""
        return tuple(arm.move for arm in self._arms.values())

    @property
    def tallies(self) -> Mapping[str, ArmTally]:
        """The arms' own pulls in this run, without the warm-up."""
        return dict(self._tallies)

    @property
    def prior(self) -> Mapping[str, ArmTally]:
        """The warm-up's tallies, all zero without one."""
        return dict(self._prior)

    def _fits(self) -> Callable[[str], bool] | None:
        if not self._admit_by_expected_cost or self._budget is None:
            return None
        return fits_budget(self._tallies, self._budget, self._prior)

    def _choose(self, usable: Callable[[str], bool]) -> str | None:
        raise NotImplementedError

    def next_move(self, state: CampaignState) -> Move:
        self._settle_pending(state.history)
        fits = self._fits()

        def usable(name: str) -> bool:
            return not self._tallies[name].exhausted and (fits is None or fits(name))

        chosen = self._choose(usable)
        if chosen is None:
            return Move(kind="stop")
        self._pending = {"arm": chosen, "step": state.step, "choice": self._choices}
        self._choices += 1
        self._last = chosen
        self._last_in_lever[self._arms[chosen].lever] = chosen
        return self._arms[chosen].move

    def _settle_pending(self, history: Sequence[StepRecord]) -> None:
        if self._pending is None:
            return
        pending, self._pending = self._pending, None
        step = pending["step"]
        assert isinstance(step, int)
        # A move that raised before it was recorded has no step; there is nothing to charge.
        if step < len(history) and history[step].step == step:
            self._fold(pull_from_step(str(pending["arm"]), history[step]))

    def _fold(self, pull: Pull) -> None:
        self._tallies[pull.arm] = self._tallies[pull.arm].plus(pull)

    def export_state(self) -> Mapping[str, object]:
        return {
            SCHEDULER_STATE_VERSION_KEY: self.state_schema_version,
            "arms": self._digest,
            "seed": self._seed,
            "warmup": None if self._warmup is None else self._warmup.record(),
            "choices": self._choices,
            "pending": None if self._pending is None else dict(self._pending),
            "last": self._last,
            "last_in_lever": dict(self._last_in_lever),
            "tallies": {name: arm.to_record() for name, arm in self._tallies.items()},
        }

    def restore_state(self, state: Mapping[str, object]) -> None:
        if state.get("arms") != self._digest:
            raise ContractError("the state is for another arm list: its arms' names, levers or moves differ")
        if state.get("seed") != self._seed:
            raise ContractError(f"the state is for seed {state.get('seed')!r}, but this scheduler has {self._seed}")
        warmup = None if self._warmup is None else self._warmup.record()
        if state.get("warmup") != warmup:
            raise ContractError(
                f"the state is for warm-up {state.get('warmup')!r}, but this scheduler read {warmup!r}"
            )
        tallies, choices, pending = state.get("tallies"), state.get("choices"), state.get("pending")
        last, last_in_lever = state.get("last"), state.get("last_in_lever")
        if not isinstance(tallies, Mapping) or set(tallies) != set(self._arms):
            raise ContractError(f"the state's tallies must name exactly the arms {sorted(self._arms)}")
        if isinstance(choices, bool) or not isinstance(choices, int) or choices < 0:
            raise ContractError(f"the state's choices must be an integer >= 0, got {choices!r}")
        if last is not None and last not in self._arms:
            raise ContractError(f"the state's last arm {last!r} is not an arm")
        if not isinstance(last_in_lever, Mapping) or not all(
            name in self._arms and self._arms[name].lever == lever for lever, name in last_in_lever.items()
        ):
            raise ContractError(f"the state's last arm per lever is not this arm list's: {last_in_lever!r}")
        if pending is not None and (not isinstance(pending, Mapping) or pending.get("arm") not in self._arms):
            raise ContractError(f"the state's pending choice is not an arm: {pending!r}")
        self._tallies = {name: ArmTally.from_record(tallies[name]) for name in self._arms}
        self._choices = choices
        self._last = last
        self._last_in_lever = dict(last_in_lever)
        self._pending = None if pending is None else dict(pending)

    def restore_from_record(self, record_path: Path) -> None:
        """Charge the pending move from the commit record, which the restored state was exported before.

        :func:`~honing.campaign.restore_scheduler` calls it after
        :meth:`restore_state`. The record's line for that move carries the
        state exported at its choice, so the line whose pending choice is this
        one is the move's result. With no such line, the move did not finish
        and nothing is charged.
        """
        if self._pending is None:
            return
        pending, self._pending = self._pending, None
        for line in reversed(read_record(record_path)):
            state = line.get("scheduler_state")
            if line.get("op") not in ("publish", "reject", "skip") or line.get("scheduler") != self.name:
                continue
            if isinstance(state, Mapping) and state.get("pending") == pending:
                self._fold(pull_from_line(str(pending["arm"]), line))
                return


def _arms_digest(arms: Sequence[Arm]) -> str:
    """A digest of each arm's name, lever and move, in the order given."""
    listing = [[arm.name, arm.lever, dataclasses.asdict(arm.move)] for arm in arms]
    return hashlib.sha256(json.dumps(listing, sort_keys=True, default=str).encode()).hexdigest()[:16]


class RoundRobinScheduler(_BaselineScheduler):
    """Takes every arm in turn, levers ignored, in a seeded order. An exhausted arm is passed over."""

    name = "round_robin"

    def __init__(
        self,
        arms: Sequence[Arm],
        *,
        seed: int = 0,
        budget: CampaignBudget | None = None,
        admit_by_expected_cost: bool = False,
        warmup: WarmupHistory | None = None,
    ) -> None:
        super().__init__(arms, seed=seed, budget=budget, admit_by_expected_cost=admit_by_expected_cost, warmup=warmup)
        self._order = shuffled_arms(arms, seed)

    @property
    def order(self) -> tuple[str, ...]:
        """The arms in their seeded order."""
        return self._order

    def _choose(self, usable: Callable[[str], bool]) -> str | None:
        return round_robin_choice(self._order, self._last, usable)


class AlternationScheduler(_BaselineScheduler):
    """Alternates a harness move and a weights move, harness first, each lever's arms in turn.

    The levers are exactly ``harness`` (harness moves) and ``weights`` (train
    moves), always in that order, as BetterTogether alternates; only the order
    of the arms inside each lever is seeded. An exhausted arm is passed over
    for the next one in its lever, and a lever with none left for the other.
    """

    name = "alternation"

    def __init__(
        self,
        arms: Sequence[Arm],
        *,
        seed: int = 0,
        budget: CampaignBudget | None = None,
        admit_by_expected_cost: bool = False,
        warmup: WarmupHistory | None = None,
    ) -> None:
        levers = {arm.lever for arm in arms}
        if levers != set(ALTERNATION_LEVERS):
            raise ContractError(f"alternation needs exactly the levers harness and weights, got {sorted(levers)}")
        for arm in arms:
            expected = "harness" if arm.lever == "harness" else "train"
            if arm.move.kind != expected:
                raise ContractError(f"arm {arm.name} on the {arm.lever} lever must be a {expected} move")
        super().__init__(arms, seed=seed, budget=budget, admit_by_expected_cost=admit_by_expected_cost, warmup=warmup)
        self._plan = alternation_plan(arms, seed)

    @property
    def plan(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """Harness then weights, each with its arms in their seeded order."""
        return self._plan

    def _choose(self, usable: Callable[[str], bool]) -> str | None:
        return alternation_choice(self._plan, self._last, self._last_in_lever, usable)


class UCBScheduler(_BaselineScheduler):
    """UCB1 over every arm, levers ignored, scored on gate gain per unit of cost (:func:`ucb_choice`).

    Cost is in the budget's unit, dollars without a budget. ``c`` is part of
    the state, so a restore with another constant is refused.
    """

    name = "ucb"

    def __init__(
        self,
        arms: Sequence[Arm],
        *,
        seed: int = 0,
        c: float = UCB1_C,
        budget: CampaignBudget | None = None,
        admit_by_expected_cost: bool = False,
        warmup: WarmupHistory | None = None,
    ) -> None:
        require(math.isfinite(c) and c >= 0, f"the exploration constant must be finite and >= 0, got {c}")
        super().__init__(arms, seed=seed, budget=budget, admit_by_expected_cost=admit_by_expected_cost, warmup=warmup)
        self._c = c
        self._unit: BudgetUnit = budget.unit if budget is not None else "usd"
        self._order = shuffled_arms(arms, seed)

    @property
    def order(self) -> tuple[str, ...]:
        """The arms in their seeded order, which untried arms are taken in and ties go by."""
        return self._order

    def _choose(self, usable: Callable[[str], bool]) -> str | None:
        return ucb_choice(merged(self._prior, self._tallies), self._order, self._c, usable, self._unit)

    def export_state(self) -> Mapping[str, object]:
        return {**super().export_state(), "c": self._c}

    def restore_state(self, state: Mapping[str, object]) -> None:
        if state.get("c") != self._c:
            raise ContractError(
                f"the state is for exploration constant {state.get('c')!r}, but this one has {self._c}"
            )
        super().restore_state(state)


class CheapestScheduler(_BaselineScheduler):
    """Always takes the usable arm with the lowest expected cost, from a warm-up history (:func:`cheapest_choice`).

    The estimate is each arm's mean warm-up cost per move that ran, in the
    budget's unit (dollars without a budget), fixed when the scheduler is
    built: the run's own costs never change it. A warm-up is required, and
    every arm must have a known estimate (:func:`cost_estimates`).
    Keep-current is not an arm. ``admit_by_expected_cost`` uses the same
    estimate.
    """

    name = "cheapest"

    def __init__(
        self,
        arms: Sequence[Arm],
        *,
        warmup: WarmupHistory | None,
        seed: int = 0,
        budget: CampaignBudget | None = None,
        admit_by_expected_cost: bool = False,
    ) -> None:
        if warmup is None:
            raise ContractError("always-cheapest estimates each arm's cost from a warm-up history, and has none")
        super().__init__(arms, seed=seed, budget=budget, admit_by_expected_cost=admit_by_expected_cost, warmup=warmup)
        self._unit: BudgetUnit = budget.unit if budget is not None else "usd"
        self._order = shuffled_arms(arms, seed)
        self._estimates = cost_estimates(self._prior, self._unit)

    @property
    def order(self) -> tuple[str, ...]:
        """The arms in their seeded order, which ties go by."""
        return self._order

    @property
    def estimates(self) -> Mapping[str, float]:
        """Each arm's expected cost in the budget's unit."""
        return dict(self._estimates)

    def _fits(self) -> Callable[[str], bool] | None:
        if not self._admit_by_expected_cost or self._budget is None:
            return None
        left = self._budget.limit - spent(self._tallies, self._budget.unit)
        return lambda name: self._estimates[name] <= left

    def _choose(self, usable: Callable[[str], bool]) -> str | None:
        return cheapest_choice(self._estimates, self._order, usable)
