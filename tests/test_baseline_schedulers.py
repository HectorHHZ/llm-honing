"""The baseline schedulers (#178): round-robin, fixed alternation and UCB, on scripted histories."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from honing.campaign import AlternationScheduler, Arm, RoundRobinScheduler, UCBScheduler, restore_scheduler
from honing.campaign.baselines import (
    ArmTally,
    Pull,
    alternation_choice,
    alternation_plan,
    fits_budget,
    gain_per_cost,
    pull_from_line,
    pull_from_step,
    round_robin_choice,
    shuffled_arms,
    tally,
    ucb_choice,
)
from honing.campaign.cost import CampaignBudget
from honing.core import CampaignState, ContractError, HarnessMoveConfig, Move, MoveCost, StepRecord
from tests.fakes.builder import build_campaign

Scheduler = RoundRobinScheduler | AlternationScheduler | UCBScheduler


def _harness(name: str) -> Arm:
    return Arm(name, "harness", Move(kind="harness", harness=HarnessMoveConfig(label=name, method=name)))


def _weights(name: str) -> Arm:
    return Arm(name, "weights", Move(kind="train", trainer=name))


ARMS = (_harness("gepa"), _harness("meta_harness"), _weights("sft"), _weights("grpo"), _weights("direction_edit"))
NAMES = [arm.name for arm in ARMS]
PLAN = (("harness", ("gepa", "meta_harness")), ("weights", ("sft", "grpo", "direction_edit")))


def _cost(usd: float | None = 1.0, wall_seconds: float = 1.0) -> MoveCost:
    return MoveCost(usd=usd, wall_seconds=wall_seconds)


def _pull(
    arm: str, outcome: str = "published", gain: float = 0.0, usd: float | None = 1.0, wall_seconds: float = 1.0
) -> Pull:
    return Pull(arm, outcome, gain, _cost(usd, wall_seconds))  # type: ignore[arg-type]


def _everything(name: str) -> bool:
    return True


def _record(step: int, move: Move, outcome: str, gain: float = 0.0, usd: float = 1.0) -> StepRecord:
    cost = _cost(usd)
    if outcome in ("published", "rejected"):
        metrics = {"gate_candidate_mean": 0.5 + gain, "gate_incumbent_mean": 0.5}
        return StepRecord(
            step=step,
            move=move,
            result=outcome,  # type: ignore[arg-type]
            parent_id="r0000",
            reason="",
            release_id=f"r{step + 1:04d}" if outcome == "published" else None,
            gate_metrics=metrics,
            metrics_from="gate",
            cost=cost,
        )
    skip = None if outcome == "unset" else outcome
    return StepRecord(
        step=step, move=move, result="skipped", parent_id="r0000", reason="", cost=cost, skip=skip  # type: ignore[arg-type]
    )


@pytest.fixture(scope="module")
def head_state(tmp_path_factory: pytest.TempPathFactory) -> CampaignState:
    return build_campaign(tmp_path_factory.mktemp("head")).campaign.state()


def _drive(
    scheduler: Scheduler,
    head: CampaignState,
    outcome: Callable[[str, int], tuple[str, float, float]],
    moves: int,
) -> list[str]:
    """Run ``scheduler`` on a scripted history: ``outcome(arm, step)`` gives each move's result, gain and dollars."""
    chosen: list[str] = []
    history: list[StepRecord] = []
    for _ in range(moves):
        state = CampaignState(head=head.head, releases=head.releases, step=len(history), history=tuple(history))
        move = scheduler.next_move(state)
        if move.kind == "stop":
            break
        pending = scheduler.export_state()["pending"]
        assert isinstance(pending, dict)
        arm = str(pending["arm"])
        chosen.append(arm)
        result, gain, usd = outcome(arm, len(history))
        history.append(_record(len(history), move, result, gain, usd))
    return chosen


# ------------------------------------------------------------------ tallies and gain


@pytest.mark.unit
def test_a_published_move_earns_its_gate_gain_and_every_other_result_earns_zero() -> None:
    move = ARMS[0].move
    records = [
        _record(0, move, "published", 0.25, 2.0),
        _record(1, move, "rejected", 0.0, 1.0),
        _record(2, move, "nothing_found", 0.0, 1.0),
        _record(3, move, "unset", 0.0, 1.0),
    ]
    pulls = [pull_from_step("gepa", record) for record in records]

    assert [(p.outcome, p.gain) for p in pulls] == [
        ("published", 0.25),
        ("rejected", 0.0),
        ("nothing_found", 0.0),
        ("nothing_found", 0.0),  # a method that did not say why is taken to have found nothing
    ]
    gepa = tally(pulls, ["gepa"])["gepa"]
    assert (gepa.pulls, gepa.scored, gepa.gain, gepa.scored_usd, gepa.charged_usd) == (4, 4, 0.25, 5.0, 5.0)
    assert gain_per_cost(gepa) == pytest.approx(0.05)


@pytest.mark.unit
def test_an_infrastructure_skip_is_charged_and_counted_but_left_out_of_the_mean() -> None:
    scored = [_pull("gepa", gain=0.2, usd=1.0)]
    infra = tally([*scored, _pull("gepa", "infrastructure", usd=3.0)], ["gepa"])["gepa"]
    found = tally([*scored, _pull("gepa", "nothing_found", usd=3.0)], ["gepa"])["gepa"]
    rejected = tally([*scored, _pull("gepa", "rejected", usd=3.0)], ["gepa"])["gepa"]

    assert (infra.pulls, infra.scored, infra.charged_usd) == (2, 1, 4.0)
    assert gain_per_cost(infra) == pytest.approx(0.2)  # the mean is the scored move's alone
    assert gain_per_cost(found) == gain_per_cost(rejected) == pytest.approx(0.05)  # gain 0, charged, in the mean
    assert (found.pulls, found.scored, rejected.pulls, rejected.scored) == (2, 2, 2, 2)


@pytest.mark.unit
def test_an_infrastructure_skip_shrinks_the_arm_s_bonus() -> None:
    # gepa has the better ratio; with no infrastructure skips its reward and bonus both win.
    base = [_pull("gepa", gain=0.2), _pull("sft", gain=0.1)]
    order = ["gepa", "sft"]
    assert ucb_choice(tally(base, order), order, 1.0, _everything) == "gepa"

    # Ten failed calls leave its ratio alone but count as pulls, so the other arm's bonus overtakes it.
    failures = [_pull("gepa", "infrastructure", usd=0.5) for _ in range(10)]
    tallies = tally([*base, *failures], order)
    assert gain_per_cost(tallies["gepa"]) == pytest.approx(0.2)
    assert ucb_choice(tallies, order, 1.0, _everything) == "sft"


@pytest.mark.unit
def test_the_ratio_of_totals_beats_the_mean_of_ratios_on_a_cheap_lucky_arm() -> None:
    # direction_edit: one nearly free lucky move (ratio 200), then a dollar for nothing.
    lucky = [_pull("direction_edit", gain=0.02, usd=0.0001), _pull("direction_edit", "rejected", usd=1.0)]
    steady = [_pull("sft", gain=0.1, usd=1.0), _pull("sft", gain=0.1, usd=1.0)]
    order = ["direction_edit", "sft"]
    tallies = tally([*lucky, *steady], order)

    mean_of_ratios = (0.02 / 0.0001 + 0.0) / 2
    assert mean_of_ratios > gain_per_cost(tallies["sft"])  # the per-move mean would pick the lucky arm
    assert gain_per_cost(tallies["direction_edit"]) == pytest.approx(0.02 / 1.0001)
    assert ucb_choice(tallies, order, 0.0, _everything) == "sft"


@pytest.mark.unit
def test_ucb_tries_every_arm_once_in_its_order_before_scoring_any() -> None:
    order = ["sft", "gepa", "grpo"]
    tallies = tally([_pull("gepa", gain=0.5)], order)

    assert ucb_choice(tallies, order, 1.4, _everything) == "sft"
    tallies = tally([_pull("gepa", gain=0.5), _pull("sft")], order)
    assert ucb_choice(tallies, order, 1.4, _everything) == "grpo"


@pytest.mark.unit
def test_ucb_scores_the_normalized_ratio_plus_the_ucb1_bonus() -> None:
    order = ["gepa", "sft", "grpo"]
    pulls = [_pull("gepa", gain=0.3), _pull("sft", gain=0.1), _pull("sft", gain=0.1), _pull("grpo", "rejected")]
    tallies = tally(pulls, order)
    total = math.log(4)
    scores = {
        "gepa": 1.0 + math.sqrt(2) * math.sqrt(total / 1),
        "sft": (0.1 - 0.0) / 0.3 + math.sqrt(2) * math.sqrt(total / 2),
        "grpo": 0.0 + math.sqrt(2) * math.sqrt(total / 1),
    }

    assert ucb_choice(tallies, order, math.sqrt(2), _everything) == max(scores, key=scores.__getitem__) == "gepa"
    # The ratios are scaled between the usable arms only: without gepa, sft's is the top one, so its reward is 1.
    without = {"sft": 1.0 + math.sqrt(2) * math.sqrt(total / 2), "grpo": scores["grpo"]}
    assert ucb_choice(tallies, order, math.sqrt(2), lambda name: name != "gepa") == "sft"
    assert without["sft"] > without["grpo"]
    # With a large enough constant, grpo's single pull outweighs that.
    assert ucb_choice(tallies, order, 10.0, lambda name: name != "gepa") == "grpo"


@pytest.mark.unit
def test_ucb_scores_in_the_budget_s_unit_and_refuses_only_an_unknown_amount_in_it() -> None:
    # gepa is cheap in dollars and slow; sft is the reverse.
    pulls = [
        _pull("gepa", gain=0.1, usd=0.1, wall_seconds=100.0),
        _pull("sft", gain=0.1, usd=1.0, wall_seconds=10.0),
    ]
    order = ["gepa", "sft"]
    tallies = tally(pulls, order)

    assert ucb_choice(tallies, order, 0.0, _everything, "usd") == "gepa"
    assert ucb_choice(tallies, order, 0.0, _everything, "wall_seconds") == "sft"
    assert gain_per_cost(tallies["sft"], "wall_seconds") == pytest.approx(0.01)
    unpriced = tally([_pull("gepa", gain=0.1, usd=None), _pull("sft")], order)
    with pytest.raises(ContractError, match="gain per usd of the budget, but a move's usd is unknown"):
        ucb_choice(unpriced, order, 1.0, _everything, "usd")
    assert ucb_choice(unpriced, order, 0.0, _everything, "wall_seconds") == "gepa"  # its seconds are known


@pytest.mark.unit
def test_a_ucb_scheduler_scores_in_its_budget_s_unit(head_state: CampaignState) -> None:
    arms = (_weights("sft"), _weights("grpo"))
    # Both earn the same gain; sft costs more dollars, grpo more seconds (each _record move takes 1 second).
    usd = {"sft": 5.0, "grpo": 1.0}

    def outcome(arm: str, step: int) -> tuple[str, float, float]:
        return "published", 0.1, usd[arm]

    by_dollar = UCBScheduler(arms, c=0.0)
    by_clock = UCBScheduler(arms, c=0.0, budget=CampaignBudget(unit="wall_seconds", limit=100.0))

    assert _drive(by_dollar, head_state, outcome, 6)[2:] == ["grpo"] * 4
    # Every move took the same second, so by the clock the two tie and the first in the seeded order wins.
    assert _drive(by_clock, head_state, outcome, 6)[2:] == [by_clock.order[0]] * 4


# ------------------------------------------------------------------ round-robin and alternation


def _flat(order: Sequence[str], moves: int, usable: Callable[[str], bool]) -> list[str]:
    chosen: list[str] = []
    last: str | None = None
    for _ in range(moves):
        name = round_robin_choice(order, last, usable)
        if name is None:
            break
        chosen.append(name)
        last = name
    return chosen


def _alternating(plan: Sequence[tuple[str, Sequence[str]]], moves: int, usable: Callable[[str], bool]) -> list[str]:
    chosen: list[str] = []
    last: str | None = None
    last_in_lever: dict[str, str] = {}
    lever_of = {name: lever for lever, names in plan for name in names}
    for _ in range(moves):
        name = alternation_choice(plan, last, last_in_lever, usable)
        if name is None:
            break
        chosen.append(name)
        last, last_in_lever[lever_of[name]] = name, name
    return chosen


@pytest.mark.unit
def test_round_robin_takes_every_arm_in_turn_levers_ignored() -> None:
    assert _flat(NAMES, 7, _everything) == [*NAMES, "gepa", "meta_harness"]
    assert _flat(NAMES, 4, lambda name: name not in ("meta_harness", "sft")) == [
        "gepa",
        "grpo",
        "direction_edit",
        "gepa",
    ]
    assert _flat(NAMES, 4, lambda name: False) == []


@pytest.mark.unit
def test_alternation_alternates_levers_and_rotates_each_lever_s_arms() -> None:
    assert _alternating(PLAN, 8, _everything) == [
        "gepa",
        "sft",
        "meta_harness",
        "grpo",
        "gepa",
        "direction_edit",
        "meta_harness",
        "sft",
    ]


@pytest.mark.unit
def test_alternation_passes_over_an_unusable_arm_and_a_lever_with_none_left() -> None:
    assert _alternating(PLAN, 6, lambda name: name != "meta_harness") == [
        "gepa",
        "sft",
        "gepa",
        "grpo",
        "gepa",
        "direction_edit",
    ]
    assert _alternating(PLAN, 4, lambda name: name not in ("gepa", "meta_harness")) == [
        "sft",
        "grpo",
        "direction_edit",
        "sft",
    ]
    assert _alternating(PLAN, 4, lambda name: False) == []


# ------------------------------------------------------------------ the seeded order


@pytest.mark.unit
def test_the_same_seed_gives_the_same_order_and_another_seed_another() -> None:
    assert alternation_plan(ARMS, 0) == alternation_plan(ARMS, 0)
    assert shuffled_arms(ARMS, 0) == shuffled_arms(ARMS, 0)
    assert alternation_plan(ARMS, 0) != alternation_plan(ARMS, 1)
    assert shuffled_arms(ARMS, 0) != shuffled_arms(ARMS, 1)
    for seed in range(5):
        plan = alternation_plan(ARMS, seed)
        # Only the order inside a lever is seeded: harness always comes first.
        assert [lever for lever, _ in plan] == ["harness", "weights"]
        assert sorted(plan[0][1]) == ["gepa", "meta_harness"]
        assert sorted(plan[1][1]) == ["direction_edit", "grpo", "sft"]
        assert sorted(shuffled_arms(ARMS, seed)) == sorted(NAMES)


def _all_published(arm: str, step: int) -> tuple[str, float, float]:
    return "published", 0.1 * (1 + NAMES.index(arm)), 1.0 + step % 3


@pytest.mark.unit
@pytest.mark.parametrize("kind", [RoundRobinScheduler, AlternationScheduler, UCBScheduler])
def test_a_scheduler_s_sequence_repeats_under_its_seed_and_changes_under_another(
    kind: type[Scheduler], head_state: CampaignState
) -> None:
    def run(seed: int) -> list[str]:
        return _drive(kind(ARMS, seed=seed), head_state, _all_published, 12)

    assert run(3) == run(3)
    assert run(3) != run(4)
    assert set(run(3)) == set(NAMES)


@pytest.mark.unit
def test_round_robin_and_alternation_follow_their_seeded_orders(head_state: CampaignState) -> None:
    flat = RoundRobinScheduler(ARMS, seed=7)
    alternating = AlternationScheduler(ARMS, seed=7)

    assert _drive(flat, head_state, _all_published, 10) == _flat(flat.order, 10, _everything)
    assert _drive(alternating, head_state, _all_published, 10) == _alternating(alternating.plan, 10, _everything)


@pytest.mark.unit
@pytest.mark.parametrize("seed", range(5))
def test_round_robin_and_alternation_differ_under_the_same_seed(seed: int, head_state: CampaignState) -> None:
    flat = _drive(RoundRobinScheduler(ARMS, seed=seed), head_state, _all_published, 10)
    alternating = _drive(AlternationScheduler(ARMS, seed=seed), head_state, _all_published, 10)

    assert flat != alternating
    levers = {arm.name: arm.lever for arm in ARMS}
    assert [levers[name] for name in alternating] == ["harness", "weights"] * 5


# ------------------------------------------------------------------ exhausted arms


def _exhaust(arm_name: str) -> Callable[[str, int], tuple[str, float, float]]:
    def outcome(arm: str, step: int) -> tuple[str, float, float]:
        if arm == arm_name:
            return "exhausted", 0.0, 0.0
        return _all_published(arm, step)

    return outcome


@pytest.mark.unit
@pytest.mark.parametrize("kind", [RoundRobinScheduler, AlternationScheduler, UCBScheduler])
@pytest.mark.parametrize("exhausted", ["gepa", "sft"])
def test_an_exhausted_arm_is_never_chosen_again(
    kind: type[Scheduler], exhausted: str, head_state: CampaignState
) -> None:
    chosen = _drive(kind(ARMS, seed=0), head_state, _exhaust(exhausted), 30)

    assert len(chosen) == 30
    assert chosen.count(exhausted) == 1
    assert set(chosen) == set(NAMES)


@pytest.mark.unit
@pytest.mark.parametrize("kind", [RoundRobinScheduler, AlternationScheduler, UCBScheduler])
def test_every_arm_exhausted_stops_the_scheduler(kind: type[Scheduler], head_state: CampaignState) -> None:
    scheduler = kind(ARMS, seed=0)
    chosen = _drive(scheduler, head_state, lambda arm, step: ("exhausted", 0.0, 0.0), 30)

    assert sorted(chosen) == sorted(NAMES)
    assert all(arm.exhausted for arm in scheduler.tallies.values())


@pytest.mark.unit
def test_a_whole_exhausted_lever_leaves_alternation_on_the_other_lever(head_state: CampaignState) -> None:
    def outcome(arm: str, step: int) -> tuple[str, float, float]:
        return ("exhausted", 0.0, 0.0) if arm in ("gepa", "meta_harness") else ("rejected", 0.0, 1.0)

    chosen = _drive(AlternationScheduler(ARMS, seed=0), head_state, outcome, 12)

    assert [name for name in chosen if name in ("gepa", "meta_harness")] == ["gepa", "meta_harness"]
    assert len(chosen) == 12


# ------------------------------------------------------------------ the budget toggle

BUDGET = CampaignBudget(unit="usd", limit=10.0, gpu_hour_usd=1.0)


@pytest.mark.unit
def test_an_arm_is_admitted_only_when_its_mean_cost_fits_what_is_left() -> None:
    tallies = tally([_pull("gepa", usd=4.0), _pull("sft", usd=5.0)], ["gepa", "sft", "grpo"])
    fits = fits_budget(tallies, BUDGET)  # 1 dollar left

    assert (fits("gepa"), fits("sft")) == (False, False)
    assert fits("grpo")  # no moves yet, so no expected cost: always admitted
    wall = fits_budget(tallies, CampaignBudget(unit="wall_seconds", limit=10.0))
    assert wall("gepa") and wall("sft")  # 2 of 10 seconds spent; each move took 1


@pytest.mark.unit
def test_the_expected_cost_leaves_out_infrastructure_skips_but_the_spend_counts_them() -> None:
    # gepa's move that ran cost 2; its two failed calls cost 1 each, so 4 of the 10 dollars are spent.
    pulls = [
        _pull("gepa", usd=2.0),
        _pull("gepa", "infrastructure", usd=1.0),
        _pull("gepa", "infrastructure", usd=1.0),
    ]
    tallies = tally(pulls, ["gepa", "sft"])

    assert fits_budget(tallies, BUDGET)("gepa")  # expected 2, not the 4/3 a mean over every pull would give
    tight = CampaignBudget(unit="usd", limit=5.5, gpu_hour_usd=1.0)
    assert not fits_budget(tallies, tight)("gepa")  # 1.5 left: 2 does not fit, though 4/3 would
    only_failures = tally([_pull("sft", "infrastructure", usd=9.0)], ["gepa", "sft"])
    assert fits_budget(only_failures, BUDGET)("sft")  # no move that ran, so no expected cost


@pytest.mark.unit
@pytest.mark.parametrize("kind", [RoundRobinScheduler, UCBScheduler])
def test_the_toggle_stops_once_no_arm_fits(kind: type[Scheduler], head_state: CampaignState) -> None:
    arms = (_weights("sft"), _weights("grpo"))
    usd = {"sft": 4.0, "grpo": 5.0}
    scheduler = kind(arms, budget=BUDGET, admit_by_expected_cost=True)

    chosen = _drive(scheduler, head_state, lambda arm, step: ("rejected", 0.0, usd[arm]), 10)

    assert sorted(chosen) == ["grpo", "sft"]  # 9 dollars spent; neither 4 nor 5 fits the 1 left


@pytest.mark.unit
def test_without_the_toggle_only_the_campaign_s_budget_stops_a_baseline(head_state: CampaignState) -> None:
    scheduler = RoundRobinScheduler((_weights("sft"), _weights("grpo")), budget=BUDGET)

    assert len(_drive(scheduler, head_state, lambda arm, step: ("rejected", 0.0, 5.0), 10)) == 10


@pytest.mark.unit
def test_the_toggle_needs_a_budget() -> None:
    with pytest.raises(ContractError, match="needs the campaign's budget"):
        UCBScheduler(ARMS, admit_by_expected_cost=True)


# ------------------------------------------------------------------ arms


@pytest.mark.unit
def test_alternation_needs_a_harness_lever_of_harness_moves_and_a_weights_lever_of_train_moves() -> None:
    with pytest.raises(ContractError, match="exactly the levers harness and weights"):
        AlternationScheduler((*ARMS, Arm("prune", "compression", Move(kind="prune"))))
    with pytest.raises(ContractError, match="must be a train move"):
        AlternationScheduler((ARMS[0], Arm("odd", "weights", ARMS[1].move)))


@pytest.mark.unit
def test_arms_need_unique_names_and_a_real_move() -> None:
    with pytest.raises(ContractError, match="unique"):
        RoundRobinScheduler((ARMS[0], ARMS[0]))
    with pytest.raises(ContractError, match="at least one arm"):
        UCBScheduler(())
    with pytest.raises(ContractError, match="is a stop"):
        Arm("stop", "weights", Move(kind="stop"))
    with pytest.raises(ContractError, match="not one of"):
        tally([_pull("prune")], NAMES)


# ------------------------------------------------------------------ state and restore


@pytest.mark.unit
@pytest.mark.parametrize("kind", [RoundRobinScheduler, AlternationScheduler, UCBScheduler])
def test_the_state_is_json_native_and_restores_a_scheduler_that_continues_identically(
    kind: type[Scheduler], head_state: CampaignState
) -> None:
    scheduler = kind(ARMS, seed=5)
    _drive(scheduler, head_state, _all_published, 7)
    exported = scheduler.export_state()
    restored = kind(ARMS, seed=5)

    restored.restore_state(json.loads(json.dumps(exported)))

    assert restored.export_state() == exported
    # Both see the same move six's result next and choose alike from there.
    assert _drive(restored, head_state, _all_published, 5) == _drive(scheduler, head_state, _all_published, 5)


@pytest.mark.unit
def test_a_restored_scheduler_refuses_another_arm_list_seed_or_constant(head_state: CampaignState) -> None:
    scheduler = UCBScheduler(ARMS, seed=1)
    _drive(scheduler, head_state, _all_published, 3)
    state = scheduler.export_state()

    with pytest.raises(ContractError, match="another arm list"):
        UCBScheduler(ARMS[:-1], seed=1).restore_state(state)
    other = (*ARMS[:-1], Arm("direction_edit", "weights", Move(kind="train", trainer="other")))
    with pytest.raises(ContractError, match="another arm list"):
        UCBScheduler(other, seed=1).restore_state(state)
    with pytest.raises(ContractError, match="seed 1"):
        UCBScheduler(ARMS, seed=2).restore_state(state)
    assert state["c"] == pytest.approx(math.sqrt(2))
    with pytest.raises(ContractError, match="exploration constant"):
        UCBScheduler(ARMS, seed=1, c=0.5).restore_state(state)
    with pytest.raises(ContractError, match="tallies"):
        UCBScheduler(ARMS, seed=1).restore_state({**state, "tallies": {}})
    with pytest.raises(ContractError, match="choices"):
        UCBScheduler(ARMS, seed=1).restore_state({**state, "choices": -1})
    with pytest.raises(ContractError, match="last arm"):
        UCBScheduler(ARMS, seed=1).restore_state({**state, "last": "nope"})
    with pytest.raises(ContractError, match="per lever"):
        UCBScheduler(ARMS, seed=1).restore_state({**state, "last_in_lever": {"harness": "sft"}})
    with pytest.raises(ContractError, match="pending"):
        UCBScheduler(ARMS, seed=1).restore_state({**state, "pending": {"arm": "nope"}})
    with pytest.raises(ContractError, match="an arm tally"):
        UCBScheduler(ARMS, seed=1).restore_state({**state, "tallies": {name: {} for name in NAMES}})


CAMPAIGN_ARMS = (
    Arm("verify", "harness", Move(kind="harness", harness=HarnessMoveConfig(label="verify"))),
    Arm("train", "weights", Move(kind="train")),
)


@pytest.mark.unit
@pytest.mark.parametrize("kind", [RoundRobinScheduler, AlternationScheduler, UCBScheduler])
def test_a_scheduler_restored_from_the_record_charges_the_last_move_and_continues_identically(
    kind: type[Scheduler], tmp_path: Path
) -> None:
    budget = CampaignBudget(unit="usd", limit=1000.0, gpu_hour_usd=2.0)
    fixture = build_campaign(tmp_path, budget=budget)
    running = kind(CAMPAIGN_ARMS, seed=2)
    fixture.campaign.run(running, max_steps=4)  # train publishes; the fake method skips after its first proposal
    record = fixture.campaign.chain.record_path
    restarted = kind(CAMPAIGN_ARMS, seed=2)

    assert restore_scheduler(restarted, record)

    # The record's last state was exported before move four ran; the restored tallies include its result anyway.
    last_state = json.loads(record.read_text().splitlines()[-1])["scheduler_state"]
    assert sum(arm["pulls"] for arm in last_state["tallies"].values()) == 3
    assert sum(arm.pulls for arm in restarted.tallies.values()) == 4
    state = fixture.campaign.state()
    after_restart = CampaignState(head=state.head, releases=state.releases, step=0, history=())
    assert restarted.next_move(after_restart) == running.next_move(state)
    assert restarted.tallies == running.tallies
    ours, theirs = restarted.export_state(), running.export_state()
    assert {**ours, "pending": None} == {**theirs, "pending": None}
    assert ours["pending"]["arm"] == theirs["pending"]["arm"]  # type: ignore[index]


@pytest.mark.unit
def test_a_move_that_left_no_line_is_not_charged_on_restore(tmp_path: Path) -> None:
    fixture = build_campaign(tmp_path, budget=CampaignBudget(unit="usd", limit=1000.0, gpu_hour_usd=2.0))
    running = UCBScheduler(CAMPAIGN_ARMS)
    fixture.campaign.run(running, max_steps=2)
    record = fixture.campaign.chain.record_path
    # As if the second move had crashed before it wrote its line: the record ends on the first move's.
    lines = record.read_text().splitlines()
    record.write_text("\n".join(lines[:-1]) + "\n")
    restarted = UCBScheduler(CAMPAIGN_ARMS)

    restore_scheduler(restarted, record)

    assert sum(arm.pulls for arm in restarted.tallies.values()) == 1
    assert restarted.export_state()["pending"] is None


@pytest.mark.unit
def test_a_record_line_gives_the_same_pull_as_the_history(tmp_path: Path) -> None:
    fixture = build_campaign(tmp_path, budget=CampaignBudget(unit="usd", limit=1000.0, gpu_hour_usd=2.0))
    fixture.campaign.run(RoundRobinScheduler(CAMPAIGN_ARMS), max_steps=3)
    lines = [json.loads(line) for line in fixture.campaign.chain.record_path.read_text().splitlines()][1:]
    for line, record in zip(lines, fixture.campaign.state().history, strict=True):
        assert pull_from_line("arm", line) == pull_from_step("arm", record)
    with pytest.raises(ContractError, match="not a move's result"):
        pull_from_line("arm", {"op": "rollback", "cost": lines[0]["cost"]})
    with pytest.raises(ContractError, match="no cost"):
        pull_from_line("arm", {"op": "skip"})
    with pytest.raises(ContractError, match="no gate means"):
        pull_from_line("arm", {**lines[0], "op": "publish", "candidate": {"metrics": {}}})


@pytest.mark.unit
def test_a_step_without_a_cost_cannot_be_charged() -> None:
    record = dataclasses.replace(_record(0, ARMS[0].move, "rejected"), cost=None)
    with pytest.raises(ContractError, match="no cost"):
        pull_from_step("gepa", record)


@pytest.mark.unit
def test_an_arm_tally_round_trips_its_record() -> None:
    arm = ArmTally().plus(_pull("gepa", gain=0.1)).plus(_pull("gepa", "infrastructure"))

    assert ArmTally.from_record(json.loads(json.dumps(arm.to_record()))) == arm
