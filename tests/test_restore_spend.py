"""A resumed campaign's spend, restored from the commit record of the run before it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from honing.campaign import Arm, RoundRobinScheduler, restore_scheduler
from honing.campaign.cost import CampaignBudget
from honing.core import ContractError, HarnessMoveConfig, Move, MoveCost
from honing.release import read_record
from tests.fakes.builder import build_campaign

ARMS = (
    Arm("verify", "harness", Move(kind="harness", harness=HarnessMoveConfig(label="verify"))),
    Arm("train", "weights", Move(kind="train")),
)


def _budget(limit: float = 1000.0, unit: str = "usd") -> CampaignBudget:
    return CampaignBudget(unit=unit, limit=limit, gpu_hour_usd=2.0)  # type: ignore[arg-type]


def _run(work: Path, budget: CampaignBudget, moves: int = 4) -> tuple[Path, MoveCost, RoundRobinScheduler]:
    fixture = build_campaign(work, budget=budget)
    scheduler = RoundRobinScheduler(ARMS)
    fixture.campaign.run(scheduler, max_steps=moves)
    return fixture.campaign.chain.record_path, fixture.campaign.spent, scheduler


def _rewrite(record: Path, target: Path, change: dict[int, object]) -> Path:
    """A copy of ``record`` whose move lines (numbered from 1) have their cost replaced, or removed for ``None``."""
    lines = read_record(record)
    for number, cost in change.items():
        if cost is None:
            del lines[number]["cost"]
        else:
            lines[number]["cost"] = cost
    target.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return target


@pytest.mark.unit
def test_the_restored_spend_is_the_sum_of_every_move_s_cost_in_the_record(tmp_path: Path) -> None:
    record, spent, _ = _run(tmp_path / "first", _budget())
    lines = read_record(record)
    # Release 0 is a publish with no decision and no cost; every move after it is a publish, reject or skip.
    assert lines[0]["decision"] is None and "cost" not in lines[0]
    assert sorted({line["op"] for line in lines[1:]}) == ["publish", "skip"]
    total = MoveCost()
    for line in lines[1:]:
        total = total.plus(MoveCost.from_record(line["cost"]))  # type: ignore[arg-type]
    resumed = build_campaign(tmp_path / "second", budget=_budget()).campaign

    restored = resumed.restore_spend(record)

    assert restored == resumed.spent == total == spent
    assert resumed.admits_move() and resumed.budget_report()["stopped"] is None  # type: ignore[index]


@pytest.mark.unit
def test_a_rejected_move_and_a_rollback_line_are_counted_as_their_ops_say(tmp_path: Path) -> None:
    fixture = build_campaign(tmp_path / "first", budget=_budget(), trainer_gain=-0.1)  # training is rejected
    fixture.campaign.run(RoundRobinScheduler((ARMS[1],)), max_steps=2)
    record = fixture.campaign.chain.record_path
    with record.open("a") as handle:
        handle.write(json.dumps({"op": "rollback", "from": "r0000", "to": "r0000"}) + "\n")
    assert [line["op"] for line in read_record(record)] == ["publish", "reject", "reject", "rollback"]
    resumed = build_campaign(tmp_path / "second", budget=_budget()).campaign

    assert resumed.restore_spend(record) == fixture.campaign.spent


@pytest.mark.unit
def test_a_restored_campaign_at_its_limit_admits_no_move(tmp_path: Path) -> None:
    record, spent, _ = _run(tmp_path / "first", _budget(), moves=2)
    assert spent.usd is not None and spent.usd > 0
    resumed = build_campaign(tmp_path / "second", budget=_budget(limit=spent.usd)).campaign

    resumed.restore_spend(record)

    assert not resumed.admits_move()
    assert resumed.step(RoundRobinScheduler(ARMS)) is None
    report = resumed.budget_report()
    assert report is not None and report["stopped"] == "limit" and report["spent"] == spent.usd


@pytest.mark.unit
def test_a_restored_campaign_and_its_restored_scheduler_agree_on_the_spend(tmp_path: Path) -> None:
    budget = _budget()
    record, _, _ = _run(tmp_path / "first", budget)
    resumed = build_campaign(tmp_path / "second", budget=budget).campaign
    scheduler = RoundRobinScheduler(ARMS)

    resumed.restore_spend(record)
    restore_scheduler(scheduler, record)

    charged = sum(arm.charged_usd or 0.0 for arm in scheduler.tallies.values())
    assert sum(arm.pulls for arm in scheduler.tallies.values()) == 4
    assert budget.spent(resumed.spent) == pytest.approx(charged)


@pytest.mark.unit
@pytest.mark.parametrize("missing", [True, False])
def test_a_move_whose_dollars_are_unknown_stops_a_restored_campaign_under_a_dollar_budget(
    tmp_path: Path, missing: bool
) -> None:
    record, _, _ = _run(tmp_path / "first", _budget())
    unpriced = {**read_record(record)[2]["cost"], "usd": None, "gpu_seconds": None}  # type: ignore[dict-item]
    broken = _rewrite(record, tmp_path / "broken.jsonl", {2: None if missing else unpriced})
    resumed = build_campaign(tmp_path / "second", budget=_budget()).campaign

    restored = resumed.restore_spend(broken)

    assert restored.usd is None  # unknown, never 0
    assert not resumed.admits_move()
    report = resumed.budget_report()
    assert report is not None and report["stopped"] == "unknown_cost"
    assert ("line 3 (" in str(report["reason"])) and ("no cost" if missing else "unknown usd") in str(report["reason"])


@pytest.mark.unit
def test_under_a_wall_clock_budget_only_a_line_with_no_cost_stops_a_restored_campaign(tmp_path: Path) -> None:
    record, _, _ = _run(tmp_path / "first", _budget())
    unpriced = {**read_record(record)[2]["cost"], "usd": None, "gpu_seconds": None}  # type: ignore[dict-item]
    seconds = _budget(limit=1e6, unit="wall_seconds")

    priced_by_clock = build_campaign(tmp_path / "a", budget=seconds).campaign
    priced_by_clock.restore_spend(_rewrite(record, tmp_path / "unpriced.jsonl", {2: unpriced}))
    assert priced_by_clock.admits_move()  # its seconds are known

    no_cost = build_campaign(tmp_path / "b", budget=seconds).campaign
    no_cost.restore_spend(_rewrite(record, tmp_path / "missing.jsonl", {2: None}))
    assert not no_cost.admits_move()
    assert no_cost.budget_report()["stopped"] == "unknown_cost"  # type: ignore[index]

    unbudgeted = build_campaign(tmp_path / "c").campaign
    unbudgeted.restore_spend(_rewrite(record, tmp_path / "missing2.jsonl", {2: None}))
    assert unbudgeted.admits_move() and unbudgeted.spent.usd is None


@pytest.mark.unit
def test_the_spend_is_restored_only_before_the_first_move(tmp_path: Path) -> None:
    record, _, _ = _run(tmp_path / "first", _budget())
    fixture = build_campaign(tmp_path / "second", budget=_budget())
    fixture.campaign.run(RoundRobinScheduler(ARMS), max_steps=1)

    with pytest.raises(ContractError, match="before the campaign advances a move"):
        fixture.campaign.restore_spend(record)
    assert build_campaign(tmp_path / "third").campaign.restore_spend(tmp_path / "none.jsonl") == MoveCost()
