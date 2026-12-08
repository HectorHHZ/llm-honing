"""The baseline schedulers through the tank campaign's entry point, on the stand-in match process (#178)."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from honing.backends.tank.e2e import _move, build, main
from honing.campaign import AlternationScheduler, RoundRobinScheduler, UCBScheduler
from honing.core import ContractError
from honing.e2e import schedulers

REPO = Path(__file__).resolve().parents[1]
BASELINES = REPO / "configs/e2e/tank_baselines_dry_run.json"
FACTORIES = ("round_robin", "alternation", "ucb", "cheapest")

sys.path.insert(0, str(REPO / "scripts/e2e"))
from check_campaign import problems  # noqa: E402
from check_equal_budget import main as check_equal_budget  # noqa: E402
from check_equal_budget import problems as budget_problems  # noqa: E402


def _stand_in(factory: str, limit: float) -> dict[str, Any]:
    config = json.loads(BASELINES.read_text())
    config["requires"] = {}
    components = config["components"]
    components["runner"]["args"] = {"command": ["{python}", "{root}/tests/fakes/tank_match.py"]}
    # The stand-in match records no hashes of its outputs, so its rounds cannot be read back as decision traces.
    del components["method"]["args"]["traces"], components["methods"][0]["args"]["traces"]
    components["method"]["args"]["chat"]["args"]["expect_decisions"] = False
    components["scheduler"]["factory"] = f"honing.e2e.schedulers:{factory}"
    config["budget"]["limit"] = limit
    return config


def _run(tmp_path: Path, factory: str, limit: float) -> Path:
    config_path, work = tmp_path / f"{factory}.json", tmp_path / factory
    config_path.write_text(json.dumps(_stand_in(factory, limit)))
    assert main(["--config", str(config_path), "--root", str(REPO), "--work-dir", str(work)]) == 0
    return work


@pytest.mark.integration
def test_each_baseline_runs_the_config_to_its_budget_and_the_four_spend_alike(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A move's serving time, and so its dollars, depend on the machine; how many moves fit in $0.004 does too, so the
    # count is checked under fixed costs in test_each_baseline_runs_until_the_spend_reaches_its_limit.
    works = [_run(tmp_path, factory, limit=0.004) for factory in FACTORIES]

    for work in works:
        assert problems(work, []) == []
        summary = json.loads((work / "summary.json").read_text())
        budget, costs = summary["budget"], [step["cost"]["usd"] for step in summary["steps"]]
        assert budget["stopped"] == "limit"
        assert costs and all(cost > 0 for cost in costs)
        # The spend is the moves' costs, and the last move was admitted while the spend was under the limit.
        assert budget["spent"] == pytest.approx(math.fsum(costs))
        assert budget["spent"] >= budget["limit"] > budget["spent"] - costs[-1]
        assert budget["overshoot"] == pytest.approx(budget["spent"] - budget["limit"])
        lines = [json.loads(line) for line in (work / "releases/commits.jsonl").read_text().splitlines()][1:]
        assert [line["cost"]["usd"] for line in lines] == pytest.approx(costs)
    assert budget_problems(works) == []
    assert check_equal_budget([str(work) for work in works]) == 0
    assert "within one move of each other" in capsys.readouterr().out
    # The scheduler's state on every line names the arm it chose.
    records = [json.loads(line) for line in (works[2] / "releases/commits.jsonl").read_text().splitlines()]
    arms = [record["scheduler_state"]["pending"]["arm"] for record in records[1:]]
    names = {"gepa", "meta_harness", "sft", "grpo", "direction_edit"}
    assert set(arms) <= names and len(arms) == len(records) - 1
    assert all(record["scheduler"] == "ucb" for record in records[1:])
    # Every run read the config's warm-up, and every move line names its checksum.
    pinned = json.loads(BASELINES.read_text())["warmup"]["sha256"]
    for work in works:
        lines = [json.loads(line) for line in (work / "releases/commits.jsonl").read_text().splitlines()][1:]
        assert {line["scheduler_state"]["warmup"]["sha256"] for line in lines} == {pinned}


@pytest.mark.unit
def test_the_equal_budget_check_names_what_differs(tmp_path: Path) -> None:
    def summary(
        name: str, spent: float, moves: list[float | None], stopped: str = "limit", limit: float = 1.0
    ) -> Path:
        work = tmp_path / name
        work.mkdir()
        budget = {"unit": "usd", "limit": limit, "spent": spent, "stopped": stopped, "reason": "why"}
        steps = [{"move": "train", "cost": {"usd": usd, "wall_seconds": 1.0}} for usd in moves]
        (work / "summary.json").write_text(json.dumps({"budget": budget, "steps": steps}))
        return work

    alike = [summary("a", 1.2, [0.6, 0.6]), summary("b", 1.4, [0.5, 0.5, 0.4])]
    assert budget_problems(alike) == []
    apart = summary("c", 2.0, [0.5, 0.5, 0.5, 0.5])
    assert "more than the largest move's 0.6" in budget_problems([alike[0], apart])[0]
    assert "not stopped at its limit" in budget_problems([alike[0], summary("d", 0.5, [0.5], stopped="x")])[0]
    assert "is unknown" in budget_problems([alike[0], summary("e", 1.0, [None])])[0]
    assert "different budgets" in budget_problems([alike[0], summary("f", 2.0, [2.0], limit=2.0)])[0]
    assert budget_problems(alike[:1]) == ["compare at least two runs"]
    unbudgeted = tmp_path / "g"
    unbudgeted.mkdir()
    (unbudgeted / "summary.json").write_text(json.dumps({"budget": None, "steps": []}))
    assert "has no budget" in budget_problems([alike[0], unbudgeted])[0]
    assert check_equal_budget([str(alike[0]), str(apart)]) == 1


class _Context:
    def __init__(self, shared: Mapping[str, object]) -> None:
        self.shared = dict(shared)


ARMS = {
    "harness": [{"name": "gepa", "kind": "harness", "method": "gepa"}],
    "weights": [{"name": "sft", "kind": "train", "algorithm": "sft"}],
}


@pytest.mark.unit
def test_the_factories_build_each_baseline_from_named_steps() -> None:
    context = _Context({schedulers.PARSE_MOVE: _move})

    built = [
        schedulers.round_robin(context, ARMS, seed=1),
        schedulers.alternation(context, ARMS, seed=1),
        schedulers.ucb(context, ARMS, seed=1, c=0.5),
    ]

    assert [type(scheduler) for scheduler in built] == [RoundRobinScheduler, AlternationScheduler, UCBScheduler]
    assert built[0].moves == (_move(ARMS["harness"][0]), _move(ARMS["weights"][0]))


@pytest.mark.unit
def test_the_factories_refuse_arms_they_cannot_build() -> None:
    context = _Context({schedulers.PARSE_MOVE: _move})

    with pytest.raises(ContractError, match="does not parse steps"):
        schedulers.ucb(_Context({}), ARMS)
    with pytest.raises(ContractError, match="from lever name to a list"):
        schedulers.ucb(context, {})
    with pytest.raises(ContractError, match="at least one step"):
        schedulers.ucb(context, {"harness": []})
    with pytest.raises(ContractError, match="needs a name"):
        schedulers.ucb(context, {"harness": [{"kind": "harness"}]})
    with pytest.raises(ContractError, match="needs the campaign's budget"):
        schedulers.round_robin(context, ARMS, admit_by_expected_cost=True)


@pytest.mark.unit
def test_a_config_whose_arm_names_a_missing_trainer_is_refused_before_any_round(tmp_path: Path) -> None:
    config = _stand_in("ucb", 0.004)
    del config["warmup"]  # which would refuse the new arm first, for having no warm-up pulls
    config["components"]["scheduler"]["args"]["arms"]["weights"].append(
        {"name": "other", "kind": "train", "trainer": "nobody"}
    )

    with pytest.raises(ContractError, match="trainer 'nobody'"):
        build(config, REPO, tmp_path / "out")
    assert not list(tmp_path.glob("out/runs/*"))
