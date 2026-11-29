"""Config factories for the baseline schedulers, for a config's ``scheduler`` slot.

Each takes ``arms``, an object from lever name to a list of steps. A step is
written as in the config's ``schedule``, plus a ``name``::

    "scheduler": {
      "factory": "honing.e2e.schedulers:ucb",
      "args": {
        "seed": 0,
        "arms": {
          "harness": [{"name": "gepa", "kind": "harness", "method": "gepa"}],
          "weights": [{"name": "sft", "kind": "train", "algorithm": "sft"}]
        }
      }
    }

The builder that runs the config parses a step into a move, so it must put
its parser in ``context.shared["parse_move"]`` before the scheduler is built.
The budget is the config's own ``budget`` block, which the builder puts in
``context.shared["budget"]``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from honing.campaign import AlternationScheduler, Arm, RoundRobinScheduler, UCBScheduler
from honing.campaign.baselines import UCB1_C
from honing.campaign.cost import CampaignBudget
from honing.core import ContractError, Move

PARSE_MOVE = "parse_move"


def round_robin(
    context: Any, arms: Mapping[str, object], seed: int = 0, admit_by_expected_cost: bool = False
) -> RoundRobinScheduler:
    return RoundRobinScheduler(
        _arms(context, arms), seed=seed, budget=_budget(context), admit_by_expected_cost=admit_by_expected_cost
    )


def alternation(
    context: Any, arms: Mapping[str, object], seed: int = 0, admit_by_expected_cost: bool = False
) -> AlternationScheduler:
    return AlternationScheduler(
        _arms(context, arms), seed=seed, budget=_budget(context), admit_by_expected_cost=admit_by_expected_cost
    )


def ucb(
    context: Any,
    arms: Mapping[str, object],
    seed: int = 0,
    c: float = UCB1_C,
    admit_by_expected_cost: bool = False,
) -> UCBScheduler:
    return UCBScheduler(
        _arms(context, arms), seed=seed, c=c, budget=_budget(context), admit_by_expected_cost=admit_by_expected_cost
    )


def _budget(context: Any) -> CampaignBudget | None:
    budget = getattr(context, "shared", {}).get("budget")
    return budget if isinstance(budget, CampaignBudget) else None


def _arms(context: Any, levers: Mapping[str, object]) -> list[Arm]:
    parse: Callable[[Mapping[str, object]], Move] | None = getattr(context, "shared", {}).get(PARSE_MOVE)
    if parse is None:
        raise ContractError("this config's builder does not parse steps into moves, so it cannot build a baseline")
    if not isinstance(levers, Mapping) or not levers:
        raise ContractError("a baseline's arms must be an object from lever name to a list of steps")
    arms = []
    for lever, steps in levers.items():
        if not isinstance(steps, list) or not steps:
            raise ContractError(f"lever {lever} must list at least one step")
        for step in steps:
            if not isinstance(step, Mapping) or not isinstance(step.get("name"), str):
                raise ContractError(f"every step of lever {lever} needs a name, got {step!r}")
            entry = {key: value for key, value in step.items() if key != "name"}
            arms.append(Arm(name=step["name"], lever=str(lever), move=parse(entry)))
    return arms
