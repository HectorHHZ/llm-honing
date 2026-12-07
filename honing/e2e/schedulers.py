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

The warm-up history (#180) is the config's ``warmup`` block, which the builder
puts in ``context.shared["warmup"]``, so every factory a config can name reads
the same file::

    "warmup": {"path": "configs/e2e/warmup/tank.json", "sha256": "<64 hex>", "scored_start": "tank-s01"}

``path`` is relative to ``context.root``. Every factory loads it
(:func:`~honing.campaign.load_warmup`), so a run's record names its checksum
whichever scheduler ran; round-robin and alternation do not use it to choose.
Always-cheapest refuses a config without one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from honing.campaign import (
    AlternationScheduler,
    Arm,
    CheapestScheduler,
    RoundRobinScheduler,
    UCBScheduler,
    WarmupHistory,
    load_warmup,
)
from honing.campaign.baselines import UCB1_C
from honing.campaign.cost import CampaignBudget
from honing.core import ContractError, Move

PARSE_MOVE = "parse_move"
WARMUP = "warmup"
_WARMUP_KEYS = {"path", "sha256", "scored_start"}


def round_robin(
    context: Any, arms: Mapping[str, object], seed: int = 0, admit_by_expected_cost: bool = False
) -> RoundRobinScheduler:
    built = _arms(context, arms)
    return RoundRobinScheduler(
        built,
        seed=seed,
        budget=_budget(context),
        admit_by_expected_cost=admit_by_expected_cost,
        warmup=_warmup(context, built),
    )


def alternation(
    context: Any, arms: Mapping[str, object], seed: int = 0, admit_by_expected_cost: bool = False
) -> AlternationScheduler:
    built = _arms(context, arms)
    return AlternationScheduler(
        built,
        seed=seed,
        budget=_budget(context),
        admit_by_expected_cost=admit_by_expected_cost,
        warmup=_warmup(context, built),
    )


def ucb(
    context: Any,
    arms: Mapping[str, object],
    seed: int = 0,
    c: float = UCB1_C,
    admit_by_expected_cost: bool = False,
) -> UCBScheduler:
    built = _arms(context, arms)
    return UCBScheduler(
        built,
        seed=seed,
        c=c,
        budget=_budget(context),
        admit_by_expected_cost=admit_by_expected_cost,
        warmup=_warmup(context, built),
    )


def cheapest(
    context: Any, arms: Mapping[str, object], seed: int = 0, admit_by_expected_cost: bool = False
) -> CheapestScheduler:
    built = _arms(context, arms)
    return CheapestScheduler(
        built,
        seed=seed,
        budget=_budget(context),
        admit_by_expected_cost=admit_by_expected_cost,
        warmup=_warmup(context, built),
    )


def _budget(context: Any) -> CampaignBudget | None:
    budget = getattr(context, "shared", {}).get("budget")
    return budget if isinstance(budget, CampaignBudget) else None


def _warmup(context: Any, arms: list[Arm]) -> WarmupHistory | None:
    block = getattr(context, "shared", {}).get(WARMUP)
    if block is None:
        return None
    if not isinstance(block, Mapping) or set(block) != _WARMUP_KEYS:
        raise ContractError(f"a config's warmup block has exactly the keys {sorted(_WARMUP_KEYS)}, got {block!r}")
    path = block["path"]
    if not isinstance(path, str) or not path:
        raise ContractError(f"the warmup block's path must be a non-empty string, got {path!r}")
    root = getattr(context, "root", None)
    if not isinstance(root, Path):
        raise ContractError("this config's builder gives no root, so the warmup path cannot be resolved")
    return load_warmup(
        root / path, sha256=block["sha256"], arms=[arm.name for arm in arms], scored_start=block["scored_start"]
    )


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
