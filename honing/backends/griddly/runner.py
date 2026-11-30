"""Run a Griddly Spiders level through the native Griddly process."""

from __future__ import annotations

import copy
import random
from typing import Any

from honing.backends.griddly.harness import AGENT, parse_harness
from honing.backends.match_runner import MatchRunner, runtime_python
from honing.core import HarnessSpec, RunnerSupport

__all__ = ["GriddlyEpisodeRunner", "runtime_python"]


class GriddlyEpisodeRunner(MatchRunner):
    """Satisfies EpisodeRunner; the base Honing process does not import Griddly."""

    game, prefix = "Griddly", "spiders"
    support = RunnerSupport(
        agents=frozenset({AGENT}), file_kinds=frozenset({"settings", "instructions"}), programmable_loop=False
    )

    def __init__(self, *, sample: bool = False, **settings: Any) -> None:
        super().__init__(**settings)
        self._sample = sample

    def sampling(self) -> GriddlyEpisodeRunner:
        """This runner, but each action is drawn from the policy's distribution instead of its top option."""
        sampled = copy.copy(self)
        sampled._sample = True
        return sampled

    def check_spec(self, spec: HarnessSpec) -> None:
        parse_harness(spec)

    def scenario_arguments(self, scenario: Any) -> list[str]:
        arguments = ["--level", str(scenario.level_id), "--max-steps", str(scenario.max_steps)]
        if self._sample:
            arguments += ["--sample", "--policy-seed", str(random.SystemRandom().randrange(2**32))]
        return arguments
