"""Run a full-game Craftax scenario through the separate Craftax Python runtime."""

from __future__ import annotations

from typing import Any

from honing.backends.craftax.harness import AGENT, parse_harness
from honing.backends.match_runner import MatchRunner
from honing.core import HarnessSpec, RunnerSupport


class CraftaxEpisodeRunner(MatchRunner):
    """Satisfies EpisodeRunner; the base Honing process does not import the native runtime."""

    game, prefix = "Craftax", "craftax"
    support = RunnerSupport(
        agents=frozenset({AGENT}), file_kinds=frozenset({"settings", "instructions"}), programmable_loop=False
    )

    def __init__(self, *, record_video: bool = False, **settings: Any) -> None:
        super().__init__(**settings)
        self._video = record_video

    def check_spec(self, spec: HarnessSpec) -> None:
        parse_harness(spec)

    def scenario_arguments(self, scenario: Any) -> list[str]:
        video = [] if self._video else ["--no-video"]
        return ["--max-steps", str(scenario.max_steps), "--goals", ",".join(scenario.goals), *video]
