"""Run a full-game REA-Issac scenario through the isolated CPU simulation process."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from honing.backends.match_runner import MatchRunner
from honing.backends.rea_issac.harness import AGENT, parse_harness
from honing.core import HarnessSpec, RunnerSupport


class ReaIssacEpisodeRunner(MatchRunner):
    """Satisfies EpisodeRunner; no game installation or model package is imported."""

    game, prefix = "REA-Issac", "rea-issac"
    support = RunnerSupport(
        agents=frozenset({AGENT}), file_kinds=frozenset({"settings", "instructions"}), programmable_loop=False
    )

    @staticmethod
    def default_command(integration_dir: Path) -> list[str]:
        # The simulation is pure Python, so it runs in Honing's own interpreter.
        return [sys.executable, str(integration_dir / "scripts/match.py")]

    def check_spec(self, spec: HarnessSpec) -> None:
        parse_harness(spec)

    def scenario_arguments(self, scenario: Any) -> list[str]:
        return ["--max-ticks", str(scenario.max_ticks), "--decision-frames", str(scenario.decision_frames)]
