"""The runner shared by the native game integrations (Griddly, Craftax, REA-Issac): one match process per episode.

The match is the integration's ``scripts/match.py``, run in the integration's own Python, so Honing never imports
the game. It reads the harness from ``<run>.harness``, asks the decision server for every decision, and writes
``result.json`` and ``decisions.jsonl`` under ``<run>``. When it cannot read the harness it writes ``error.json``
with kind ``harness`` and exits non-zero.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from honing.core import (
    CampaignRuleError,
    ContractError,
    EpisodeOutcome,
    HarnessSpec,
    PolicyEndpoints,
    PolicyRef,
    RunnerSupport,
    Task,
)
from honing.harness.endpoints import resolve_endpoint
from honing.harness.files import write_harness
from honing.harness.processes import Slots, run_logged


def runtime_python(integration_dir: Path) -> str:
    """The interpreter of the integration's own environment, ``<integration>/.venv``."""
    return str(integration_dir / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))


class MatchRunner:
    """Satisfies EpisodeRunner by playing each episode as one match process.

    A game subclasses it and sets ``game`` (its name in errors), ``prefix`` (of its run directories) and
    ``support``, and gives ``check_spec`` and ``scenario_arguments``.
    """

    game: ClassVar[str]
    prefix: ClassVar[str]
    support: RunnerSupport

    def __init__(
        self,
        *,
        suite: Any,
        endpoints: PolicyEndpoints,
        integration_dir: Path,
        runs_dir: Path,
        command: Sequence[str] | None = None,
        environment: Mapping[str, str] | None = None,
        concurrency: int = 1,
    ) -> None:
        self.suite, self.runs_dir = suite, runs_dir.resolve()
        self._endpoints, self._integration = endpoints, integration_dir.resolve()
        self._command = list(command or self.default_command(self._integration))
        self._environment = dict(environment or {})
        self._slots = Slots(concurrency)

    @staticmethod
    def default_command(integration_dir: Path) -> list[str]:
        return [runtime_python(integration_dir), str(integration_dir / "scripts/match.py")]

    def check_spec(self, spec: HarnessSpec) -> None:
        raise NotImplementedError

    def scenario_arguments(self, scenario: Any) -> list[str]:
        """The match's arguments for this game's scenario, after the policy, the seed and before the paths."""
        raise NotImplementedError

    async def run(self, spec: HarnessSpec, task: Task, policy: PolicyRef) -> EpisodeOutcome:
        self.check_spec(spec)
        scenario = self.suite.scenario(task.task_id)
        endpoint = await resolve_endpoint(self._endpoints, policy)
        if endpoint.runtime != "jev_decision":
            raise ContractError(f"{self.game} needs a typed Jev decision endpoint")
        # The run is named here, never after a task or checkpoint name, which could be any path.
        name = f"{self.prefix}-s{scenario.seed}-{uuid.uuid4().hex[:12]}"
        out, harness = self.runs_dir / name, self.runs_dir / f"{name}.harness"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        write_harness(spec, harness)
        arguments = [
            *self._command,
            *("--policy", "model", "--decision-server", endpoint.base_url),
            *("--policy-checksum", policy.checkpoint.checksum, "--seed", str(scenario.seed)),
            *self.scenario_arguments(scenario),
            *("--harness-dir", str(harness), "--out", str(out)),
        ]
        async with self._slots():
            code = await run_logged(
                arguments, cwd=self._integration, log=self.runs_dir / f"{name}.log", environment=self._environment
            )
        return outcome(task, spec, policy, code, out)


def outcome(task: Task, spec: HarnessSpec, policy: PolicyRef, code: int, out: Path) -> EpisodeOutcome:
    """The episode's outcome from what the match wrote under ``out``. A harness it could not read breaks a rule."""
    error = out / "error.json"
    if code and error.exists():
        report = json.loads(error.read_text(encoding="utf-8"))
        if report.get("kind") == "harness":
            raise CampaignRuleError("harness_readable", report["error"])
    result = out / "result.json"
    summary = json.loads(result.read_text(encoding="utf-8")) if result.exists() else {}
    return EpisodeOutcome(
        task_id=task.task_id,
        spec_id=spec.spec_id,
        policy_checksum=policy.checkpoint.checksum,
        exit_code=code,
        final_output=json.dumps(summary, sort_keys=True),
        transcript_location=str(out / "decisions.jsonl"),
        workspace_location=str(out),
    )
