"""What any harness runner must do to plug into Honing, checked against the real thing.

A harness framework (OpenHands, Reef, Claude Code, ...) enters Honing as an
:class:`~honing.core.EpisodeRunner` with its :class:`~honing.core.RunnerSupport`,
graded by a :class:`~honing.core.TaskGrader`. :func:`check_runner` runs a
runner through the cases a campaign depends on and returns one
:class:`RunnerCheck` per case, so a new integration can be tested before it
meets a campaign:

- ``support``: the runner declares what it can run, and the seed harness is runnable;
- ``episodes``: every task runs and grades, and each outcome names the task,
  harness, and policy it ran (``run_graded`` refuses anything else);
- ``delivery``: each harness file reached the agent, including one probe file
  of every kind the runner declares (needs a :class:`DeliveryProbe`);
- ``concurrent``: a gate's worth of episodes at once all finish, in separate workspaces;
- ``repeat``: a second gate in a new event loop works (a campaign runs one loop per gate);
- ``gate``: the real gate scores the seed and the probe harness on the same tasks.

``scripts/e2e/check_runner.py`` runs these on the runner and grader a pipeline
config names.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, get_args, runtime_checkable

from honing.campaign import rules
from honing.core import (
    CampaignRuleError,
    EpisodeOutcome,
    EpisodeRecord,
    EpisodeRunner,
    HarnessFile,
    HarnessFileKind,
    HarnessSpec,
    HoneRelease,
    ModelSnapshot,
    PolicyRef,
    RunnerSupport,
    Task,
    TaskGrader,
    UpdateCandidate,
    run_graded,
)
from honing.release import EpisodeEvaluator, Gate, WinLossSelector


@runtime_checkable
class DeliveryProbe(Protocol):
    """Tells, after an episode, which of the harness's files reached the agent."""

    def delivered(self, outcome: EpisodeOutcome, spec: HarnessSpec) -> Mapping[str, bool]: ...


@dataclass(frozen=True)
class RunnerCheck:
    """One case: whether it passed, and what was seen."""

    name: str
    passed: bool
    detail: str


def probe_harness(seed: HarnessSpec, support: RunnerSupport) -> HarnessSpec:
    """The seed plus one file of every kind the runner declares, each with content no other file has.

    A settings file holds a JSON object, as agent settings files are JSON, so a runner
    that checks its settings can take the probe.
    """
    spec = seed
    for kind in sorted(support.file_kinds):
        if kind in get_args(HarnessFileKind):
            content = f"honing conformance probe: a {kind} file\n"
            if kind == "settings":
                content = json.dumps({"honingConformanceProbe": "a settings file"}) + "\n"
            spec = spec.with_file(f"honing-probe/{kind}.md", HarnessFile(kind=kind, content=content))
    return spec


def _episodes(
    runner: EpisodeRunner, grader: TaskGrader, spec: HarnessSpec, tasks: Sequence[Task], policy: PolicyRef
) -> list[EpisodeRecord]:
    async def all_of() -> list[EpisodeRecord]:
        return list(await asyncio.gather(*(run_graded(runner, grader, spec, task, policy) for task in tasks)))

    return asyncio.run(all_of())


@dataclass
class _Cases:
    """The cases of :func:`check_runner`, each returning whether it passed and what was seen."""

    runner: EpisodeRunner
    grader: TaskGrader
    seed: HarnessSpec
    tasks: Sequence[Task]
    snapshot: ModelSnapshot
    probe: DeliveryProbe | None
    concurrent: int
    #: The seed with one probe file per kind the runner delivers, set once ``support`` passed.
    probed: HarnessSpec | None = None
    records: list[EpisodeRecord] = field(default_factory=list)

    @property
    def policy(self) -> PolicyRef:
        snapshot = self.snapshot
        return PolicyRef(checkpoint=snapshot.checkpoint, architecture=snapshot.architecture, variant="master")

    def play(self, tasks: Sequence[Task]) -> list[EpisodeRecord]:
        assert self.probed is not None
        return _episodes(self.runner, self.grader, self.probed, tasks, self.policy)

    def support(self) -> tuple[bool, str]:
        declared = self.runner.support
        if not isinstance(declared, RunnerSupport):
            return False, f"support is a {type(declared).__name__}, not a RunnerSupport"
        rules.spec_runnable(self.seed, declared)
        self.probed = probe_harness(self.seed, declared)
        return True, f"agents {sorted(declared.agents)}, file kinds {sorted(declared.file_kinds)}"

    def episodes(self) -> tuple[bool, str]:
        self.records.extend(self.play(self.tasks))
        scores = [record.score for record in self.records]
        return True, f"{len(self.records)} episodes graded, scores {min(scores):.2f} to {max(scores):.2f}"

    def delivery(self) -> tuple[bool, str]:
        if self.probe is None:
            return False, "no delivery probe was given; pass one that reads where this framework puts the files"
        if not self.records:
            return False, "no episode finished to inspect"
        probe, probed = self.probe, self.probed
        assert probed is not None
        missing = sorted(
            {path for record in self.records for path, ok in probe.delivered(record.outcome, probed).items() if not ok}
        )
        expected = {path for path, _ in probed.files}
        unreported = sorted(expected - set(probe.delivered(self.records[0].outcome, probed)))
        if missing or unreported:
            return False, f"not delivered: {missing + unreported}"
        return (
            True,
            f"all {len(expected)} files reached the agent in every episode, one per kind {sorted(probed.kinds)}",
        )

    def concurrently(self) -> tuple[bool, str]:
        # The same task each time: a runner that finds its scenario by task id can run it, and a
        # workspace named only after the task would collide.
        done = self.play([self.tasks[0]] * self.concurrent)
        places = {record.outcome.workspace_location for record in done}
        if None not in places and len(places) != len(done):
            return False, f"{len(done)} concurrent episodes shared {len(places)} workspaces"
        return True, f"{len(done)} episodes at once finished"

    def repeat(self) -> tuple[bool, str]:
        again = self.play(self.tasks[:1])
        return True, f"a second event loop ran {len(again)} episode"

    def gate(self) -> tuple[bool, str]:
        incumbent = HoneRelease("r0000", UpdateCandidate("init", None, self.snapshot, harness=self.seed), None)
        candidate = UpdateCandidate("harness", "r0000", self.snapshot, harness=self.probed)
        evaluation, decision = Gate(EpisodeEvaluator(self.runner, self.grader, self.tasks), WinLossSelector()).judge(
            candidate, incumbent
        )
        if len(evaluation.records) != 2 * len(self.tasks):
            return False, f"the gate recorded {len(evaluation.records)} episodes for {len(self.tasks)} tasks"
        outcome = f"{decision.outcome} ({decision.reason})"
        return True, f"the gate scored both harnesses on {len(self.tasks)} tasks: {outcome}"


def _case(checks: list[RunnerCheck], name: str, body: Callable[[], tuple[bool, str]]) -> bool:
    """Run one case into ``checks``. A case that raises fails with the error as its detail."""
    try:
        passed, detail = body()
    except Exception as error:  # a conformance case reports, rather than stops on, a runner's failure
        passed, detail = False, f"{type(error).__name__}: {error}"
    checks.append(RunnerCheck(name, passed, detail))
    return passed


def check_runner(
    runner: EpisodeRunner,
    grader: TaskGrader,
    *,
    seed: HarnessSpec,
    tasks: Sequence[Task],
    snapshot: ModelSnapshot,
    probe: DeliveryProbe | None = None,
    concurrent: int = 4,
) -> list[RunnerCheck]:
    """Run every case; a case that raises fails with the error as its detail, and later cases still run."""
    cases = _Cases(runner, grader, seed, tasks, snapshot, probe, concurrent)
    checks: list[RunnerCheck] = []
    if not _case(checks, "support", cases.support):
        return checks
    for name, body in (
        ("episodes", cases.episodes),
        ("delivery", cases.delivery),
        ("concurrent", cases.concurrently),
        ("repeat", cases.repeat),
        ("gate", cases.gate),
    ):
        _case(checks, name, body)
    return checks


def refusal(spec: HarnessSpec, support: RunnerSupport) -> str | None:
    """Why a campaign would refuse ``spec`` on this runner before running it, or None."""
    try:
        rules.spec_runnable(spec, support)
    except CampaignRuleError as error:
        return str(error)
    return None
