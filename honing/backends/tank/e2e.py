"""Run a Honing campaign on tank duels from one JSON config.

The config names every component by import path, as RA2's does
(:mod:`honing.backends.ra2.e2e`): each entry is
``{"factory": "package.module:function", "args": {...}}``, called as
``function(context, **args)``. Components are built in :data:`SLOTS` order,
and a factory can read the ones built before it from ``context.components``.

The campaign runs the config's ``schedule`` of harness and train moves, or the
moves an optional ``scheduler`` component chooses instead. Every move is gated
by :func:`~honing.backends.tank.gate.fresh_seed_gate`: the paired interval
selector on ``val`` pool seeds no earlier gate played, sized by the config's
``gate`` block (``rounds``, ``looks``, ``min_effect``, ``confidence``, and
``first_seed``, the seed the first gate starts at). A harness move must also
pass its method's own selector on ``validation_tasks``, the suite file's fixed
``val`` tasks, which GEPA keeps for its Pareto front. A harness method draws
its minibatches from ``harness_tasks`` and rollouts are played on them too (the
``train`` split). No task setting can name ``heldout``. It writes the release
chain, every round's run directory, and ``summary.json`` under ``work_dir``.

``components`` may also hold ``trainers`` (named entries) and ``methods`` (a
list), as a pipeline config's does. A train step names its trainer with
``"trainer"`` and a harness step its method with ``"method"``; a step that
names none runs the ``trainer`` or ``method`` slot. A ``direction_edit`` step
can state its own ``"direction_edit"``: question, target and strength, all three.
``configs/e2e/tank_levers_dry_run.json`` runs two methods and two trainers in
one campaign.

``configs/e2e/tank_dry_run.json`` plays real rounds (the Node match process and
Honing's ``DecisionServer``) with a stand-in decision model, a fake trainer,
and GEPA reflecting, through a scripted chat model, on the rounds' rendered
decision traces, so it runs on a CPU with Node and the ``gepa`` extra.

Run: ``python scripts/e2e/tank_campaign.py --config configs/e2e/tank_dry_run.json``
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_args

from honing.backends.tank.demonstrations import TankDemonstrationProvider
from honing.backends.tank.gate import fresh_seed_gate, refuse_pool_overlap
from honing.backends.tank.grader import TankGrader
from honing.backends.tank.harness import seed_harness
from honing.backends.tank.rollouts import TankRolloutProvider
from honing.backends.tank.runner import TankEpisodeRunner
from honing.backends.tank.scenarios import Split, TankSuite, load_suite
from honing.backends.tank.traces import TankTraceSource
from honing.campaign import (
    Campaign,
    CampaignDefaults,
    CompressionComponents,
    HarnessComponents,
    StepOutcome,
)
from honing.campaign.cost import budget_from_config, cost_summary
from honing.core import (
    ChatModel,
    CoAdaptScheduler,
    CompressionBudget,
    ContractError,
    DataProvider,
    EpisodeOutcome,
    EpisodeRunner,
    EvolveMethod,
    HarnessMoveConfig,
    HarnessSpec,
    ImportanceMap,
    ModelSnapshot,
    ModelSource,
    Move,
    PolicyEndpoints,
    PrunePlan,
    QuantizePlan,
    QuantScheme,
    RolloutProvider,
    ServingWeights,
    SignalKind,
    Task,
    TaskGrader,
    TraceSource,
    Trainer,
    TrainJobSpec,
    UtilizationTelemetry,
)
from honing.e2e.components import (
    METHODS,
    SCHEDULER_SLOT,
    TRAINERS,
    build_component,
    build_named_trainers_and_methods,
    direction_edit_spec,
    missing_requirements,
    scheduler_or_script,
)
from honing.e2e.schedulers import PARSE_MOVE, WARMUP
from honing.release import EpisodeEvaluator, Gate, ReleaseChain

DEFAULT_INTEGRATION = "integrations/tank-war"
DEFAULT_SUITE = "tasks/suite.jsonl"

# Built in this order; ``rollout`` and ``scheduler`` are optional. The gate's evaluator is always the fresh-seed one.
SLOTS: tuple[tuple[str, type, bool], ...] = (
    ("model_source", ModelSource, True),
    ("endpoints", PolicyEndpoints, True),
    ("runner", EpisodeRunner, True),
    ("grader", TaskGrader, True),
    ("trainer", Trainer, True),
    ("data", DataProvider, True),
    ("rollout", RolloutProvider, False),
    ("method", EvolveMethod, True),
    SCHEDULER_SLOT,
)


@dataclass
class E2EContext:
    """What a component factory can read: paths, the task suite and splits, and the components built so far."""

    root: Path
    integration_dir: Path
    work_dir: Path
    suite: TankSuite
    validation_tasks: tuple[Task, ...]
    harness_tasks: tuple[Task, ...]
    components: dict[str, object] = field(default_factory=dict)
    shared: dict[str, object] = field(default_factory=dict)

    def component(self, slot: str) -> Any:
        if slot not in self.components:
            raise ContractError(f"the {slot} component is needed here but was not built earlier")
        return self.components[slot]


class NoCompression:
    """Fills the Compression plane for a campaign that never prunes or quantizes; every call refuses."""

    signal: SignalKind = "weights"

    def _refuse(self) -> ContractError:
        return ContractError("this tank campaign has no compression plane; schedule only harness and train moves")

    def score(self, model: ModelSnapshot, telemetry: UtilizationTelemetry | None) -> ImportanceMap:
        raise self._refuse()

    def select(self, importance: ImportanceMap, model: ModelSnapshot, budget: CompressionBudget) -> PrunePlan:
        raise self._refuse()

    def apply(self, model: ModelSnapshot, plan: PrunePlan) -> ModelSnapshot:
        raise self._refuse()

    def quantize(self, model: ModelSnapshot, plan: QuantizePlan) -> ServingWeights:
        raise self._refuse()

    def observe(self, stats: UtilizationTelemetry) -> None:
        raise self._refuse()

    def window(self) -> UtilizationTelemetry | None:
        return None


class TankDeliveryProbe:
    """Satisfies :class:`~honing.e2e.conformance.DeliveryProbe` for tank rounds.

    A file counts as delivered when the round's manifest records it at its
    path with the content's SHA-256, and, for an operating note, when its text
    appears in a state the model was sent.
    """

    def delivered(self, outcome: EpisodeOutcome, spec: HarnessSpec) -> dict[str, bool]:
        import hashlib

        if outcome.workspace_location is None:
            return {path: False for path, _ in spec.files}
        run = Path(outcome.workspace_location)
        manifest = json.loads((run / "manifest.json").read_text())
        recorded = {entry["path"]: entry for entry in manifest["harness"]}
        log = (run / "decisions.jsonl").read_text(encoding="utf-8") if (run / "decisions.jsonl").exists() else ""
        states = [part for line in log.splitlines() for part in json.loads(line)["contextParts"]["essential"]]
        delivered = {}
        for path, file in spec.files:
            entry = recorded.get(path)
            if entry is None or entry["sha256"] != hashlib.sha256(file.content.encode()).hexdigest():
                delivered[path] = False
            elif entry["role"] == "note":
                delivered[path] = any(file.content.strip() in state for state in states)
            else:
                delivered[path] = True
        return delivered


# ---------------------------------------------------------------- factories for the tank components


def _expand(values: Sequence[str], root: Path, integration_dir: Path) -> list[str]:
    """Fill ``{python}``, ``{root}``, and ``{integration}`` in a command."""
    names = {"python": sys.executable, "root": str(root), "integration": str(integration_dir)}
    return [value.format(**names) for value in values]


def _place(context: Any) -> tuple[Path, Path, TankSuite]:
    """The integration directory, work directory, and suite, from this module's context or a pipeline's."""
    if isinstance(context, E2EContext):
        return context.integration_dir, context.work_dir, context.suite
    integration = (Path(context.root) / DEFAULT_INTEGRATION).resolve()
    suite = context.shared.get("tank_suite")
    if suite is None:
        suite = context.shared["tank_suite"] = load_suite(integration / DEFAULT_SUITE)
    return integration, Path(context.work_dir), suite


def episode_runner(context: Any, command: Sequence[str] | None = None, concurrency: int = 4) -> TankEpisodeRunner:
    """The tank runner, with the policy served by the ``endpoints`` component. ``command`` replaces Node."""
    integration, work, suite = _place(context)
    return TankEpisodeRunner(
        suite=suite,
        endpoints=context.component("endpoints"),
        integration_dir=integration,
        runs_dir=work / "runs",
        command=_expand(command, Path(context.root), integration) if command else None,
        concurrency=concurrency,
    )


def grader(context: Any, reef_url: str | None = None, reef_scenario: str | None = None) -> TaskGrader:
    """The tank grader. With ``reef_url`` and ``reef_scenario``, it also posts each episode's report to that Reef
    scenario (#225), which must be the decision server's ``--reef-scenario``; the token is ``REEF_TOKEN``."""
    _, _, suite = _place(context)
    if (reef_url is None) != (reef_scenario is None):
        raise ContractError("the grader's reef_url and reef_scenario go together")
    if reef_url is None or reef_scenario is None:
        return TankGrader(suite=suite)
    # Imported only here: reef_client is the optional `reef` extra.
    from honing.backends.reef.reporter import ReefReporter, ReefReportingGrader

    reporter = ReefReporter(reef_url, reef_scenario, token=os.environ.get("REEF_TOKEN"))
    return ReefReportingGrader(TankGrader(suite=suite), reporter)


def rollouts(context: Any) -> TankRolloutProvider:
    """Sampled rounds through the ``runner`` and ``grader`` components."""
    return TankRolloutProvider(context.component("runner"), context.component("grader"))


def demonstrations(context: E2EContext, limit: int | None = None) -> TankDemonstrationProvider:
    """Planner-teacher rounds on the harness tasks (the train split), under the seed harness."""
    return TankDemonstrationProvider(
        context.component("runner"),
        context.harness_tasks[:limit],
        seed_harness(context.integration_dir),
    )


def gepa_method(
    context: E2EContext, chat: Mapping[str, Any], traces: Mapping[str, Any] | None = None, **config: Any
) -> Any:
    """GEPA validating on the fixed validation tasks, reflecting through the chat model ``chat`` names.

    With ``traces``, a component entry for a ``TraceSource``, reflection reads
    each round's rendered decisions.
    """
    from honing.harness.methods.gepa import GEPAConfig, GEPAMethod

    chat_model = build_component(chat, context, "chat", ChatModel)
    source = build_component(traces, context, "traces", TraceSource) if traces else None
    validation = [task.task_id for task in context.validation_tasks]
    return GEPAMethod(chat_model, GEPAConfig(**config), validation, traces=source)  # type: ignore[arg-type]


def trace_source(context: object) -> TankTraceSource:
    """The rounds' decision traces, read from their run directories."""
    return TankTraceSource()


def tasks(context: Any, split: str = "val", limit: int | None = 4) -> tuple[Task, ...]:
    """Tasks of one split, for a runner check config's ``tasks`` entry. ``heldout`` is refused."""
    _, _, suite = _place(context)
    return _tasks(suite, {"split": split, "limit": limit})


def harness_seed(context: Any) -> HarnessSpec:
    """The seed harness, for a runner check config's ``harness_seed`` entry."""
    integration, _, _ = _place(context)
    return seed_harness(integration)


def delivery_probe(context: object) -> TankDeliveryProbe:
    return TankDeliveryProbe()


# ---------------------------------------------------------------- config


def _tasks(suite: TankSuite, selection: Mapping[str, object]) -> tuple[Task, ...]:
    split = str(selection.get("split", "val"))
    if split not in get_args(Split):
        raise ContractError(f"unknown task split {split!r}")
    limit = selection.get("limit")
    return suite.tasks(split, limit=int(str(limit)) if limit is not None else None)  # type: ignore[arg-type]


def _gate(context: E2EContext, settings: Mapping[str, object]) -> Gate:
    unknown = set(settings) - {"rounds", "looks", "min_effect", "confidence", "first_seed"}
    if unknown:
        raise ContractError(f"unknown gate settings {sorted(unknown)}")
    runner, grader = context.component("runner"), context.component("grader")
    return fresh_seed_gate(runner, grader, context.suite, **settings)  # type: ignore[arg-type]


def _move(entry: Mapping[str, object]) -> Move:
    kind = entry.get("kind")
    if kind == "harness":
        budget, method = entry.get("episode_budget"), entry.get("method")
        return Move(
            kind="harness",
            harness=HarnessMoveConfig(
                label=str(entry.get("label", "harness")),
                episode_budget=int(str(budget)) if budget is not None else None,
                method=str(method) if method is not None else None,
            ),
        )
    if kind == "train":
        algorithm = str(entry.get("algorithm", "sft"))
        trainer = entry.get("trainer")
        job = TrainJobSpec(
            algorithm=algorithm,  # type: ignore[arg-type]
            steps=int(str(entry.get("steps", 1))),
            contract=entry.get("contract", "typed_decisions"),  # type: ignore[arg-type]
            # On-policy algorithms play under the head's harness: the controller is part of the policy.
            rollout="harness" if algorithm == "grpo" else "none",
            direction_edit=direction_edit_spec(entry.get("direction_edit")),
        )
        return Move(kind="train", train=job, trainer=str(trainer) if trainer is not None else None)
    raise ContractError(f"a tank campaign schedules harness and train moves, not {kind!r}")


@dataclass(frozen=True)
class E2ERun:
    """A built campaign ready to run, and where it writes."""

    campaign: Campaign
    moves: tuple[Move, ...]
    context: E2EContext
    scheduler: CoAdaptScheduler


def build(config: Mapping[str, Any], root: Path, work_dir: Path | None = None) -> E2ERun:
    """Check the environment, build every component, and start the campaign (release 0 is published)."""
    # No gate reads a task list, so a config that sizes its gate with gate_tasks would run the default gate unwarned.
    if "gate_tasks" in config:
        raise ContractError(
            "gate_tasks is replaced by two settings: validation_tasks, the fixed val tasks a harness method"
            " validates on, and gate, which sizes the fresh-seed gate (rounds, looks, min_effect, confidence)"
        )
    missing = missing_requirements(config.get("requires", {}))
    if missing:
        raise ContractError("this config needs " + ", ".join(missing))
    integration_dir = (root / config.get("integration_dir", DEFAULT_INTEGRATION)).resolve()
    suite = load_suite(integration_dir / config.get("suite", DEFAULT_SUITE))
    # The gate refuses this suite too, but only once the work directory and the components exist.
    refuse_pool_overlap(suite)
    work = (work_dir or root / config.get("work_dir", "runs/tank-e2e")).resolve()
    work.mkdir(parents=True, exist_ok=False)
    context = E2EContext(
        root=root.resolve(),
        integration_dir=integration_dir,
        work_dir=work,
        suite=suite,
        validation_tasks=_tasks(suite, config.get("validation_tasks", {"split": "val", "limit": 4})),
        harness_tasks=_tasks(suite, config.get("harness_tasks", {"split": "train", "limit": 8})),
    )
    budget = budget_from_config(config.get("budget"))
    context.shared["budget"] = budget
    context.shared[PARSE_MOVE] = _move  # for a baseline scheduler's arms (honing.e2e.schedulers)
    context.shared[WARMUP] = config.get("warmup")  # the baselines' warm-up history, loaded by their factories
    components = config.get("components", {})
    for slot, protocol, required in SLOTS:
        if slot in components:
            context.components[slot] = build_component(components[slot], context, slot, protocol)
        elif required:
            raise ContractError(f"the config names no {slot} component")
    unknown = set(components) - {slot for slot, _, _ in SLOTS} - {TRAINERS, METHODS}
    if unknown:
        raise ContractError(f"unknown components {sorted(unknown)}")
    trainers, methods = build_named_trainers_and_methods(components, context)
    c = context.components
    none = NoCompression()
    campaign = Campaign(
        chain=ReleaseChain(work / "releases"),
        gate=_gate(context, config.get("gate", {})),
        trainer=c["trainer"],  # type: ignore[arg-type]
        data=c["data"],  # type: ignore[arg-type]
        compression=CompressionComponents(scorer=none, selector=none, editor=none, quantizer=none, telemetry=none),
        harness=HarnessComponents(
            runner=c["runner"],  # type: ignore[arg-type]
            grader=c["grader"],  # type: ignore[arg-type]
            method=c["method"],  # type: ignore[arg-type]
            tasks=context.harness_tasks,
            episode_budget=int(config.get("episode_budget", 0)),
            samples_per_task=int(config.get("samples_per_task", 1)),
            method_evaluator=EpisodeEvaluator(c["runner"], c["grader"], context.validation_tasks),  # type: ignore[arg-type]
            methods=methods,
        ),
        defaults=CampaignDefaults(
            train=TrainJobSpec("sft", steps=1, contract="typed_decisions"),
            budget=CompressionBudget(keep_ratio=1.0),
            recovery=None,
            scheme=QuantScheme(weight_format="int4", granularity="group", group_size=128),
        ),
        rollout=c.get("rollout"),  # type: ignore[arg-type]
        trainers=trainers,
        budget=budget,
    )
    campaign.start(c["model_source"], work, harness_seed=seed_harness(integration_dir))  # type: ignore[arg-type]
    moves = tuple(_move(entry) for entry in config.get("schedule", ({"kind": "harness"}, {"kind": "train"})))
    scheduler = scheduler_or_script(c, moves)
    # Refuse a step, or a scheduler's arm, for a trainer or method the config does not build.
    for move in (*moves, *getattr(scheduler, "moves", ())):
        campaign.check_move(move)
    return E2ERun(campaign, moves, context, scheduler)


def summarize(outcomes: Sequence[StepOutcome], run: E2ERun) -> dict[str, object]:
    steps = []
    for outcome in outcomes:
        evaluation, decision = outcome.evaluation, outcome.decision
        status = "skipped" if decision is None else "published" if outcome.release is not None else "rolled back"
        steps.append(
            {
                "move": outcome.move.kind,
                "result": status,
                "release": outcome.release.release_id if outcome.release is not None else None,
                "reason": outcome.skipped_reason if decision is None else decision.reason,
                "candidate_mean": statistics.fmean(evaluation.candidate_scores) if evaluation else None,
                "incumbent_mean": statistics.fmean(evaluation.incumbent_scores) if evaluation else None,
                "episodes": len(evaluation.records) if evaluation else 0,
                "workspaces": [r.outcome.workspace_location for r in evaluation.records] if evaluation else [],
                "cost": outcome.cost.to_record() if outcome.cost is not None else None,
            }
        )
    work = run.context.work_dir
    return {
        "head": run.campaign.chain.head().release_id,
        "steps": steps,
        "cost_total": cost_summary([outcome.cost for outcome in outcomes if outcome.cost is not None]),
        "budget": run.campaign.budget_report(),
        "releases": str(work / "releases"),
        "runs": str(work / "runs"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a Honing campaign on tank duels from one config.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="repository root; config paths are relative to it"
    )
    parser.add_argument("--work-dir", type=Path, help="output directory (must not exist); overrides the config")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    try:
        run = build(config, args.root, args.work_dir)
    except ContractError as error:
        print(f"cannot start: {error}", file=sys.stderr)
        return 2
    try:
        outcomes = run.campaign.run(run.scheduler)
    finally:
        # Decision servers that record in Reef send what is still waiting, then a grader that reports to it does:
        # a report is refused until the records it references are stored.
        for slot in ("endpoints", "grader"):
            close = getattr(run.context.components.get(slot), "close", None)
            if close is not None:
                close()
    summary = summarize(outcomes, run)
    (run.context.work_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for step in summary["steps"]:  # type: ignore[attr-defined]
        scores = (
            f" (candidate {step['candidate_mean']:.2f} vs incumbent {step['incumbent_mean']:.2f}, "
            f"{step['episodes']} episodes)"
            if step["candidate_mean"] is not None
            else ""
        )
        print(f"{step['move']}: {step['result']}{scores}: {step['reason']}")
    print(f"head {summary['head']}; releases in {summary['releases']}; episodes in {summary['runs']}")
    budget = summary["budget"]
    if isinstance(budget, dict) and budget["stopped"] is not None:
        print(f"budget stopped the run: {budget['reason']}", file=sys.stderr)
        # A spend that could not be priced fails the run; reaching the limit is how a budget ends one.
        return 1 if budget["stopped"] == "unknown_cost" else 0
    return 0


__all__ = [
    "SLOTS",
    "E2EContext",
    "E2ERun",
    "NoCompression",
    "TankDeliveryProbe",
    "build",
    "delivery_probe",
    "demonstrations",
    "episode_runner",
    "gepa_method",
    "grader",
    "harness_seed",
    "main",
    "rollouts",
    "summarize",
    "tasks",
    "trace_source",
]
