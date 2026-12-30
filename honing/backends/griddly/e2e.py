"""Factories for the existing Honing component loader and runner conformance checks.

Every factory that reads tasks takes ``suite``, a suite file relative to the repository root, so an experiment
can bring its own seeds. Without it they read the committed ``integrations/griddly/tasks/suite.jsonl``. A
runner, its grader and its tasks must name the same suite, since the runner finds each task's level and seed
there. Environment variables in ``suite`` and in ``python``, the native Griddly interpreter, are expanded, so a
config need not name one machine's paths.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from honing.backends.griddly.demonstrations import GriddlyDemonstrationProvider
from honing.backends.griddly.grader import GriddlyGrader
from honing.backends.griddly.harness import load_harness, seed_harness
from honing.backends.griddly.rollouts import GriddlyRolloutProvider
from honing.backends.griddly.runner import GriddlyEpisodeRunner
from honing.backends.griddly.scenarios import GriddlySuite, Split, load_suite
from honing.backends.griddly.traces import GriddlyTraceSource
from honing.core import ChatModel, EpisodeOutcome, HarnessSpec, Task, TraceSource
from honing.e2e.components import build_component

DEFAULT_SUITE = "integrations/griddly/tasks/suite.jsonl"


def _integration(context: Any) -> Path:
    return (Path(context.root) / "integrations/griddly").resolve()


def _suite(context: Any, suite: str | None) -> GriddlySuite:
    return load_suite((Path(context.root) / os.path.expandvars(suite or DEFAULT_SUITE)).resolve())


def _command(python: str | None, script: Path) -> list[str] | None:
    return [os.path.expandvars(python), str(script)] if python is not None else None


def tasks(context: Any, split: Split = "val", limit: int | None = None, suite: str | None = None) -> tuple[Task, ...]:
    return _suite(context, suite).tasks(split, limit=limit)


def harness_seed(context: Any, path: str | None = None) -> HarnessSpec:
    """The seed harness, or the harness saved at ``path`` (``write_harness``'s layout) for a run that starts
    from another harness. ``path`` may name environment variables, and is taken from the repository root; one
    that expands to nothing means the seed harness."""
    expanded = os.path.expandvars(path) if path else ""
    if not expanded:
        return seed_harness(_integration(context))
    return load_harness(Path(context.root) / Path(expanded).expanduser())


def episode_runner(
    context: Any, python: str | None = None, concurrency: int = 1, suite: str | None = None
) -> GriddlyEpisodeRunner:
    integration = _integration(context)
    return GriddlyEpisodeRunner(
        suite=_suite(context, suite),
        endpoints=context.component("endpoints"),
        integration_dir=integration,
        runs_dir=Path(context.work_dir) / "runs",
        concurrency=concurrency,
        command=_command(python, integration / "scripts/match.py"),
    )


def grader(context: Any, python: str | None = None, suite: str | None = None) -> GriddlyGrader:
    integration = _integration(context)
    return GriddlyGrader(
        suite=_suite(context, suite),
        integration_dir=integration,
        command=_command(python, integration / "scripts/verify_replay.py"),
    )


def demonstrations(context: Any, runs: list[str], suite: str | None = None) -> GriddlyDemonstrationProvider:
    return GriddlyDemonstrationProvider(
        [Path(path).resolve() for path in runs], suite=_suite(context, suite), integration_dir=_integration(context)
    )


def rollouts(context: Any, reward: str = "grade") -> GriddlyRolloutProvider:
    return GriddlyRolloutProvider(context.component("runner"), context.component("grader"), reward)


def trace_source(context: Any) -> GriddlyTraceSource:
    """The episodes' decision traces, read from their audited run directories."""
    return GriddlyTraceSource()


def gepa_method(
    context: Any,
    chat: Mapping[str, Any],
    traces: Mapping[str, Any] | None = None,
    suite: str | None = None,
    validation_split: Split = "val",
    **config: Any,
) -> Any:
    """GEPA reflecting through the chat model ``chat`` names, validating on the suite's ``validation_split``.

    Those tasks must be the gate's tasks in the same order, since GEPA stores its validation scores in the gate's
    order. With ``traces``, a component entry for a ``TraceSource``, reflection reads each episode's decisions.
    """
    from honing.harness.methods.gepa import GEPAConfig, GEPAMethod

    chat_model = build_component(chat, context, "chat", ChatModel)
    source = build_component(traces, context, "traces", TraceSource) if traces else None
    validation = [task.task_id for task in _suite(context, suite).tasks(validation_split)]
    return GEPAMethod(chat_model, GEPAConfig(**config), validation, traces=source)  # type: ignore[arg-type]


class GriddlyDeliveryProbe:
    def delivered(self, outcome: EpisodeOutcome, spec: HarnessSpec) -> dict[str, bool]:
        run = Path(outcome.workspace_location or "")
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        recorded = {entry["path"]: entry for entry in manifest["harness"]}
        return {
            path: recorded.get(path, {}).get("sha256") == hashlib.sha256(file.content.encode("utf-8")).hexdigest()
            and (run / "harness" / path).read_text(encoding="utf-8") == file.content
            for path, file in spec.files
        }


def delivery_probe(context: Any) -> GriddlyDeliveryProbe:
    return GriddlyDeliveryProbe()
