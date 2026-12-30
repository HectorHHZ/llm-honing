"""Griddly Spiders run directories read back as decision traces.

A run is read only after :func:`~honing.backends.griddly.replay.audit_run`
passes. The audit rebuilds every request from the recorded frames and harness
and draws every action again from the recorded reply. A run that fails the
audit, or whose manifest names another harness or policy than its record, is
refused with ``ContractError``. A run that a script or the teacher played
asked the model nothing and has no traces.

Each decision the model was asked is one trace, with the request's parts as
the model read them. A step with one legal action asked nobody. It shows as an
event of the decision before it, or of the first decision when it came before
any. ``time_seconds`` counts native ticks, not seconds: the game waits while
the model decides, so the tick is the episode's clock. Each trace's outcome
says so, since a rendering labels times in seconds. A window passed to
:func:`~honing.harness.traces.render_traces` is then measured in ticks. An
episode lasts at most its task's ``max_steps`` ticks, so a span that long
before each event shows the whole episode, as far as the token cap allows.

Each trace's ``constraints`` holds the legal actions and, for each gnome, gem
and spider, its name, location and orientation. Walls never move and are left
out. The renderer keeps the constraints after it drops state fields to meet
its cap, so the positions stay readable when the observation does not.
``applied`` is the action taken, and ``state_ref`` is ``steps.jsonl:<line>``,
the 1-based line of the frame the decision was asked at.

The events after a decision are, in tick order, one per step until the next
decision: the reward and status after the step, and for a step nobody was
asked, the one action that was legal. Two key events, both of priority 0, so
a rendering always shows them: "First model decision." on the first trace,
and the episode's end on the last, labelled by how it ended.

Importing this module loads the audit (match, harness, model and the engine's
pure helpers) but not Griddly or NumPy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from honing.backends.griddly.decisions import decision_samples
from honing.backends.griddly.replay import audit_run
from honing.backends.match_files import read_lines
from honing.core import CampaignRuleError, ContractError, DecisionTrace, EpisodeRecord, Grade, TraceEvent
from integrations.griddly.engine import canonical

#: The objects whose positions a trace's constraints list. Walls never move and are left out.
LISTED = ("gnome", "gem", "spider")
#: What each trace's outcome adds, since a rendering labels times in seconds.
TICKS = "Every time shown counts native ticks, not seconds"
#: How each final status reads: the end event's label, then its text.
ENDINGS = {
    "won": ("reached the gem", "The gnome reached the gem"),
    "lost": ("killed", "A spider killed the gnome"),
    "step_limit": ("step limit", "The step limit ended the episode"),
    "native_terminal": ("game ended", "The game ended the episode"),
}


class GriddlyTraceSource:
    """Satisfies :class:`~honing.core.TraceSource` for episodes the Griddly runner played.

    An episode that failed or exited with an error left no complete run, and has no traces.
    """

    def traces(self, record: EpisodeRecord, *, release_id: str | None = None) -> tuple[DecisionTrace, ...]:
        outcome = record.outcome
        if outcome.failure is not None or outcome.exit_code != 0 or outcome.workspace_location is None:
            return ()
        return load_run(
            Path(outcome.workspace_location),
            grade=record.grade,
            release_id=release_id,
            harness_id=outcome.spec_id,
            policy_checksum=record.policy_checksum,
        )


def load_run(
    run: Path,
    *,
    grade: Grade | None = None,
    release_id: str | None = None,
    harness_id: str | None = None,
    policy_checksum: str | None = None,
) -> tuple[DecisionTrace, ...]:
    """Every model decision of one audited run, with the events that followed each, its outcome and ``grade``.

    ``harness_id`` and ``policy_checksum``, when given, must be the ones the run's manifest records.
    """
    try:
        manifest, steps, result = audit_run(run)
        decisions = read_lines(run / "decisions.jsonl")
    except (CampaignRuleError, ValueError, KeyError, TypeError, OSError) as error:
        raise ContractError(f"invalid Griddly run {run}: {error}") from error
    if harness_id is not None and manifest["spec_id"] != harness_id:
        raise ContractError(f"{run} was played with harness {manifest['spec_id']}, not {harness_id}")
    if policy_checksum is not None and manifest.get("policy_checksum") != policy_checksum:
        raise ContractError(f"{run} was played by another policy than {policy_checksum}")
    if manifest["controller"] != "model":
        return ()
    return build_traces(
        run.name,
        steps,
        decisions,
        result,
        grade=grade,
        release_id=release_id,
        harness_id=manifest["spec_id"],
        policy_checksum=manifest.get("policy_checksum"),
    )


def build_traces(
    episode_id: str,
    steps: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
    result: Mapping[str, Any],
    *,
    grade: Grade | None = None,
    release_id: str | None = None,
    harness_id: str | None = None,
    policy_checksum: str | None = None,
) -> tuple[DecisionTrace, ...]:
    """The traces of one run's audited rows: ``steps.jsonl`` (reset first), ``decisions.jsonl`` and ``result.json``.

    Returns no traces when the model was never asked.
    """
    outcome = describe_outcome(result)
    traces: list[dict[str, Any]] = []
    pending: list[TraceEvent] = []
    for decision, row in zip(decisions, steps[1:], strict=True):
        before = steps[decision["step"]]["frame"]
        tick = float(before["step"])
        if decision["forced_action"]:
            pending.append(TraceEvent(tick, f"Tick {before['step']}: only {decision['applied']} was legal."))
        else:
            if traces:
                traces[-1]["events"] = pending
                pending = []
            else:
                pending.append(TraceEvent(tick, "First model decision.", "episode start", 0))
            (sample,) = decision_samples(
                [dict(decision)], group=None, release_id=release_id, harness_id=harness_id, behavior=True
            )
            traces.append(
                {
                    "episode_id": episode_id,
                    "step": len(traces),
                    "time_seconds": tick,
                    "decision": sample,
                    "constraints": constraints(before),
                    "applied": canonical({"action": decision["applied"]}),
                    "state_ref": f"steps.jsonl:{decision['step'] + 1}",
                    "outcome": outcome,
                    "grade": grade,
                    "policy_checksum": policy_checksum,
                }
            )
        frame = row["frame"]
        pending.append(
            TraceEvent(float(frame["step"]), f"Tick {frame['step']}: reward {frame['reward']:g}, {frame['status']}.")
        )
    if not traces:
        return ()
    label, text = ENDINGS[result["status"]]
    pending.append(TraceEvent(float(result["steps"]), f"{text}.", label, 0))
    traces[-1]["events"] = pending
    return tuple(DecisionTrace(**{**trace, "events": tuple(trace["events"])}) for trace in traces)


def constraints(frame: Mapping[str, Any]) -> str:
    """The legal actions at ``frame`` and where each moving object is, as JSON text."""
    objects = [
        [obj["Name"], obj["Location"], obj["Orientation"]]
        for obj in frame["observation"]["objects"]
        if obj["Name"] in LISTED
    ]
    return canonical({"legal_actions": frame["legal_actions"], "objects": objects})


def describe_outcome(result: Mapping[str, Any]) -> str:
    """How the episode ended, at which tick, and its reward, then the unit of every time in its traces."""
    _label, text = ENDINGS[result["status"]]
    return f"{text} at tick {result['steps']}, with reward {result['reward']:g}. {TICKS}"
