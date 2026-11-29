"""The harness contracts from RFC #15: graded episodes, recorded skips, method state rules, and gate statistics."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from honing.campaign import ScriptedScheduler
from honing.core import (
    CampaignRuleError,
    ContractError,
    EpisodeOutcome,
    EvaluationResult,
    EvolveContext,
    Grade,
    HarnessFile,
    HarnessMoveConfig,
    HarnessProposal,
    HarnessSpec,
    MethodRequirements,
    Move,
    PolicyRef,
    ProposeResult,
    ReleaseError,
    SelectionDecision,
    SkipKind,
    StepRecord,
    Task,
    run_graded,
)
from honing.release import GATE_METRIC_NAMES, NoRegressionSelector, WinLossSelector, paired_difference
from honing.release.chain import _json_default
from tests.fakes.builder import TASKS, build_campaign
from tests.fakes.harness import INSTRUCTIONS_PATH, FakeEpisodeRunner, FakeTaskGrader
from tests.fakes.model import FakeWorld


def _records(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@dataclass
class MinibatchMethod:
    """Scores the current harness on one task before deciding, the way GEPA checks a minibatch."""

    propose_anything: bool = True
    skip: SkipKind | None = None
    skip_detail: str = ""
    name: str = "minibatch"
    state_schema_version: int = 1
    requires: MethodRequirements = field(default_factory=lambda: MethodRequirements(file_kinds=frozenset()))
    selector: WinLossSelector = field(default_factory=WinLossSelector)
    contexts: list[EvolveContext] = field(default_factory=list)

    def initial_state(self, seed: HarnessSpec) -> Mapping[str, object]:
        return {"schema_version": self.state_schema_version, "scores": []}

    def propose(self, context: EvolveContext) -> ProposeResult:
        self.contexts.append(context)
        record = asyncio.run(context.episode(context.current, context.tasks[0], context.policy))
        scores = [*list(context.state["scores"]), record.score]  # type: ignore[call-overload]
        state = {**context.state, "scores": scores}
        if not self.propose_anything:
            return ProposeResult(
                proposal=None, state=state, episodes_spent=1, skip=self.skip, skip_detail=self.skip_detail
            )
        spec = context.current.with_file(INSTRUCTIONS_PATH, HarnessFile("instructions", "Verify the result.\n"))
        return ProposeResult(proposal=HarnessProposal(spec=spec), state=state, episodes_spent=1)

    def record(
        self,
        state: Mapping[str, object],
        proposal: HarnessProposal,
        evaluation: EvaluationResult,
        decision: SelectionDecision,
    ) -> Mapping[str, object]:
        return state


# ------------------------------------------------------------ proposal 1: skips reach the record


@pytest.mark.unit
def test_a_skip_records_its_state_and_the_episodes_it_spent(tmp_path: Path) -> None:
    method = MinibatchMethod(propose_anything=False)
    fixture = build_campaign(tmp_path, method=method)
    head = fixture.campaign.chain.head()

    move = Move(kind="harness", harness=HarnessMoveConfig(label="pre_training"))
    (outcome,) = fixture.campaign.run(ScriptedScheduler([move]))

    assert outcome.skipped_reason == "minibatch proposed nothing"
    assert fixture.campaign.chain.head() is head
    skip = _records(fixture.campaign.chain.record_path)[-1]
    assert skip["op"] == "skip"
    assert skip["episodes_spent"] == 1
    assert skip["label"] == "pre_training"
    assert skip["parent_id"] == head.release_id
    assert skip["method_state"] == {"schema_version": 1, "scores": [0.5]}
    # The method did not say why, so neither does the record.
    assert skip["skip"] is None and outcome.skip is None
    assert fixture.campaign.state().history[-1].skip is None


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["nothing_found", "infrastructure", "exhausted"])
def test_a_skip_s_kind_and_detail_reach_the_outcome_the_history_and_the_record(tmp_path: Path, kind: str) -> None:
    method = MinibatchMethod(propose_anything=False, skip=kind, skip_detail="the reason")  # type: ignore[arg-type]
    fixture = build_campaign(tmp_path, method=method)

    (outcome,) = fixture.campaign.run(ScriptedScheduler([Move(kind="harness")]))

    assert (outcome.skip, outcome.skipped_reason) == (kind, "minibatch proposed nothing: the reason")
    (step,) = fixture.campaign.state().history
    assert (step.skip, step.reason) == (kind, "minibatch proposed nothing: the reason")
    line = _records(fixture.campaign.chain.record_path)[-1]
    assert (line["skip"], line["reason"]) == (kind, "minibatch proposed nothing: the reason")


@pytest.mark.unit
def test_a_skip_kind_belongs_only_to_an_attempt_that_proposed_nothing() -> None:
    proposal = HarnessProposal(spec=HarnessSpec(agent="claude_code"))
    with pytest.raises(ContractError, match="only to an attempt that proposed nothing"):
        ProposeResult(proposal=proposal, state={}, skip="nothing_found")
    with pytest.raises(ContractError, match="only to an attempt that proposed nothing"):
        ProposeResult(proposal=proposal, state={}, skip_detail="why")
    with pytest.raises(ContractError, match=r"ProposeResult\.skip"):
        ProposeResult(proposal=None, state={}, skip="bored")  # type: ignore[arg-type]
    move = Move(kind="harness")
    with pytest.raises(ContractError, match="only a skipped step has a skip kind"):
        StepRecord(
            step=0, move=move, result="rejected", parent_id="r0", reason="", metrics_from="gate", skip="exhausted"
        )
    with pytest.raises(ContractError, match=r"StepRecord\.skip"):
        StepRecord(step=0, move=move, result="skipped", parent_id="r0", reason="", skip="bored")  # type: ignore[arg-type]


@pytest.mark.unit
def test_state_from_a_skip_carries_into_the_next_attempt(tmp_path: Path) -> None:
    method = MinibatchMethod(propose_anything=False)
    fixture = build_campaign(tmp_path, method=method)

    fixture.campaign.run(ScriptedScheduler([Move(kind="harness"), Move(kind="harness")]))

    assert method.contexts[1].state["scores"] == [0.5]


@pytest.mark.unit
def test_rollback_discards_state_from_a_skip(tmp_path: Path) -> None:
    method = MinibatchMethod(propose_anything=False)
    fixture = build_campaign(tmp_path, method=method)
    head = fixture.campaign.chain.head()
    fixture.campaign.run(ScriptedScheduler([Move(kind="harness")]))

    fixture.campaign.rollback(head.release_id)
    fixture.campaign.run(ScriptedScheduler([Move(kind="harness")]))

    assert method.contexts[1].state["scores"] == []


@pytest.mark.unit
def test_a_proposal_carries_the_episodes_its_method_spent(tmp_path: Path) -> None:
    fixture = build_campaign(tmp_path, method=MinibatchMethod())

    (outcome,) = fixture.campaign.run(ScriptedScheduler([Move(kind="harness")]))

    assert outcome.release is not None
    assert outcome.release.metrics["method_episodes"] == 1.0


@pytest.mark.unit
def test_a_skip_on_a_stale_head_is_refused(tmp_path: Path) -> None:
    chain = build_campaign(tmp_path).campaign.chain

    with pytest.raises(ReleaseError):
        chain.record_skip(parent_id="r9999", method="m", reason="r", state={}, episodes_spent=0)


# ------------------------------------------------------------ proposal 2: running and grading are separate


@pytest.mark.unit
def test_a_method_grades_its_own_minibatch_through_the_context(tmp_path: Path) -> None:
    fixture = build_campaign(tmp_path, method=MinibatchMethod(propose_anything=False))
    grades_before = fixture.grader.grades

    fixture.campaign.run(ScriptedScheduler([Move(kind="harness")]))

    assert fixture.grader.grades == grades_before + 1


@pytest.mark.unit
def test_an_outcome_for_a_different_episode_is_refused() -> None:
    world = FakeWorld()
    runner = FakeEpisodeRunner(world)

    class WrongTaskRunner:
        support = runner.support

        async def run(self, spec: HarnessSpec, task: Task, policy: object) -> EpisodeOutcome:
            return EpisodeOutcome(task_id="other", spec_id=spec.spec_id, policy_checksum="x", exit_code=0)

    fixture_policy = build_policy(world)
    with pytest.raises(ContractError, match="asked to run on task"):
        asyncio.run(
            run_graded(WrongTaskRunner(), FakeTaskGrader(), HarnessSpec("claude_code"), TASKS[0], fixture_policy)
        )


@pytest.mark.unit
def test_an_outcome_carries_no_failure_unless_the_runner_names_one() -> None:
    outcome = EpisodeOutcome(task_id="t", spec_id="h", policy_checksum="x", exit_code=0)
    assert outcome.failure is None
    failed = EpisodeOutcome(task_id="t", spec_id="h", policy_checksum="x", exit_code=0, failure="too big")
    assert (failed.failure, failed.workspace_location) == ("too big", None)
    with pytest.raises(ContractError, match="failure must be None or a reason"):
        EpisodeOutcome(task_id="t", spec_id="h", policy_checksum="x", exit_code=0, failure="")


class FixedRunner:
    """Returns one outcome for the episode it is asked to run, with ``failure`` and ``task_id`` as given."""

    support = FakeEpisodeRunner(FakeWorld()).support

    def __init__(self, failure: str | None, task_id: str | None = None) -> None:
        self._failure = failure
        self._task_id = task_id

    async def run(self, spec: HarnessSpec, task: Task, policy: PolicyRef) -> EpisodeOutcome:
        return EpisodeOutcome(
            task_id=self._task_id or task.task_id,
            spec_id=spec.spec_id,
            policy_checksum=policy.checkpoint.checksum,
            exit_code=0,
            final_output="solved",
            failure=self._failure,
        )


@dataclass
class AlwaysOneGrader:
    """Scores everything 1.0, as a grader that ignores ``failure`` would."""

    calls: int = 0

    async def grade(self, task: Task, outcome: EpisodeOutcome) -> Grade:
        self.calls += 1
        return Grade(score=1.0, feedback="looks solved")


@dataclass
class WorkspaceGrader:
    """Raises on an outcome without a workspace, as the craftax and rea_issac graders do."""

    calls: int = 0

    async def grade(self, task: Task, outcome: EpisodeOutcome) -> Grade:
        self.calls += 1
        if outcome.workspace_location is None:
            raise ContractError(f"the outcome for {task.task_id} names no run directory")
        return Grade(score=1.0)


def _graded(runner: FixedRunner, grader: object):  # type: ignore[no-untyped-def]
    return asyncio.run(run_graded(runner, grader, HarnessSpec("claude_code"), TASKS[0], build_policy(FakeWorld())))  # type: ignore[arg-type]


@pytest.mark.unit
def test_a_failed_outcome_scores_zero_with_its_reason_whatever_the_grader_would_say() -> None:
    grader = AlwaysOneGrader()
    record = _graded(FixedRunner(failure="the workspace is too big"), grader)
    assert (record.score, record.feedback, record.outcome.failure) == (
        0.0,
        "the workspace is too big",
        "the workspace is too big",
    )
    assert record.samples_location is None
    assert grader.calls == 0


@pytest.mark.unit
def test_a_failed_outcome_never_reaches_a_grader_that_needs_a_workspace() -> None:
    grader = WorkspaceGrader()
    record = _graded(FixedRunner(failure="refused"), grader)
    assert (record.score, record.feedback, grader.calls) == (0.0, "refused", 0)


@pytest.mark.unit
def test_an_outcome_without_a_failure_is_graded_as_before() -> None:
    grader = AlwaysOneGrader()
    record = _graded(FixedRunner(failure=None), grader)
    assert (record.score, record.feedback, grader.calls) == (1.0, "looks solved", 1)


@pytest.mark.unit
def test_a_failed_outcome_for_a_different_episode_is_still_refused() -> None:
    with pytest.raises(ContractError, match="asked to run on task"):
        _graded(FixedRunner(failure="refused", task_id="other"), AlwaysOneGrader())


def build_policy(world: FakeWorld):  # type: ignore[no-untyped-def]
    from tests.fakes.model import FakeModelSource

    snapshot = FakeModelSource(world).materialize(Path("unused"))
    from honing.core import PolicyRef

    return PolicyRef(snapshot.checkpoint, snapshot.architecture, "master")


# ------------------------------------------------------------ proposal 5: per-move config and gate statistics


@pytest.mark.unit
def test_a_move_config_overrides_the_tasks_and_budget_for_that_move_only(tmp_path: Path) -> None:
    method = MinibatchMethod(propose_anything=False)
    move_tasks = (Task(task_id="move-only", prompt="x"),)
    fixture = build_campaign(tmp_path, method=method)
    config = HarnessMoveConfig(tasks=move_tasks, episode_budget=4, label="post_training")

    fixture.campaign.run(ScriptedScheduler([Move(kind="harness", harness=config), Move(kind="harness")]))

    assert (method.contexts[0].tasks, method.contexts[0].episode_budget) == (move_tasks, 4)
    assert (method.contexts[1].tasks, method.contexts[1].episode_budget) == (TASKS, 0)


@pytest.mark.unit
def test_the_move_label_is_published_on_the_release(tmp_path: Path) -> None:
    fixture = build_campaign(tmp_path, method=MinibatchMethod())
    move = Move(kind="harness", harness=HarnessMoveConfig(label="during_training"))

    (outcome,) = fixture.campaign.run(ScriptedScheduler([move]))

    assert outcome.release is not None and outcome.release.move_label == "during_training"
    assert _records(fixture.campaign.chain.record_path)[-1]["candidate"]["move_label"] == "during_training"


@pytest.mark.unit
def test_a_move_for_another_method_is_refused(tmp_path: Path) -> None:
    method = MinibatchMethod()
    fixture = build_campaign(tmp_path, method=method)

    with pytest.raises(ContractError, match="the campaign runs 'minibatch'"):
        fixture.campaign.run(ScriptedScheduler([Move(kind="harness", harness=HarnessMoveConfig(method="gepa"))]))

    assert method.contexts == []


@pytest.mark.unit
def test_published_and_rejected_candidates_both_carry_the_gate_result(tmp_path: Path) -> None:
    fixture = build_campaign(tmp_path, trainer_gain=-0.1)

    fixture.campaign.run(ScriptedScheduler([Move(kind="train")]))
    fixture.campaign.run(ScriptedScheduler([Move(kind="harness")]))

    records = _records(fixture.campaign.chain.record_path)
    gated = [record for record in records if record["op"] in {"publish", "reject"}]
    rejected, published = (record["candidate"] for record in gated[1:])
    assert [record["op"] for record in gated] == ["publish", "reject", "publish"]
    for candidate in (rejected, published):
        assert set(GATE_METRIC_NAMES) <= set(candidate["metrics"])  # type: ignore[arg-type]
    assert published["metrics"]["gate_tasks"] == float(len(TASKS))  # type: ignore[index]


@pytest.mark.unit
def test_the_bootstrap_interval_is_reproducible_and_brackets_the_mean() -> None:
    evaluation = EvaluationResult(
        task_ids=tuple(f"t{i}" for i in range(8)),
        candidate_scores=(0.9, 0.7, 0.8, 0.6, 0.9, 0.5, 0.7, 0.8),
        incumbent_scores=(0.8, 0.7, 0.6, 0.6, 0.7, 0.6, 0.5, 0.8),
        evaluated_variant="master",
    )

    first, second = paired_difference(evaluation), paired_difference(evaluation)

    assert first == second
    assert first.tasks == 8
    assert first.low <= first.mean <= first.high
    assert first.low < first.high


@pytest.mark.unit
def test_identical_scores_give_an_interval_of_zero_width() -> None:
    evaluation = EvaluationResult(("a", "b"), (0.5, 0.7), (0.5, 0.7), "master")

    difference = paired_difference(evaluation)

    assert (difference.mean, difference.low, difference.high) == (0.0, 0.0, 0.0)


@pytest.mark.unit
@pytest.mark.parametrize("selector", [WinLossSelector(), NoRegressionSelector(0.05)], ids=lambda s: s.name)
def test_selectors_report_the_interval_with_their_decision(selector: object) -> None:
    evaluation = EvaluationResult(("a", "b", "c"), (0.9, 0.6, 0.8), (0.8, 0.6, 0.7), "master")

    decision = selector.decide(None, evaluation)  # type: ignore[attr-defined]

    assert {"tasks", "difference_mean", "difference_low", "difference_high"} <= set(decision.metrics)
    assert decision.metrics["tasks"] == 3.0


# ------------------------------------------------------------ proposal 6: method state and the record


@pytest.mark.unit
def test_state_under_another_schema_is_refused_before_the_method_runs(tmp_path: Path) -> None:
    method = MinibatchMethod()
    fixture = build_campaign(tmp_path, method=method)
    method.state_schema_version = 2

    with pytest.raises(CampaignRuleError) as refused:
        fixture.campaign.run(ScriptedScheduler([Move(kind="harness")]))

    assert refused.value.rule == "method_state_schema_matches"
    assert "version 2" in str(refused.value) and "version 1" in str(refused.value)
    assert method.contexts == []


@pytest.mark.unit
def test_a_method_whose_initial_state_disagrees_with_its_version_is_refused_at_start(tmp_path: Path) -> None:
    @dataclass
    class Mislabeled(MinibatchMethod):
        def initial_state(self, seed: HarnessSpec) -> Mapping[str, object]:
            return {"schema_version": 7}

    with pytest.raises(CampaignRuleError, match="method_state_schema_matches"):
        build_campaign(tmp_path, method=Mislabeled())


@pytest.mark.unit
def test_the_record_refuses_a_type_it_cannot_represent() -> None:
    with pytest.raises(TypeError, match="cannot hold a object"):
        _json_default(object())


@pytest.mark.unit
def test_the_record_writes_a_set_of_scalars_in_a_stable_order() -> None:
    assert _json_default({"b", "a"}) == ["a", "b"]
    assert _json_default(frozenset({3, 1})) == [1, 3]
