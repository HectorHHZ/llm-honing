"""ReefDataProvider (#227) on spooled job data. ``tests/test_reef_recipe.py`` reads what a real Reef spools."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from honing.backends.reef import (
    EPISODE_FORMAT,
    EPISODE_VERSION,
    JOB_FORMAT,
    JOB_VERSION,
    EpisodeReport,
    RecordedDecision,
    ReefDataProvider,
    decisions_from_job,
)
from honing.backends.reef.provider import CONSUMED, SKIPPED_RL, SKIPPED_SFT
from honing.backends.tank.decisions import decisions_from_log
from honing.campaign import rules
from honing.core import CampaignRuleError, ContractError, DataContract, TrainJobSpec
from tests.fakes.harness import SEED_HARNESS
from tests.test_campaign_rules import head_release

FIXTURES = sorted((Path(__file__).parent / "fixtures" / "decision_traces").glob("*/decisions.jsonl"))
HARNESS = SEED_HARNESS.spec_id
POLICY = head_release().policy().checkpoint.checksum
DECISIONS = DataContract("typed_decisions")


def tags(log: Path, split: str | None = "train") -> dict[str, str]:
    return {
        "episode": log.parent.name,
        "task": f"task-{log.parent.name}",
        "release": "r0000",
        "harness": HARNESS,
        "policy": POLICY,
        **({"split": split} if split else {}),
    }


def score(log: Path) -> float:
    return 0.0 if "destroyed" in log.parent.name else 1.0


#: What a rollout's row records about its action: drawn from the model's own probabilities, applied as selected.
SAMPLED = {
    "sampled_from": "model",
    "applied": None,
    "override": None,
    "ack": None,
    "eligibility": "behavior",
    "eligibility_reason": None,
}
#: A greedy choice that trains as a label only (a Griddly model's unsampled choice).
GREEDY = {**SAMPLED, "sampled_from": "greedy", "eligibility": "label", "eligibility_reason": "greedy"}
#: A teacher's answer, which trains as a label only.
TEACHER = {**GREEDY, "eligibility_reason": "teacher"}
#: A tank gate's (an evaluation's) row, as scripts/actions.mjs writes it: the most probable option, never trained.
EVALUATION = {**GREEDY, "eligibility": "ineligible", "eligibility_reason": "evaluation"}
#: A forced move's row, which never trains.
FORCED = {**SAMPLED, "sampled_from": None, "eligibility": "ineligible", "eligibility_reason": "forced"}


def replied(row: dict[str, Any]) -> dict[str, Any]:
    """``row`` as a match writes it since rows keep what the reply said the model was given (#259)."""
    state = row["contextParts"]["essential"][0]
    audit = {key: {"inputTokens": 1} for key in row["questions"]}
    return {
        **row,
        "reply": {"stateTextSha256": hashlib.sha256(state.encode()).hexdigest(), "trimmed": [], "tokenAudit": audit},
    }


def trajectory(
    log: Path,
    action: dict[str, Any] | None = SAMPLED,
    version: int = EPISODE_VERSION,
    split: str | None = "train",
    with_reply: bool = False,
) -> dict[str, Any]:
    """One episode as ``DecisionEpisodeSamples`` (``integrations/reef/processor.py``) makes it, from a report of
    ``version`` whose rows record ``action`` (a fixture's rows predate actions), played as ``split``, its records
    keeping their reply when ``with_reply``."""
    rows = [{**json.loads(line), "action": action} for line in log.read_text().splitlines() if line.strip()]
    rows = [replied(row) for row in rows] if with_reply else rows
    report = EpisodeReport.from_rows(rows, episode=log.parent.name, score=score(log), task=tags(log)["task"])
    sent = report.to_record()["payload"]["metadata"]["honing"]
    references = zip(report.references, sent["chosen"], sent["actions"], strict=True)
    steps = []
    for index, (row, (record_id, chosen, recorded)) in enumerate(zip(rows, references, strict=True)):
        payload = RecordedDecision.from_row(row, tags(log, split)).to_record()["payload"]
        extra = {"honing": {**payload["honing"], "record_id": record_id, "chosen": chosen}}
        if version >= 2 and recorded is not None:
            extra["honing"]["action"] = recorded
        steps.append({"step_id": index + 1, "source": "agent", "message": "", "extra": extra})
    # Reef stores payloads with their keys sorted.
    honing = {"format": EPISODE_FORMAT, "version": version, "episode": log.parent.name, "tags": tags(log, split)}
    return json.loads(
        json.dumps(
            {"steps": steps, "extra": {"reef": {"reward": score(log), "feedback": None}, "honing": honing}},
            sort_keys=True,
        )
    )


def spool_job(spool: Path, job_id: str, logs: list[Path], submitted_at: str, **kwargs: Any) -> dict[str, Any]:
    job = {
        "format": JOB_FORMAT,
        "version": JOB_VERSION,
        "job_id": job_id,
        "scenario": "tank",
        "data_id": f"tank:data:{job_id}",
        "submitted_at": submitted_at,
        "parameters": {"objective": "honing"},
        "samples": [
            {"trajectory": trajectory(log, **kwargs), "group_id": tags(log)["task"], "source_agent_record_ids": []}
            for log in logs
        ],
    }
    spool.mkdir(parents=True, exist_ok=True)
    # As integrations/reef/backend.py does: a provider polling the spool never sees a half-written job.
    partial = spool / f"{job_id}.json.tmp"
    partial.write_text(json.dumps(job))
    os.replace(partial, spool / f"{job_id}.json")
    return job


#: A contract that asks for behavior probabilities, as a GRPO move's does.
LOGPROBS = DataContract("typed_decisions", requires_logprobs=True, requires_reward=True)


def markers(spool: Path, job_id: str) -> set[str]:
    """The consumed and skipped markers next to one spooled job."""
    return {path.name.removeprefix(job_id) for path in spool.glob(f"{job_id}.*")} - {".json"}


def skip_reason(spool: Path, job_id: str, marker: str = SKIPPED_SFT) -> dict[str, Any]:
    """What a skip marker records: the job, the contract kind and how many decisions were left out, by reason."""
    reason: dict[str, Any] = json.loads((spool / f"{job_id}{marker}").read_text())
    return reason


def expected(logs: list[Path], *, behavior: bool) -> list[Any]:
    return [
        decision
        for log in logs
        for decision in decisions_from_log(
            log.parent,
            reward=score(log),
            group=tags(log)["task"],
            release_id="r0000",
            harness_id=HARNESS,
            behavior=behavior,
            policy_checksum=POLICY,
        )
    ]


@pytest.mark.unit
def test_records_that_kept_their_reply_give_the_same_decisions(tmp_path: Path) -> None:
    job = spool_job(tmp_path, "a", FIXTURES, "2026-11-25T00:00:00+00:00", with_reply=True)
    step = job["samples"][0]["trajectory"]["steps"][0]["extra"]["honing"]
    assert step["version"] == 2 and set(step["reply"]) == {"stateTextSha256", "trimmed", "tokenAudit"}
    assert list(decisions_from_job(job, behavior=True)) == expected(FIXTURES, behavior=True)


@pytest.mark.unit
@pytest.mark.parametrize("behavior", [False, True])
def test_a_job_gives_the_samples_decisions_from_log_builds(tmp_path: Path, behavior: bool) -> None:
    job = spool_job(tmp_path, "a", FIXTURES, "2026-11-25T00:00:00+00:00")
    assert list(decisions_from_job(job, behavior=behavior)) == expected(FIXTURES, behavior=behavior)

    contract = DataContract("typed_decisions", requires_logprobs=behavior, requires_reward=True)
    batch = ReefDataProvider(tmp_path).next_batch(contract)
    assert batch is not None and batch.batch_id == "reef:tank/a"
    assert list(batch.decisions) == expected(FIXTURES, behavior=behavior)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("action", "version"),
    [(GREEDY, EPISODE_VERSION), ({**SAMPLED, "sampled_from": "greedy"}, EPISODE_VERSION), (SAMPLED, 1), (None, 2)],
    ids=["greedy", "greedy-claiming-behavior", "version-1-report", "row-without-action"],
)
def test_a_decision_not_drawn_from_its_probabilities_is_never_a_behavior_sample(
    tmp_path: Path, action: dict[str, Any] | None, version: int
) -> None:
    if action is not None and action["sampled_from"] == "greedy" and action["eligibility"] == "behavior":
        # The greedy rule holds where a report is made, so no such report reaches Reef.
        with pytest.raises(ContractError, match="greedy is not a behavior sample"):
            spool_job(tmp_path, "a", FIXTURES, "2026-11-25T00:00:00+00:00", action=action, version=version)
        return
    job = spool_job(tmp_path, "a", FIXTURES, "2026-11-25T00:00:00+00:00", action=action, version=version)
    # A contract that wants behavior probabilities gets none for these decisions: the job is skipped for logprob
    # contracts only, with the reason.
    assert all(decision.behavior_probs is None for decision in decisions_from_job(job, behavior=True))
    assert ReefDataProvider(tmp_path).next_batch(LOGPROBS) is None
    assert markers(tmp_path, "a") == {SKIPPED_RL}
    labels = len(expected(FIXTURES, behavior=False))
    assert skip_reason(tmp_path, "a", SKIPPED_RL)["left_out"] == {"not a behavior sample": labels}
    # They still train as labels.
    batch = ReefDataProvider(tmp_path).next_batch(DataContract("typed_decisions", requires_reward=True))
    assert batch is not None and list(batch.decisions) == expected(FIXTURES, behavior=False)
    assert markers(tmp_path, "a") == {SKIPPED_RL, CONSUMED}


@pytest.mark.unit
def test_an_overridden_decision_trains_on_its_selected_action_and_stays_a_behavior_sample(tmp_path: Path) -> None:
    job = spool_job(tmp_path, "a", FIXTURES[:1], "2026-11-25T00:00:00+00:00")
    for step in job["samples"][0]["trajectory"]["steps"]:
        honing = step["extra"]["honing"]
        options = {key: [option for option, _ in q["criteria"]] for key, q in honing["questions"]}
        applied = {key: next(o for o in opts if o != honing["chosen"][key]) for key, opts in options.items()}
        honing["action"].update(
            applied={"options": applied, "controls": {}}, override={"kind": "safety_projection", "detail": "moved"}
        )
    # The label is the selected action with the model's probabilities, as if nothing overrode it.
    assert list(decisions_from_job(job, behavior=True)) == expected(FIXTURES[:1], behavior=True)


@pytest.mark.unit
def test_a_mixed_job_keeps_the_probabilities_of_its_behavior_samples_only(tmp_path: Path) -> None:
    sampled = spool_job(tmp_path, "s", FIXTURES[:1], "2026-11-25T00:00:00+00:00")
    greedy = spool_job(tmp_path, "g", FIXTURES[1:2], "2026-11-25T00:00:01+00:00", action=GREEDY)
    job = {**sampled, "samples": sampled["samples"] + greedy["samples"]}
    decisions = decisions_from_job(job, behavior=True)
    assert list(decisions) == expected(FIXTURES[:1], behavior=True) + expected(FIXTURES[1:2], behavior=False)


@pytest.mark.unit
def test_a_logprob_contract_drops_the_label_rounds_of_a_mixed_job_whole_and_logs_them(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Two rollouts of one task, and a label-only round of each fixture (greedy choices).
    rollouts = spool_job(tmp_path / "parts", "r", [FIXTURES[0], FIXTURES[0]], "2026-11-25T00:00:00+00:00")
    gates = spool_job(tmp_path / "parts", "g", FIXTURES, "2026-11-25T00:00:01+00:00", action=GREEDY)
    mixed = {
        **rollouts,
        "job_id": "mixed",
        "samples": [gates["samples"][0], *rollouts["samples"], gates["samples"][1]],
    }
    (tmp_path / "mixed.json").write_text(json.dumps(mixed))
    contract = DataContract("typed_decisions", requires_logprobs=True, requires_reward=True, requires_group=True)

    with caplog.at_level("INFO", logger="honing.backends.reef.provider"):
        batch = ReefDataProvider(tmp_path).next_batch(contract)

    # What is left is both rollouts, whole, in the job's order: the group a GRPO step compares is intact.
    assert batch is not None and list(batch.decisions) == expected([FIXTURES[0], FIXTURES[0]], behavior=True)
    assert {decision.group for decision in batch.decisions} == {tags(FIXTURES[0])["task"]}
    labels = len(expected(FIXTURES, behavior=False))
    assert f"Reef job mixed: left out {labels} not a behavior sample" in caplog.text
    assert markers(tmp_path, "mixed") == {CONSUMED}


@pytest.mark.unit
def test_a_decision_that_never_trains_is_dropped_under_any_contract(tmp_path: Path) -> None:
    forced = spool_job(tmp_path / "parts", "f", FIXTURES[1:], "2026-11-25T00:00:00+00:00", action=FORCED)
    sampled = spool_job(tmp_path, "a", FIXTURES[:1], "2026-11-25T00:00:01+00:00")
    job = {**sampled, "samples": sampled["samples"] + forced["samples"]}
    for behavior in (False, True):
        assert list(decisions_from_job(job, behavior=behavior)) == expected(FIXTURES[:1], behavior=behavior)
    only_forced = {**forced, "samples": forced["samples"]}
    assert decisions_from_job(only_forced, behavior=False) == ()


@pytest.mark.unit
def test_a_reshaped_distribution_is_the_behavior_probability_never_the_answers(tmp_path: Path) -> None:
    job = spool_job(tmp_path, "a", FIXTURES[:1], "2026-11-25T00:00:00+00:00")
    for step in job["samples"][0]["trajectory"]["steps"]:
        honing = step["extra"]["honing"]
        criteria = {key: [option for option, _ in q["criteria"]] for key, q in honing["questions"]}
        honing["action"]["sampled_from"] = {key: {o: 1.0 / len(opts) for o in opts} for key, opts in criteria.items()}
    reshaped = decisions_from_job(job, behavior=True)
    plain = expected(FIXTURES[:1], behavior=True)
    assert [d.chosen for d in reshaped] == [d.chosen for d in plain]
    for decision in reshaped:
        assert decision.behavior_probs is not None
        for _, probabilities in decision.behavior_probs:
            assert len({p for _, p in probabilities}) == 1
    # A distribution that leaves out an option is refused.
    honing = job["samples"][0]["trajectory"]["steps"][0]["extra"]["honing"]
    key = next(iter(honing["action"]["sampled_from"]))
    honing["action"]["sampled_from"][key].popitem()
    with pytest.raises(ContractError, match="omits options"):
        decisions_from_job(job, behavior=True)


@pytest.mark.unit
def test_a_label_only_job_does_not_block_a_later_logprob_move_and_a_label_move_still_takes_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    spool_job(tmp_path, "teacher", FIXTURES[1:], "2026-11-25T00:00:00+00:00", action=TEACHER, split="demonstration")
    spool_job(tmp_path, "rollout", FIXTURES[:1], "2026-11-25T00:00:01+00:00")

    with caplog.at_level("INFO", logger="honing.backends.reef.provider"):
        rl = ReefDataProvider(tmp_path).next_batch(LOGPROBS)
    # The logprob move skips the older, label-only job and takes the rollout behind it.
    assert rl is not None and rl.batch_id == "reef:tank/rollout"
    assert list(rl.decisions) == expected(FIXTURES[:1], behavior=True)
    assert "Reef job teacher holds nothing a logprob contract trains on" in caplog.text
    assert markers(tmp_path, "teacher") == {SKIPPED_RL} and markers(tmp_path, "rollout") == {CONSUMED}
    assert ReefDataProvider(tmp_path).next_batch(LOGPROBS) is None

    # A label move still takes the teacher's job, and not the rollout: a job trains once.
    sft = ReefDataProvider(tmp_path).next_batch(DECISIONS)
    assert sft is not None and sft.batch_id == "reef:tank/teacher"
    assert list(sft.decisions) == expected(FIXTURES[1:], behavior=False)
    assert ReefDataProvider(tmp_path).next_batch(DECISIONS) is None
    assert markers(tmp_path, "teacher") == {SKIPPED_RL, CONSUMED}


@pytest.mark.unit
@pytest.mark.parametrize("first", [DECISIONS, LOGPROBS], ids=["label-first", "logprob-first"])
def test_a_job_trains_once_under_whichever_contract_draws_it_first(tmp_path: Path, first: DataContract) -> None:
    spool_job(tmp_path, "a", FIXTURES[:1], "2026-11-25T00:00:00+00:00")
    batch = ReefDataProvider(tmp_path).next_batch(first)
    assert batch is not None and markers(tmp_path, "a") == {CONSUMED}
    for contract in (DECISIONS, LOGPROBS):
        assert ReefDataProvider(tmp_path).pending(contract) == []
        assert ReefDataProvider(tmp_path).next_batch(contract) is None
    assert markers(tmp_path, "a") == {CONSUMED}


@pytest.mark.unit
@pytest.mark.parametrize("contract", [DECISIONS, LOGPROBS], ids=["label", "logprob"])
def test_a_queue_of_jobs_nothing_trains_on_is_skipped_each_with_its_reason_and_stays_readable(
    tmp_path: Path, contract: DataContract, caplog: pytest.LogCaptureFixture
) -> None:
    spool_job(tmp_path, "f1", FIXTURES[:1], "2026-11-25T00:00:00+00:00", action=FORCED)
    spool_job(tmp_path, "f2", FIXTURES[1:], "2026-11-25T00:00:01+00:00", action=FORCED)
    before = {job: (tmp_path / f"{job}.json").read_bytes() for job in ("f1", "f2")}
    marker = SKIPPED_RL if contract.requires_logprobs else SKIPPED_SFT

    with caplog.at_level("INFO", logger="honing.backends.reef.provider"):
        assert ReefDataProvider(tmp_path).next_batch(contract) is None
    for job, logs in (("f1", FIXTURES[:1]), ("f2", FIXTURES[1:])):
        assert markers(tmp_path, job) == {marker}
        reason = skip_reason(tmp_path, job, marker)
        assert reason["job_id"] == job and reason["contract"] == ("logprob" if contract.requires_logprobs else "label")
        assert reason["left_out"] == {"ineligible (forced)": len(expected(logs, behavior=False))}
        assert f"Reef job {job} holds nothing" in caplog.text
        # The job's data is unchanged, and still reads.
        assert (tmp_path / f"{job}.json").read_bytes() == before[job]
        assert decisions_from_job(json.loads(before[job]), behavior=False) == ()
    # A second move does not read them again, and raises nothing.
    assert ReefDataProvider(tmp_path).pending(contract) == []
    assert ReefDataProvider(tmp_path).next_batch(contract) is None


@pytest.mark.unit
@pytest.mark.parametrize("contract", [DECISIONS, LOGPROBS], ids=["label", "logprob"])
def test_an_older_job_nothing_trains_on_does_not_block_a_later_valid_one(
    tmp_path: Path, contract: DataContract
) -> None:
    # The reproduction on #274: an older all-forced job, then a valid one. Before, a label contract raised "a
    # typed_decisions batch carries decisions only" on every call, and both jobs stayed pending.
    spool_job(tmp_path, "forced", FIXTURES[1:], "2026-11-25T00:00:00+00:00", action=FORCED)
    spool_job(tmp_path, "valid", FIXTURES[:1], "2026-11-25T00:00:01+00:00")
    batch = ReefDataProvider(tmp_path).next_batch(contract)
    assert batch is not None and batch.batch_id == "reef:tank/valid"
    assert list(batch.decisions) == expected(FIXTURES[:1], behavior=contract.requires_logprobs)
    assert markers(tmp_path, "forced") == {SKIPPED_RL if contract.requires_logprobs else SKIPPED_SFT}
    assert markers(tmp_path, "valid") == {CONSUMED}
    assert ReefDataProvider(tmp_path).next_batch(contract) is None


@pytest.mark.unit
@pytest.mark.parametrize("split", ["val", "heldout", None], ids=["val", "heldout", "no-split"])
@pytest.mark.parametrize("action", [EVALUATION, GREEDY, SAMPLED], ids=["evaluation", "label", "behavior"])
def test_an_episode_not_played_for_training_never_trains_whatever_its_actions_say(
    tmp_path: Path, split: str | None, action: dict[str, Any]
) -> None:
    # The gate job of these tests (reef:tank/gate): a round of each later fixture. Without the split check, a label
    # contract took it as a batch whenever its greedy choices were labels.
    spool_job(tmp_path, "gate", FIXTURES[1:], "2026-11-25T00:00:00+00:00", action=action, split=split)
    spool_job(tmp_path, "train", FIXTURES[:1], "2026-11-25T00:00:01+00:00")
    gate = json.loads((tmp_path / "gate.json").read_text())
    assert decisions_from_job(gate, behavior=False) == decisions_from_job(gate, behavior=True) == ()

    rows = len(expected(FIXTURES[1:], behavior=False))
    for contract, marker in ((DECISIONS, SKIPPED_SFT), (LOGPROBS, SKIPPED_RL)):
        (tmp_path / f"train{CONSUMED}").unlink(missing_ok=True)
        batch = ReefDataProvider(tmp_path).next_batch(contract)
        # The later training job is drawn; the gate job is skipped, naming its split.
        assert batch is not None and batch.batch_id == "reef:tank/train"
        assert skip_reason(tmp_path, "gate", marker)["left_out"] == {f"split {split or 'unknown'}": rows}


@pytest.mark.unit
def test_the_tank_gate_rows_as_actions_mjs_writes_them_never_train_even_on_a_training_split(tmp_path: Path) -> None:
    # A greedy evaluation of training tasks (a method's minibatch) is no training data either.
    spool_job(tmp_path, "minibatch", FIXTURES, "2026-11-25T00:00:00+00:00", action=EVALUATION, split="train")
    rows = len(expected(FIXTURES, behavior=False))
    for contract, marker in ((DECISIONS, SKIPPED_SFT), (LOGPROBS, SKIPPED_RL)):
        assert ReefDataProvider(tmp_path).next_batch(contract) is None
        assert skip_reason(tmp_path, "minibatch", marker)["left_out"] == {"ineligible (evaluation)": rows}


@pytest.mark.unit
def test_a_designated_demonstration_trains_as_labels_and_a_mixed_job_leaves_out_its_validation_episodes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    demonstration = spool_job(
        tmp_path / "parts", "d", FIXTURES[:1], "2026-11-25T00:00:00+00:00", action=TEACHER, split="demonstration"
    )
    validation = spool_job(tmp_path / "parts", "v", FIXTURES[1:], "2026-11-25T00:00:00+00:00", split="val")
    mixed = {**demonstration, "job_id": "mixed", "samples": validation["samples"] + demonstration["samples"]}
    (tmp_path / "mixed.json").write_text(json.dumps(mixed))
    with caplog.at_level("INFO", logger="honing.backends.reef.provider"):
        batch = ReefDataProvider(tmp_path).next_batch(DECISIONS)
    assert batch is not None and list(batch.decisions) == expected(FIXTURES[:1], behavior=False)
    rows = len(expected(FIXTURES[1:], behavior=False))
    assert f"Reef job mixed: left out {rows} split val" in caplog.text
    assert markers(tmp_path, "mixed") == {CONSUMED}


@pytest.mark.unit
def test_jobs_are_drawn_oldest_first_and_each_once_across_restarts(tmp_path: Path) -> None:
    spool_job(tmp_path, "late", FIXTURES[:1], "2026-11-25T00:00:02+00:00")
    spool_job(tmp_path, "early", FIXTURES[1:], "2026-11-25T00:00:01+00:00")
    spool_job(tmp_path, "gone", FIXTURES[:1], "2026-11-25T00:00:00+00:00")
    (tmp_path / "gone.cancelled").touch()

    provider = ReefDataProvider(tmp_path)
    first = provider.next_batch(DECISIONS)
    assert first is not None and first.batch_id == "reef:tank/early"
    assert markers(tmp_path, "early") == {CONSUMED}

    restarted = ReefDataProvider(tmp_path)
    second = restarted.next_batch(DECISIONS)
    assert second is not None and second.batch_id == "reef:tank/late"
    assert restarted.next_batch(DECISIONS) is None
    assert ReefDataProvider(tmp_path).pending() == []


@pytest.mark.unit
def test_other_contracts_and_broken_jobs_consume_nothing(tmp_path: Path) -> None:
    job = spool_job(tmp_path, "a", FIXTURES[:1], "2026-11-25T00:00:00+00:00")
    provider = ReefDataProvider(tmp_path)
    assert provider.next_batch(DataContract("token_sequences")) is None

    (tmp_path / "a.json").write_text(json.dumps({**job, "version": 2}))
    for contract in (DECISIONS, LOGPROBS):
        with pytest.raises(ContractError, match="version 1"):
            provider.next_batch(contract)
    assert markers(tmp_path, "a") == set()


@pytest.mark.unit
def test_a_move_waits_for_reef_to_spool_its_job(tmp_path: Path) -> None:
    assert ReefDataProvider(tmp_path, wait_s=0.2, poll_s=0.05).next_batch(DECISIONS) is None

    timer = threading.Timer(0.3, spool_job, (tmp_path, "a", FIXTURES[:1], "2026-11-25T00:00:00+00:00"))
    timer.start()
    started = time.monotonic()
    batch = ReefDataProvider(tmp_path, wait_s=10, poll_s=0.05).next_batch(DECISIONS)
    timer.join()
    assert batch is not None and time.monotonic() - started < 5


@pytest.mark.unit
def test_a_batch_meets_the_campaign_rules_as_they_are(tmp_path: Path) -> None:
    spool_job(tmp_path, "a", FIXTURES, "2026-11-25T00:00:00+00:00")
    batch = ReefDataProvider(tmp_path).next_batch(DECISIONS)
    assert batch is not None
    rules.batch_meets_contract(TrainJobSpec(algorithm="sft", contract="typed_decisions"), batch)
    rules.batch_from_one_release(batch, head_release())

    spool_job(tmp_path, "b", FIXTURES[:1], "2026-11-25T00:00:01+00:00")
    job = json.loads((tmp_path / "b.json").read_text())
    job["samples"][0]["trajectory"]["extra"]["honing"]["tags"]["release"] = "r0007"
    (tmp_path / "b.json").write_text(json.dumps(job))
    foreign = ReefDataProvider(tmp_path).next_batch(DECISIONS)
    assert foreign is not None
    with pytest.raises(CampaignRuleError, match=r"^batch_from_one_release:"):
        rules.batch_from_one_release(foreign, head_release())


@pytest.mark.unit
def test_a_batch_from_other_weights_is_refused_without_a_release_tag(tmp_path: Path) -> None:
    # A runner knows the weights it served, not their release (#241), so the policy tag keeps a batch to the head.
    for job_id, policy in (("a", POLICY), ("b", "other-weights")):
        spool_job(tmp_path, job_id, FIXTURES[:1], f"2026-11-25T00:00:0{job_id == 'b':d}+00:00")
        job = json.loads((tmp_path / f"{job_id}.json").read_text())
        episode_tags = job["samples"][0]["trajectory"]["extra"]["honing"]["tags"]
        del episode_tags["release"]
        episode_tags["policy"] = policy
        (tmp_path / f"{job_id}.json").write_text(json.dumps(job))
    same = ReefDataProvider(tmp_path).next_batch(DECISIONS)
    assert same is not None and same.source_releases == frozenset() and same.source_policies == {POLICY}
    rules.batch_from_one_release(same, head_release())
    other = ReefDataProvider(tmp_path).next_batch(DECISIONS)
    assert other is not None and other.source_policies == {"other-weights"}
    with pytest.raises(CampaignRuleError, match=r"^batch_from_one_release:.*other-weights"):
        rules.batch_from_one_release(other, head_release())


@pytest.mark.unit
def test_the_gpu_config_builds_a_provider_over_the_spool_it_names(tmp_path: Path, monkeypatch: Any) -> None:
    from types import SimpleNamespace

    from honing.core import DataProvider
    from honing.e2e.components import build_component

    config = json.loads((Path(__file__).parents[1] / "configs/e2e/tank_direction_edit_reef.json").read_text())
    monkeypatch.setenv("HONING_REEF_SPOOL", str(tmp_path))
    provider = build_component(config["components"]["data"], SimpleNamespace(root=tmp_path), "data", DataProvider)
    assert isinstance(provider, ReefDataProvider) and provider.spool_dir == tmp_path

    monkeypatch.delenv("HONING_REEF_SPOOL")
    with pytest.raises(ContractError, match="unset environment variable"):
        build_component(config["components"]["data"], SimpleNamespace(root=tmp_path), "data", DataProvider)
