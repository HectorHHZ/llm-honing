"""Reef's job data as Honing's training batches (#227).

Honing's recipe in ``integrations/reef/`` has Reef spool each training job's
data to ``<spool>/<job id>.json``, and the job runs until Honing marks it
consumed. :class:`ReefDataProvider` is that reader: at a train move it turns
the oldest job data no move consumed into one ``typed_decisions`` batch, then
marks it consumed (``<job id>.consumed``). A job trains once, under whichever
contract draws it first (#259): a label contract (SFT) or a contract that asks
for behavior probabilities (a logprob contract, RL). Reef consumed the job's
records when it submitted the job, so data drawn for a move the gate rejects
never trains again, even after a restart. One campaign reads a spool.

Only an episode played for training trains: its ``split`` tag must be
``train`` or ``demonstration`` (:data:`TRAINING_SPLITS`). A validation or
held-out episode, a gate's included, and an episode with no split are left out
under any contract, whatever its actions say.

A decision keeps behavior probabilities only when its report says it was
drawn from them (``eligibility`` ``behavior``, #259): a teacher's label and a
decision whose report predates actions never pass as behavior samples,
whatever the contract asks. A contract that asks for behavior probabilities
gets the behavior samples only. A decision that never trains (``ineligible``:
an evaluation's greedy choice, a forced or scripted move) is left out under
any contract. What is left out is logged.

A job a contract finds nothing to train on is skipped for that contract's
kind: ``<job id>.skipped-rl`` or ``<job id>.skipped-sft`` records why, and the
provider goes on to the next job, so such a job never blocks the queue. A job
skipped for one kind can still be consumed by the other. Nothing deletes or
changes a spooled job: consumed and skipped data stays readable for replay
and diagnosis.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from honing.backends.reef.records import (
    EPISODE_FORMAT,
    EPISODE_VERSIONS,
    TRAINING_SPLITS,
    DecisionAction,
    RecordedDecision,
)
from honing.core import ContractError, DataContract, DecisionSample, TrainingBatch

logger = logging.getLogger(__name__)

#: What ``integrations/reef/backend.py`` writes for each job.
JOB_FORMAT = "honing-job-data"
JOB_VERSION = 1
#: The marker a job gets when a move trains on it, under any contract.
CONSUMED = ".consumed"
#: The marker a job gets when a contract kind finds nothing in it to train on, holding why: a logprob contract's,
#: and a label contract's.
SKIPPED_RL = ".skipped-rl"
SKIPPED_SFT = ".skipped-sft"
#: The decision record's fields that each step of a spooled trajectory carries under ``extra.honing``.
DECISION_KEYS = ("format", "version", "request_id", "branch", "parts", "questions", "answers")


def job_decisions(job: Mapping[str, Any], *, behavior: bool) -> tuple[tuple[DecisionSample, ...], Counter[str]]:
    """The decisions of one spooled job that may train, and how many were left out for each reason.

    The decisions come episode by episode in the job's order, each in play
    order, as :func:`decisions_from_job` describes them. An episode whose split
    is not a training split is left out whole, counted by its split. A decision
    that never trains is counted by its eligibility reason.
    """
    if job.get("format") != JOB_FORMAT or job.get("version") != JOB_VERSION:
        raise ContractError(f"job data must be {JOB_FORMAT} version {JOB_VERSION}")
    decisions: list[DecisionSample] = []
    left_out: Counter[str] = Counter()
    for sample in job["samples"]:
        trajectory = sample["trajectory"]
        episode = trajectory["extra"]["honing"]
        if episode.get("format") != EPISODE_FORMAT or episode.get("version") not in EPISODE_VERSIONS:
            raise ContractError(f"job {job['job_id']} holds a trajectory that is not a {EPISODE_FORMAT} episode")
        tags = episode["tags"]
        split = tags.get("split")
        if split not in TRAINING_SPLITS:
            left_out["split " + (split or "unknown")] += len(trajectory["steps"])
            continue
        for step in trajectory["steps"]:
            honing = step["extra"]["honing"]
            keys = DECISION_KEYS + (("reply",) if "reply" in honing else ())
            record = RecordedDecision.from_payload(
                {"honing": {key: honing[key] for key in keys}, "metadata": {"tags": tags}}
            )
            action = None if honing.get("action") is None else DecisionAction.from_json(honing["action"])
            if action is not None:
                action.check(honing["chosen"], f"record {honing.get('record_id')}")
                if action.eligibility == "ineligible":
                    left_out[f"ineligible ({action.eligibility_reason})"] += 1
                    continue
            eligible = action is not None and action.eligibility == "behavior"
            drawn = action.sampled_from if eligible and action is not None else None
            decisions.append(
                record.sample(
                    honing["chosen"],
                    reward=trajectory["extra"]["reef"]["reward"],
                    group=sample["group_id"],
                    release_id=tags.get("release"),
                    harness_id=tags.get("harness"),
                    behavior=behavior and eligible,
                    policy_checksum=tags.get("policy"),
                    sampled_from=drawn if isinstance(drawn, Mapping) else None,
                )
            )
    return tuple(decisions), left_out


def decisions_from_job(job: Mapping[str, Any], *, behavior: bool) -> tuple[DecisionSample, ...]:
    """The decisions of one spooled job that may train, episode by episode in the job's order, each in play order.

    A decision is the sample ``decision_from_row`` builds from its row: the
    episode's score is its reward, its task the group, and its ``release``,
    ``harness`` and ``policy`` tags its sources. A runner knows the checksum of
    the weights it served but not their release, so ``policy`` is what keeps a
    batch to the head's weights. ``behavior`` keeps the behavior probabilities
    of the decisions that are behavior samples: the answers' probabilities, or
    the distribution the policy drew from when it reshaped them. Any other
    decision has none. An episode not played for training, and a decision that
    never trains (``ineligible``), are left out.
    """
    return job_decisions(job, behavior=behavior)[0]


class ReefDataProvider:
    """Satisfies :class:`~honing.core.DataProvider`: the next job data Reef spooled, as one typed-decisions batch.

    The batch id names the Reef job (``reef:<scenario>/<job id>``), and the
    campaign writes it into the commit record of the move that trained on it.
    A contract draws the oldest job no move consumed and its kind did not
    skip. A decision keeps its behavior probabilities when the contract asks
    for them and its report says it is a behavior sample. Such a contract gets
    the job's behavior samples only. Whatever is left out is logged. A job with
    nothing left is marked skipped for the contract's kind, with the reason,
    and passed over for the next one. With nothing to draw it waits up to
    ``wait_s`` seconds, then returns ``None``, as it does for any contract
    other than ``typed_decisions``.
    """

    def __init__(self, spool_dir: Path, *, wait_s: float = 0.0, poll_s: float = 1.0) -> None:
        if wait_s < 0 or poll_s <= 0:
            raise ContractError("wait_s must be >= 0 and poll_s > 0")
        self.spool_dir = Path(spool_dir)
        self._wait_s = wait_s
        self._poll_s = poll_s

    def pending(self, contract: DataContract | None = None) -> list[Path]:
        """The spooled jobs no move consumed, ``contract``'s kind did not skip and Reef did not cancel, oldest
        first. Without a contract, a label contract's."""
        skipped = _skipped(contract)
        jobs = [
            path
            for path in self.spool_dir.glob("*.json")
            if not any(path.with_suffix(marker).exists() for marker in (CONSUMED, skipped, ".cancelled"))
        ]
        return sorted(jobs, key=lambda path: (json.loads(path.read_text())["submitted_at"], path.name))

    def next_batch(self, contract: DataContract) -> TrainingBatch | None:
        if contract.kind != "typed_decisions":
            return None
        deadline = time.monotonic() + self._wait_s
        while True:
            for path in self.pending(contract):
                batch = self._batch(path, contract)
                if batch is not None:
                    return batch
            if time.monotonic() >= deadline:
                return None
            time.sleep(self._poll_s)

    def _batch(self, path: Path, contract: DataContract) -> TrainingBatch | None:
        """``path``'s job as a batch for ``contract``, marked consumed; ``None`` when nothing in it can train under
        ``contract``, and then the job is marked skipped for ``contract``'s kind, with the reason."""
        job = json.loads(path.read_text())
        decisions, left_out = job_decisions(job, behavior=contract.requires_logprobs)
        if contract.requires_logprobs:
            kept = tuple(decision for decision in decisions if decision.behavior_probs is not None)
            if len(kept) < len(decisions):
                left_out["not a behavior sample"] += len(decisions) - len(kept)
            decisions = kept
        reasons = ", ".join(f"{count} {reason}" for reason, count in sorted(left_out.items()))
        kind = "logprob" if contract.requires_logprobs else "label"
        if not decisions:
            _write_durably(
                path.with_suffix(_skipped(contract)),
                json.dumps({"job_id": job["job_id"], "contract": kind, "left_out": dict(sorted(left_out.items()))}),
            )
            logger.info(
                "Reef job %s holds nothing a %s contract trains on (%s); skipped for %s contracts and passed over",
                job["job_id"],
                kind,
                reasons or "no decisions",
                kind,
            )
            return None
        if left_out:
            logger.info("Reef job %s: left out %s", job["job_id"], reasons)
        batch = TrainingBatch(f"reef:{job['scenario']}/{job['job_id']}", contract, decisions=decisions)
        _write_durably(path.with_suffix(CONSUMED), "")
        return batch


def _skipped(contract: DataContract | None) -> str:
    return SKIPPED_RL if contract is not None and contract.requires_logprobs else SKIPPED_SFT


def _write_durably(path: Path, text: str) -> None:
    """Write ``path`` whole and make it durable: a consumed or skipped job must stay so after a crash."""
    partial = path.with_name(path.name + ".tmp")
    descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(descriptor, text.encode("utf-8"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(partial, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
