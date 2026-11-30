"""Reef's job data as Honing's training batches (#227).

Honing's recipe in ``integrations/reef/`` has Reef spool each training job's
data to ``<spool>/<job id>.json``, and the job runs until Honing marks it
consumed. :class:`ReefDataProvider` is that reader: at a train move it turns
the oldest job data no move of the same contract kind has consumed into one
``typed_decisions`` batch, then marks it consumed for that kind. A contract
that asks for behavior probabilities (a logprob contract, RL) writes
``<job id>.consumed-rl``; any other (a label contract, SFT) writes
``<job id>.consumed-sft``. A ``<job id>.consumed`` written before the two kinds
counts for both. So a job trains at most once per kind: a sampled decision can
train once as a label and once as a behavior sample. Reef consumed the job's
records when it submitted the job, so data drawn for a move the gate rejects
never trains again for that kind, even after a restart. One campaign reads a
spool.

A decision keeps behavior probabilities only when its report says it was
drawn from them (``eligibility`` ``behavior``, #259): a greedy choice, a
teacher's label and a decision whose report predates actions never pass as
behavior samples, whatever the contract asks. A contract that asks for
behavior probabilities gets the behavior samples only, and the rest are
dropped and logged. A greedy round's decisions are all labels, so its whole
episode drops and a rollout's group stays whole. A job with no behavior
sample at all is marked consumed for logprob contracts, logged and passed
over, so it never blocks the next one, and stays for a label contract. A
decision that never trains (``ineligible``: a forced or scripted move) is
dropped under any contract.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from honing.backends.reef.records import EPISODE_FORMAT, EPISODE_VERSIONS, DecisionAction, RecordedDecision
from honing.core import ContractError, DataContract, DecisionSample, TrainingBatch

logger = logging.getLogger(__name__)

#: What ``integrations/reef/backend.py`` writes for each job.
JOB_FORMAT = "honing-job-data"
JOB_VERSION = 1
#: The marker a contract kind writes next to a job it consumed: a logprob contract's, and a label contract's.
CONSUMED_RL = ".consumed-rl"
CONSUMED_SFT = ".consumed-sft"
#: The marker written before there were two kinds. It counts as consumed for both.
CONSUMED_EITHER = ".consumed"
#: The decision record's fields that each step of a spooled trajectory carries under ``extra.honing``.
DECISION_KEYS = ("format", "version", "request_id", "branch", "parts", "questions", "answers")


def decisions_from_job(job: Mapping[str, Any], *, behavior: bool) -> tuple[DecisionSample, ...]:
    """The decisions of one spooled job, episode by episode in the job's order, each in play order.

    A decision is the sample ``decision_from_row`` builds from its row: the
    episode's score is its reward, its task the group, and its ``release``,
    ``harness`` and ``policy`` tags its sources. A runner knows the checksum of
    the weights it served but not their release, so ``policy`` is what keeps a
    batch to the head's weights. ``behavior`` keeps the behavior probabilities
    of the decisions that are behavior samples: the answers' probabilities, or
    the distribution the policy drew from when it reshaped them. Any other
    decision has none. A decision that never trains (``ineligible``) is left
    out.
    """
    if job.get("format") != JOB_FORMAT or job.get("version") != JOB_VERSION:
        raise ContractError(f"job data must be {JOB_FORMAT} version {JOB_VERSION}")
    decisions: list[DecisionSample] = []
    for sample in job["samples"]:
        trajectory = sample["trajectory"]
        episode = trajectory["extra"]["honing"]
        if episode.get("format") != EPISODE_FORMAT or episode.get("version") not in EPISODE_VERSIONS:
            raise ContractError(f"job {job['job_id']} holds a trajectory that is not a {EPISODE_FORMAT} episode")
        tags = episode["tags"]
        for step in trajectory["steps"]:
            honing = step["extra"]["honing"]
            record = RecordedDecision.from_payload(
                {"honing": {key: honing[key] for key in DECISION_KEYS}, "metadata": {"tags": tags}}
            )
            action = None if honing.get("action") is None else DecisionAction.from_json(honing["action"])
            if action is not None:
                action.check(honing["chosen"], f"record {honing.get('record_id')}")
                if action.eligibility == "ineligible":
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
    return tuple(decisions)


class ReefDataProvider:
    """Satisfies :class:`~honing.core.DataProvider`: the next job data Reef spooled, as one typed-decisions batch.

    The batch id names the Reef job (``reef:<scenario>/<job id>``), and the
    campaign writes it into the commit record of the move that trained on it.
    Each contract kind draws the oldest job it has not consumed: a logprob
    contract by ``<job id>.consumed-rl``, a label contract by
    ``<job id>.consumed-sft``. A decision keeps its behavior probabilities when
    the contract asks for them and its report says it is a behavior sample.
    Such a contract gets the job's behavior samples only: the other decisions
    are dropped and logged. A job with none is marked consumed for logprob
    contracts, logged, and passed over for the next one. With nothing to draw
    it waits up to ``wait_s`` seconds, then returns ``None``, as it does for
    any contract other than ``typed_decisions``.
    """

    def __init__(self, spool_dir: Path, *, wait_s: float = 0.0, poll_s: float = 1.0) -> None:
        if wait_s < 0 or poll_s <= 0:
            raise ContractError("wait_s must be >= 0 and poll_s > 0")
        self.spool_dir = Path(spool_dir)
        self._wait_s = wait_s
        self._poll_s = poll_s

    def pending(self, contract: DataContract | None = None) -> list[Path]:
        """The spooled jobs no move of ``contract``'s kind consumed and Reef did not cancel, oldest first.
        Without a contract, a label contract's."""
        marker = _marker(contract)
        jobs = [
            path
            for path in self.spool_dir.glob("*.json")
            if not path.with_suffix(marker).exists()
            and not path.with_suffix(CONSUMED_EITHER).exists()
            and not path.with_suffix(".cancelled").exists()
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
        """``path``'s job as a batch for ``contract``, marked consumed for its kind; ``None`` for a logprob contract
        when the job holds no behavior sample, which is then marked consumed for logprob contracts only."""
        job = json.loads(path.read_text())
        decisions = decisions_from_job(job, behavior=contract.requires_logprobs)
        if contract.requires_logprobs:
            kept = tuple(decision for decision in decisions if decision.behavior_probs is not None)
            if not kept:
                _mark(path.with_suffix(CONSUMED_RL))
                logger.info(
                    "Reef job %s holds no behavior samples in its %d decisions; consumed for logprob contracts "
                    "and passed over, still there for label contracts",
                    job["job_id"],
                    len(decisions),
                )
                return None
            if len(kept) < len(decisions):
                logger.info(
                    "Reef job %s: dropped %d of %d decisions that are not behavior samples",
                    job["job_id"],
                    len(decisions) - len(kept),
                    len(decisions),
                )
            decisions = kept
        batch = TrainingBatch(f"reef:{job['scenario']}/{job['job_id']}", contract, decisions=decisions)
        _mark(path.with_suffix(_marker(contract)))
        return batch


def _marker(contract: DataContract | None) -> str:
    return CONSUMED_RL if contract is not None and contract.requires_logprobs else CONSUMED_SFT


def _mark(path: Path) -> None:
    """Create ``path`` and make it durable: a consumed job must stay consumed after a crash."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
