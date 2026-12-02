"""The records Honing writes to Reef: one per answered decision request, and one report per graded episode.

Reef keeps every answered request as an ``AgentRecord`` and every piece of
feedback as a report that references the inferences it scores (#137). A
decision request has no chat messages, so Honing defines its own payload:

- **A decision record** is one request the decision server answered: its
  ``id``, the state's parts, the questions and the model's answers (a choice
  and a probability for every option). It is an inference record. The server
  writes it, so it holds what the model said, not what the game did.
- **An episode report** is the grade of one episode: the score, the feedback,
  the task, and the episode's decisions in play order. Each decision is the
  record id it references, the policy's choice for it, and its
  :class:`DecisionAction`. The choice is the training label, and only the game
  knows it: a rollout draws it from the probabilities, and safety can change
  the motion after the draw. So it travels in the report, not in the record. A
  request whose answer the game did not use is recorded but not referenced,
  and never trains.
- **A decision's action** keeps three actions apart (#259): the model's answer
  is the record's, the policy's selected action is the report's choice with
  the distribution it was drawn from (``sampled_from``), and the action the
  controller applied, with its reason when it differs (``override``) and the
  engine's acknowledgement (``ack``). The label stays the selected action,
  paired with its own distribution: an applied action is never paired with the
  model's probabilities. ``eligibility`` says whether the decision can be a
  behavior sample, a label only (a teacher's answer or a greedy choice), or
  never trains.

Record ids are computed from the episode and the request's ``id``. A resend is
then a retry, which Reef stores once, and a report can name its records
without asking Reef for receipts. The ``episode`` tag must be unique to one
attempt of one episode: Reef refuses the same id with other content.

Tags travel in ``payload.metadata.tags``, where Reef stores the
``x-reef-tag-*`` headers of an inference, so one import batch can carry
records of several episodes.

Reef stores a payload with its object keys sorted, so anything whose order
means something is a list of ``[name, value]`` pairs: the parts, the
questions, and each question's options. A sample's options are in that order.

Follows Reef's ``AgentRecord`` (reef/core/records_types.py), ``ReportPayload``
and ``with_request_tags`` (reef/api/wire.py) and ``import_records``
(reef/api/request_handling.py), Reef bc8c150. Differs: the payload is a
decision, not a chat exchange, and ids are derived, not drawn.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from honing.backends.tank.decisions import decision_from_row
from honing.core import ContractError, DecisionSample

DECISION_FORMAT = "honing-decision"
EPISODE_FORMAT = "honing-episode"
#: The decision record's payload version.
DECISION_VERSION = 1
#: The episode report's payload version. Version 2 adds each decision's action (#259); version 1 still reads.
EPISODE_VERSION = 2
EPISODE_VERSIONS = (1, 2)
#: The version the record and report ids are derived under. It is not a payload version: a new payload keeps the ids
#: of the records and reports already stored, so a resend stays a retry.
_ID_VERSION = "1"

#: What changed an applied action, as the controller reports it. An override of kind ``None`` is one nothing
#: reported: the record says only that applied differs from selected, never what caused it.
OVERRIDE_KINDS = ("safety_projection", "permission_veto", "forced", "scripted", "human")
#: Overrides that stand in for the policy's choice instead of changing it, so they can apply the selected action.
_REPLACING_KINDS = ("forced", "scripted", "human")
#: ``behavior``: a behavior sample, its label drawn from ``sampled_from``. ``label``: a label only, never a behavior
#: sample (a teacher's answer with the reason ``teacher``, or a greedy choice with the reason ``greedy``).
#: ``ineligible``: never trains, with a reason (a forced move, a scripted controller, a tank evaluation's choice).
ELIGIBILITY = ("behavior", "label", "ineligible")

#: The tags Honing sets. A campaign's episodes carry the first five and ``split``. A game
#: outside a campaign tags ``game``, and its scenario names the rest.
TAG_NAMES = ("episode", "task", "release", "harness", "policy", "game", "split")
#: What an episode was played for, as its ``split`` tag says: a training task, a validation task (a gate's), a
#: held-out task, or a demonstration designated for training. A tank task's split is its suite's.
SPLITS = ("train", "val", "heldout", "demonstration")
#: The splits whose episodes may train (#259). A validation or held-out episode, or one with no split, never does,
#: whatever its actions say: how a choice was made does not make its episode training data.
TRAINING_SPLITS = ("train", "demonstration")
TAG_HEADER_PREFIX = "x-reef-tag-"

#: Reef's import route takes 1 to 1000 records and at most 10 MiB a request
#: (reef/api/routes/records.py). A tank decision's parts are tens of KB, so the
#: byte limit binds first. The margin covers the client's encoding.
MAX_BATCH_RECORDS = 1000
MAX_BATCH_BYTES = 9 * 1024 * 1024


def _digest(*fields: str) -> str:
    # 32 hex digits, the length of Reef's own uuid4 receipts.
    return hashlib.sha256("\x00".join(fields).encode("utf-8")).hexdigest()[:32]


def decision_record_id(episode: str, request_id: str) -> str:
    """The id of the record of request ``request_id`` in ``episode``."""
    _require_text(episode, "the episode tag")
    _require_text(request_id, "a decision request's id")
    return _digest(DECISION_FORMAT, _ID_VERSION, episode, request_id)


def episode_report_id(episode: str) -> str:
    """The id of ``episode``'s report, so a resent report is a retry."""
    _require_text(episode, "the episode tag")
    return _digest(EPISODE_FORMAT, _ID_VERSION, episode)


def tag_headers(tags: Mapping[str, str]) -> dict[str, str]:
    """``tags`` as the ``x-reef-tag-*`` headers of a request that Reef serves and records itself."""
    return {TAG_HEADER_PREFIX + name: value for name, value in _checked_tags(tags).items()}


@dataclass(frozen=True)
class RecordedDecision:
    """One decision request the server answered, as its Reef record holds it.

    ``parts`` maps each state section to its lines, ``questions`` and
    ``answers`` are the request's and the reply's objects as sent, and
    ``branch`` names the branch the request was in, or is ``None`` for the
    request itself.
    """

    request_id: str
    parts: Mapping[str, Sequence[str]]
    questions: Mapping[str, Mapping[str, Any]]
    answers: Mapping[str, Mapping[str, Any]]
    tags: Mapping[str, str]
    branch: str | None = None

    def __post_init__(self) -> None:
        _require_text(self.request_id, "a decision request's id")
        _require_text(self.tags.get("episode"), "a decision record's episode tag")
        object.__setattr__(self, "tags", MappingProxyType(_checked_tags(self.tags)))
        if not isinstance(self.parts, Mapping) or not all(
            isinstance(lines, Sequence) and not isinstance(lines, str) and all(isinstance(x, str) for x in lines)
            for lines in self.parts.values()
        ):
            raise ContractError(f"decision {self.request_id}: parts must map each section to a list of lines")
        if not isinstance(self.questions, Mapping) or not self.questions:
            raise ContractError(f"decision {self.request_id}: questions must be a non-empty object")
        for key, question in self.questions.items():
            criteria = question.get("criteria") if isinstance(question, Mapping) else None
            if not isinstance(criteria, Mapping) or not criteria:
                raise ContractError(f"decision {self.request_id}: question {key} has no criteria")
            answer = self.answers.get(key) if isinstance(self.answers, Mapping) else None
            probabilities = answer.get("probabilities") if isinstance(answer, Mapping) else None
            if not isinstance(probabilities, Mapping) or set(probabilities) != set(criteria):
                raise ContractError(f"decision {self.request_id}: the answer to {key} needs a probability per option")
            if not all(_probability(p) for p in probabilities.values()):
                raise ContractError(f"decision {self.request_id}: the answer to {key} has a probability out of [0, 1]")
        if self.branch is not None:
            _require_text(self.branch, "a branch name")

    @property
    def episode(self) -> str:
        return self.tags["episode"]

    @property
    def record_id(self) -> str:
        return decision_record_id(self.episode, self.request_id)

    def payload(self) -> dict[str, Any]:
        """The record's payload, JSON-native."""
        return {
            "honing": {
                "format": DECISION_FORMAT,
                "version": DECISION_VERSION,
                "request_id": self.request_id,
                "branch": self.branch,
                "parts": [[name, list(lines)] for name, lines in self.parts.items()],
                "questions": [[key, _ordered_question(question)] for key, question in self.questions.items()],
                "answers": _plain(self.answers),
            },
            "metadata": {"tags": dict(self.tags)},
        }

    def to_record(self) -> dict[str, Any]:
        """The record as one entry of ``POST /reef/records/batch``."""
        return {"agent_record_id": self.record_id, "request_type": "inference", "payload": self.payload()}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RecordedDecision:
        """Read back a payload :meth:`payload` wrote, as Reef returns it. Refuses another format or version."""
        body = _versioned(payload.get("honing"), DECISION_FORMAT, (DECISION_VERSION,))
        keys = {"format", "version", "request_id", "branch", "parts", "questions", "answers"}
        if set(body) != keys:
            raise ContractError(f"a {DECISION_FORMAT} record has keys {sorted(keys)}, got {sorted(body)}")
        metadata = payload.get("metadata")
        tags = metadata.get("tags") if isinstance(metadata, Mapping) else None
        if not isinstance(tags, Mapping):
            raise ContractError(f"a {DECISION_FORMAT} record carries its tags in metadata.tags")
        parts, questions = body["parts"], body["questions"]
        if not _pairs(parts) or not _pairs(questions):
            raise ContractError(f"a {DECISION_FORMAT} record holds parts and questions as [name, value] pairs")
        ordered: dict[str, Mapping[str, Any]] = {}
        for key, question in questions:
            criteria = question.get("criteria") if isinstance(question, Mapping) else None
            if not isinstance(criteria, list) or not _pairs(criteria):
                raise ContractError(f"question {key} of a {DECISION_FORMAT} record holds its options as pairs")
            ordered[key] = {**question, "criteria": dict(criteria)}
        return cls(
            request_id=body["request_id"],
            parts=dict(parts),
            questions=ordered,
            answers=body["answers"],
            tags=tags,
            branch=body["branch"],
        )

    @classmethod
    def from_row(cls, row: Mapping[str, Any], tags: Mapping[str, str]) -> RecordedDecision:
        """The record of the request behind one ``decisions.jsonl`` row: what the server was asked and answered.

        A row names the branch its request was in, as the server's record does, so a round recorded live and
        imported again from its run directory makes the same records. A row written before rows named it has
        no ``branch`` and reads as a request of its own.
        """
        return cls(
            request_id=row["request_id"],
            parts=row["contextParts"],
            questions=row["questions"],
            answers=row["answers"],
            tags=tags,
            branch=row.get("branch"),
        )

    def sample(
        self,
        chosen: Mapping[str, str],
        *,
        reward: float | None,
        group: str | None,
        release_id: str | None,
        harness_id: str | None,
        behavior: bool,
        policy_checksum: str | None = None,
        sampled_from: Mapping[str, Mapping[str, float]] | None = None,
    ) -> DecisionSample:
        """The decision as a training sample, with ``chosen`` from the episode's report.

        Gives what :func:`~honing.backends.tank.decisions.decision_from_row` gives
        for the ``decisions.jsonl`` row this record was made from. ``behavior``
        keeps the answers' probabilities as behavior probabilities, or
        ``sampled_from`` when the policy drew from a distribution of its own.
        """
        if set(chosen) != set(self.questions):
            raise ContractError(
                f"decision {self.request_id}: the report chose {sorted(chosen)}, "
                f"the questions are {sorted(self.questions)}"
            )
        for key, option in chosen.items():
            if option not in self.questions[key]["criteria"]:
                raise ContractError(f"decision {self.request_id}: {option!r} is not an option of {key}")
        row = {"contextParts": self.parts, "questions": self.questions, "answers": self.answers, "chosen": chosen}
        if behavior and sampled_from is not None:
            for key, question in self.questions.items():
                if set(sampled_from.get(key) or ()) != set(question["criteria"]):
                    raise ContractError(
                        f"decision {self.request_id}: the distribution drawn from omits options of {key}"
                    )
            row["answers"] = {key: {"probabilities": sampled_from[key]} for key in self.questions}
        return decision_from_row(
            row,
            reward=reward,
            group=group,
            release_id=release_id,
            harness_id=harness_id,
            behavior=behavior,
            policy_checksum=policy_checksum,
        )


@dataclass(frozen=True)
class Override:
    """Why the applied action differs from the selected one: ``kind`` from :data:`OVERRIDE_KINDS`, or ``None``
    when nothing reported a reason, and then no ``detail`` either."""

    kind: str | None
    detail: str | None = None

    def __post_init__(self) -> None:
        if self.kind is not None and self.kind not in OVERRIDE_KINDS:
            raise ContractError(f"override kind {self.kind!r} is not one of {list(OVERRIDE_KINDS)}")
        if self.kind is None and self.detail is not None:
            raise ContractError("an override nothing reported has no detail")
        if self.detail is not None and (not isinstance(self.detail, str) or not self.detail):
            raise ContractError("an override's detail must be non-empty text or None")


@dataclass(frozen=True)
class DecisionAction:
    """What became of one decision's selected action (#259).

    ``sampled_from`` is ``"model"`` (drawn from the record's own
    probabilities), ``"greedy"`` (the most probable option, possibly of the
    admissible ones only), a distribution per question when the policy reshaped
    the model's, or ``None`` when no policy drew it. ``applied`` holds the
    applied action in the question's option space (``options``) and the game's
    raw ``controls``, or is ``None`` when the game does not report it.
    ``override`` is ``None`` when the applied action is the selected one. ``ack``
    is the engine's acknowledgement, where the game gives one.
    """

    sampled_from: str | Mapping[str, Mapping[str, float]] | None
    eligibility: str
    eligibility_reason: str | None = None
    applied: Mapping[str, Any] | None = None
    override: Override | None = None
    ack: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        self._check_eligibility()
        self._check_sampled_from()
        self._check_applied()
        if self.override is not None and not isinstance(self.override, Override):
            raise ContractError("an override must be an Override")
        if self.ack is not None and not isinstance(self.ack, Mapping):
            raise ContractError("an acknowledgement must be an object or None")

    def _check_eligibility(self) -> None:
        if self.eligibility not in ELIGIBILITY:
            raise ContractError(f"eligibility {self.eligibility!r} is not one of {list(ELIGIBILITY)}")
        if self.eligibility == "ineligible" and self.eligibility_reason is None:
            raise ContractError("an ineligible decision gives its reason")
        if self.eligibility == "behavior" and self.eligibility_reason is not None:
            raise ContractError("a behavior sample gives no eligibility reason")
        if self.eligibility_reason is not None:
            _require_text(self.eligibility_reason, "an eligibility reason")

    def _check_sampled_from(self) -> None:
        sampled = self.sampled_from
        if isinstance(sampled, Mapping):
            for key, distribution in sampled.items():
                if not isinstance(distribution, Mapping) or not distribution:
                    raise ContractError(f"the distribution drawn from for {key} must map options to probabilities")
                if not all(_probability(p) for p in distribution.values()):
                    raise ContractError(f"the distribution drawn from for {key} has a probability out of [0, 1]")
            object.__setattr__(self, "sampled_from", MappingProxyType({k: dict(v) for k, v in sampled.items()}))
        elif sampled not in ("model", "greedy", None):
            raise ContractError(f"sampled_from must be 'model', 'greedy', a distribution or None, got {sampled!r}")
        # A greedy choice was not drawn from any distribution, so it is never a behavior sample; nor is a choice
        # no policy drew.
        if self.eligibility == "behavior" and sampled in ("greedy", None):
            raise ContractError(f"a decision whose choice was {sampled or 'not drawn'} is not a behavior sample")

    def _check_applied(self) -> None:
        if self.applied is None:
            return
        options = self.applied.get("options") if isinstance(self.applied, Mapping) else None
        controls = self.applied.get("controls") if isinstance(self.applied, Mapping) else None
        if (
            set(self.applied) != {"options", "controls"}
            or not isinstance(options, Mapping)
            or not options
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in options.items())
            or not isinstance(controls, Mapping)
        ):
            raise ContractError("an applied action holds its options (question to option) and the raw controls")

    def check(self, chosen: Mapping[str, str], where: str) -> None:
        """Refuse an action that does not fit the selected action ``chosen``."""
        if isinstance(self.sampled_from, Mapping) and set(self.sampled_from) != set(chosen):
            raise ContractError(f"{where}: the distribution drawn from must cover the questions {sorted(chosen)}")
        if self.applied is None:
            if self.override is not None and self.override.kind not in _REPLACING_KINDS:
                raise ContractError(f"{where}: an override needs the applied action")
            return
        options = self.applied["options"]
        if set(options) != set(chosen):
            raise ContractError(f"{where}: applied answers {sorted(options)}, the questions are {sorted(chosen)}")
        if dict(options) != dict(chosen) and self.override is None:
            raise ContractError(f"{where}: the applied action differs from the selected one, with no override")
        if dict(options) == dict(chosen) and self.override is not None and self.override.kind not in _REPLACING_KINDS:
            raise ContractError(f"{where}: an override of kind {self.override.kind!r} changed nothing")

    def to_json(self) -> dict[str, Any]:
        return {
            "sampled_from": _plain(self.sampled_from),
            "applied": _plain(self.applied),
            "override": (
                None if self.override is None else {"kind": self.override.kind, "detail": self.override.detail}
            ),
            "ack": _plain(self.ack),
            "eligibility": self.eligibility,
            "eligibility_reason": self.eligibility_reason,
        }

    @classmethod
    def from_json(cls, value: object) -> DecisionAction:
        """Read back what :meth:`to_json` wrote, as a ``decisions.jsonl`` row or a report holds it."""
        keys = {"sampled_from", "applied", "override", "ack", "eligibility", "eligibility_reason"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise ContractError(f"a decision's action has keys {sorted(keys)}, got {value!r}")
        override = value["override"]
        if override is not None and (not isinstance(override, Mapping) or set(override) != {"kind", "detail"}):
            raise ContractError(f"an override has keys kind and detail, got {override!r}")
        return cls(
            sampled_from=value["sampled_from"],
            eligibility=value["eligibility"],
            eligibility_reason=value["eligibility_reason"],
            applied=value["applied"],
            override=None if override is None else Override(override["kind"], override["detail"]),
            ack=value["ack"],
        )

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> DecisionAction | None:
        """A ``decisions.jsonl`` row's action, or ``None`` for a row written before rows held one."""
        return None if row.get("action") is None else cls.from_json(row["action"])


@dataclass(frozen=True)
class EpisodeReport:
    """One graded episode, as its Reef report holds it.

    ``decisions`` are the episode's decisions in play order: each is the id of
    the record it references and the policy's choice for every question.
    ``actions`` holds each decision's action in the same order, ``None`` where
    it is unknown: a version 1 report, or a row written before rows held one.
    Left empty, every decision's action is unknown.
    """

    episode: str
    score: float
    feedback: str | None = None
    task: str | None = None
    decisions: tuple[tuple[str, Mapping[str, str]], ...] = field(default_factory=tuple)
    actions: tuple[DecisionAction | None, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _require_text(self.episode, "the episode tag")
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)) or not math.isfinite(self.score):
            raise ContractError(f"episode {self.episode}: the score must be a finite number, got {self.score!r}")
        if self.feedback is not None and not isinstance(self.feedback, str):
            raise ContractError(f"episode {self.episode}: feedback must be text or None")
        if self.task is not None:
            _require_text(self.task, "the task id")
        decisions = tuple((record_id, MappingProxyType(dict(chosen))) for record_id, chosen in self.decisions)
        ids = [record_id for record_id, _ in decisions]
        if len(set(ids)) != len(ids):
            raise ContractError(f"episode {self.episode}: a report references each record once")
        for record_id, chosen in decisions:
            _require_text(record_id, "a referenced record id")
            if not chosen or not all(isinstance(k, str) and isinstance(v, str) for k, v in chosen.items()):
                raise ContractError(f"episode {self.episode}: record {record_id} needs a choice per question")
        actions = tuple(self.actions) or (None,) * len(decisions)
        if len(actions) != len(decisions):
            raise ContractError(f"episode {self.episode}: a report has one action per decision, or none")
        for (record_id, chosen), action in zip(decisions, actions, strict=True):
            if action is not None:
                if not isinstance(action, DecisionAction):
                    raise ContractError(f"episode {self.episode}: record {record_id}'s action is not a DecisionAction")
                action.check(chosen, f"episode {self.episode}, record {record_id}")
        object.__setattr__(self, "decisions", decisions)
        object.__setattr__(self, "actions", actions)

    @property
    def record_id(self) -> str:
        return episode_report_id(self.episode)

    @property
    def references(self) -> tuple[str, ...]:
        return tuple(record_id for record_id, _ in self.decisions)

    def payload(self) -> dict[str, Any]:
        """The report's payload, as ``POST /reef/report`` takes it."""
        return {
            "score": float(self.score),
            "feedback": self.feedback,
            "references": list(self.references),
            "metadata": {
                "task": self.task,
                "honing": {
                    "format": EPISODE_FORMAT,
                    "version": EPISODE_VERSION,
                    "episode": self.episode,
                    "chosen": [dict(chosen) for _, chosen in self.decisions],
                    "actions": [None if action is None else action.to_json() for action in self.actions],
                },
            },
        }

    def to_record(self) -> dict[str, Any]:
        """The report as one entry of ``POST /reef/records/batch``, after the records it references."""
        return {"agent_record_id": self.record_id, "request_type": "report", "payload": self.payload()}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> EpisodeReport:
        """Read back a payload :meth:`payload` wrote, as Reef returns it. A version 1 report has no actions."""
        metadata = payload.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ContractError(f"an {EPISODE_FORMAT} report needs metadata")
        body = _versioned(metadata.get("honing"), EPISODE_FORMAT, EPISODE_VERSIONS)
        keys = {"format", "version", "episode", "chosen"} | ({"actions"} if body["version"] >= 2 else set())
        if set(body) != keys:
            raise ContractError(f"an {EPISODE_FORMAT} report has keys {sorted(keys)}, got {sorted(body)}")
        references, chosen = payload.get("references"), body["chosen"]
        if not isinstance(references, list) or not isinstance(chosen, list) or len(references) != len(chosen):
            raise ContractError(f"an {EPISODE_FORMAT} report has one choice per reference")
        actions = body.get("actions", [None] * len(chosen))
        if not isinstance(actions, list) or len(actions) != len(chosen):
            raise ContractError(f"an {EPISODE_FORMAT} report has one action per reference")
        return cls(
            episode=body["episode"],
            score=payload.get("score"),  # type: ignore[arg-type]
            feedback=payload.get("feedback"),
            task=metadata.get("task"),
            decisions=tuple(zip(references, chosen, strict=True)),
            actions=tuple(None if action is None else DecisionAction.from_json(action) for action in actions),
        )

    @classmethod
    def from_rows(
        cls,
        rows: Iterable[Mapping[str, Any]],
        *,
        episode: str,
        score: float,
        feedback: str | None = None,
        task: str | None = None,
    ) -> EpisodeReport:
        """The report of an episode whose ``decisions.jsonl`` holds ``rows``, in order."""
        rows = list(rows)
        return cls(
            episode=episode,
            score=score,
            feedback=feedback,
            task=task,
            decisions=tuple(
                (decision_record_id(episode, row["request_id"]), {key: row["chosen"][key] for key in row["questions"]})
                for row in rows
            ),
            actions=tuple(DecisionAction.from_row(row) for row in rows),
        )


def batches(
    records: Iterable[Mapping[str, Any]],
    *,
    max_records: int = MAX_BATCH_RECORDS,
    max_bytes: int = MAX_BATCH_BYTES,
) -> Iterator[list[Mapping[str, Any]]]:
    """``records`` in order, split into bodies that Reef's import route accepts.

    Refuses a single record larger than ``max_bytes``, which no batch can carry.
    """
    batch: list[Mapping[str, Any]] = []
    size = len(b'{"records": []}')
    for record in records:
        encoded = len(json.dumps(record).encode("utf-8")) + len(b", ")
        if encoded + len(b'{"records": []}') > max_bytes:
            raise ContractError(f"record {record.get('agent_record_id')} is {encoded} bytes, over {max_bytes}")
        if batch and (len(batch) == max_records or size + encoded > max_bytes):
            yield batch
            batch, size = [], len(b'{"records": []}')
        batch.append(record)
        size += encoded
    if batch:
        yield batch


def _checked_tags(tags: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(tags, Mapping):
        raise ContractError(f"tags must be an object, got {tags!r}")
    unknown = set(tags) - set(TAG_NAMES)
    if unknown:
        raise ContractError(f"unknown tags {sorted(unknown)}; Honing's tags are {list(TAG_NAMES)}")
    for name, value in tags.items():
        _require_text(value, f"the {name} tag")
    if "split" in tags and tags["split"] not in SPLITS:
        raise ContractError(f"the split tag {tags['split']!r} is not one of {list(SPLITS)}")
    return {name: tags[name] for name in TAG_NAMES if name in tags}


def _versioned(body: object, kind: str, versions: tuple[int, ...]) -> Mapping[str, Any]:
    if not isinstance(body, Mapping) or body.get("format") != kind:
        raise ContractError(f"not a {kind} payload")
    version = body.get("version")
    if isinstance(version, bool) or version not in versions:
        raise ContractError(f"{kind} version {version!r}; this Honing reads versions {list(versions)}")
    return body


def _ordered_question(question: Mapping[str, Any]) -> dict[str, Any]:
    return {**_plain(question), "criteria": [[option, text] for option, text in question["criteria"].items()]}


def _pairs(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str) for pair in value
    )


def _require_text(value: object, what: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ContractError(f"{what} must be a non-empty string without surrounding spaces, got {value!r}")


def _probability(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 <= value <= 1.0


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


__all__ = [
    "DECISION_FORMAT",
    "DECISION_VERSION",
    "ELIGIBILITY",
    "EPISODE_FORMAT",
    "EPISODE_VERSION",
    "EPISODE_VERSIONS",
    "MAX_BATCH_BYTES",
    "MAX_BATCH_RECORDS",
    "OVERRIDE_KINDS",
    "SPLITS",
    "TAG_HEADER_PREFIX",
    "TAG_NAMES",
    "TRAINING_SPLITS",
    "DecisionAction",
    "EpisodeReport",
    "Override",
    "RecordedDecision",
    "batches",
    "decision_record_id",
    "episode_report_id",
    "tag_headers",
]
