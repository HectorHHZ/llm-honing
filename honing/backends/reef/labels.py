"""Labels on Honing's Reef records (#259, point 5): scores, feedback, diagnoses and corrected actions, kept apart.

A label is a record of its own. It names the record it labels, its ``target``
(an episode report or a decision record), and never changes it. Besides its
body, a label has:

- **a kind**: ``score``, ``feedback``, ``diagnosis`` (#172's
  :class:`~honing.harness.diagnosis.Diagnosis`) or ``corrected_action`` (the
  choice a teacher or System 2 would have made, #177);
- **a source**, who labelled: ``grader``, ``user``, ``system2`` or ``teacher``,
  and **a producer**, which one exactly: the teacher's ``labels.jsonl`` source,
  the diagnoser's model and prompt, a person;
- **a revision**, counted from 1 for each target, kind and source. A new
  revision is a new record. The newest wins on read (:func:`current`) and the
  older ones stay;
- **a split**, what the label may be used for, in the words of an episode's
  ``split`` tag (#274). ``val`` and ``heldout`` labels are gold: they never train
  (:func:`for_training`) and never reach a diagnoser (:func:`for_diagnoser`).

The record id is computed from the target, kind, source and revision. A resend
is then a retry, and Reef refuses the same revision with other content (409),
so two writers of one revision cannot both win.

A label travels as an inference record, the only other type Reef imports. No
report references it, so it never trains in Reef, and Honing's recipe does not
hold it (``integrations/reef/processor.py``). Reef keeps it, consumed or not,
until its record budget runs out (``RecordRetention``, Reef bc8c150, 20 GiB by
default). ``labelstore`` reads and appends labels over HTTP.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from honing.backends.reef.records import episode_report_id
from honing.core import ContractError
from honing.harness.diagnosis import DiagnosedDecision, Diagnosis

LABEL_FORMAT = "honing-label"
LABEL_VERSION = 1
KINDS = ("score", "feedback", "diagnosis", "corrected_action")
SOURCES = ("grader", "user", "system2", "teacher")
#: As #274's ``SPLITS``, the values of an episode's ``split`` tag.
SPLITS = ("train", "val", "heldout", "demonstration")
TRAINING_SPLITS = ("train", "demonstration")
GOLD_SPLITS = ("val", "heldout")


def label_record_id(target: str, kind: str, source: str, revision: int) -> str:
    """The id of revision ``revision`` of ``target``'s ``kind`` label from ``source``."""
    for value, what in ((target, "a label's target"), (kind, "a label's kind"), (source, "a label's source")):
        _require_text(value, what)
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise ContractError(f"a label's revision is a whole number from 1, got {revision!r}")
    fields = (LABEL_FORMAT, str(LABEL_VERSION), target, kind, source, str(revision))
    return hashlib.sha256("\x00".join(fields).encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True)
class Label:
    """One revision of one label on one record. ``episode`` is the target's ``episode`` tag."""

    target: str
    episode: str
    kind: str
    source: str
    producer: str
    split: str
    body: Mapping[str, Any]
    revision: int = 1

    def __post_init__(self) -> None:
        _require_text(self.episode, "a label's episode")
        _require_text(self.producer, "a label's producer")
        for value, allowed, what in (
            (self.kind, KINDS, "kind"),
            (self.source, SOURCES, "source"),
            (self.split, SPLITS, "split"),
        ):
            if value not in allowed:
                raise ContractError(f"a label's {what} is one of {list(allowed)}, got {value!r}")
        _check_body(self.kind, self.body)
        object.__setattr__(self, "body", _plain(self.body))
        label_record_id(self.target, self.kind, self.source, self.revision)

    @property
    def record_id(self) -> str:
        return label_record_id(self.target, self.kind, self.source, self.revision)

    @property
    def key(self) -> tuple[str, str, str]:
        """What a newer revision replaces: the target, kind and source."""
        return (self.target, self.kind, self.source)

    def payload(self) -> dict[str, Any]:
        body = {
            "format": LABEL_FORMAT,
            "version": LABEL_VERSION,
            **{k: v for k, v in asdict(self).items() if k != "episode"},
        }
        return {"honing": body, "metadata": {"tags": {"episode": self.episode}}}

    def to_record(self) -> dict[str, Any]:
        """The label as one entry of ``POST /reef/records/batch``."""
        return {"agent_record_id": self.record_id, "request_type": "inference", "payload": self.payload()}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> Label:
        """Read back a payload :meth:`payload` wrote. Refuses another format or version."""
        body = payload.get("honing")
        if not isinstance(body, Mapping) or body.get("format") != LABEL_FORMAT:
            raise ContractError(f"not a {LABEL_FORMAT} payload")
        if body.get("version") != LABEL_VERSION:
            raise ContractError(f"{LABEL_FORMAT} version {body.get('version')!r}; this Honing reads {LABEL_VERSION}")
        fields = {"format", "version", "target", "kind", "source", "producer", "split", "body", "revision"}
        if set(body) != fields:
            raise ContractError(f"a {LABEL_FORMAT} record has keys {sorted(fields)}, got {sorted(body)}")
        metadata = payload.get("metadata")
        tags = metadata.get("tags") if isinstance(metadata, Mapping) else None
        episode = tags.get("episode") if isinstance(tags, Mapping) else None
        return cls(episode=episode, **{k: v for k, v in body.items() if k not in ("format", "version")})  # type: ignore[arg-type]

    @classmethod
    def from_diagnosis(
        cls, diagnosis: Diagnosis, *, source: str, producer: str, split: str, revision: int = 1
    ) -> Label:
        """``diagnosis`` as a label on its episode's report. Its ``episode_id`` is the episode's ``episode`` tag."""
        body = {k: v for k, v in asdict(diagnosis).items() if k != "episode_id"}
        return cls(
            target=episode_report_id(diagnosis.episode_id),
            episode=diagnosis.episode_id,
            kind="diagnosis",
            source=source,
            producer=producer,
            split=split,
            body=body,
            revision=revision,
        )

    def diagnosis(self) -> Diagnosis:
        """The :class:`Diagnosis` a ``diagnosis`` label holds."""
        if self.kind != "diagnosis":
            raise ContractError(f"a {self.kind} label holds no diagnosis")
        decisions = tuple(DiagnosedDecision(**decision) for decision in self.body["decisions"])
        return Diagnosis(episode_id=self.episode, **{**self.body, "decisions": decisions})


def current(labels: Iterable[Label]) -> list[Label]:
    """The newest revision of each target, kind and source, in the order the keys first appear."""
    newest: dict[tuple[str, str, str], Label] = {}
    for label in labels:
        held = newest.get(label.key)
        if held is not None and held.revision == label.revision and held != label:
            raise ContractError(f"two different labels are revision {label.revision} of {label.key}")
        if held is None or label.revision > held.revision:
            newest[label.key] = label
    return list(newest.values())


def for_training(labels: Iterable[Label]) -> list[Label]:
    """The current labels that may train: a training split's. A gold label never does."""
    return [label for label in current(labels) if label.split in TRAINING_SPLITS]


def for_diagnoser(labels: Iterable[Label]) -> list[Label]:
    """The current labels a diagnoser may read: all but the gold ones, which grade it."""
    return [label for label in current(labels) if label.split not in GOLD_SPLITS]


def _check_body(kind: str, body: object) -> None:
    if not isinstance(body, Mapping):
        raise ContractError(f"a {kind} label's body is an object, got {body!r}")
    if kind == "score":
        score = body.get("score")
        if (
            set(body) != {"score"}
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise ContractError(f"a score label's body is {{'score': a finite number}}, got {dict(body)!r}")
    elif kind == "feedback":
        if set(body) != {"text"}:
            raise ContractError(f"a feedback label's body is {{'text': ...}}, got {dict(body)!r}")
        _require_text(body["text"], "a feedback label's text")
    elif kind == "corrected_action":
        chosen = body.get("chosen")
        if set(body) != {"chosen"} or not isinstance(chosen, Mapping) or not chosen:
            raise ContractError(
                f"a corrected_action label's body is {{'chosen': {{question: option}}}}, got {dict(body)!r}"
            )
        for question, option in chosen.items():
            _require_text(question, "a corrected question")
            _require_text(option, f"the corrected option of {question}")
    else:
        fields = {"cause", "confidence", "explanation", "release_id", "harness_id", "decisions"}
        if set(body) != fields or not isinstance(body["decisions"], (list, tuple)):
            raise ContractError(f"a diagnosis label's body has keys {sorted(fields)}, got {sorted(body)}")
        try:
            decisions = tuple(DiagnosedDecision(**decision) for decision in body["decisions"])
            Diagnosis(episode_id="check", **{**body, "decisions": decisions})
        except (TypeError, ValueError) as error:
            raise ContractError(f"a diagnosis label's body is not a diagnosis: {error}") from error


def _require_text(value: object, what: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ContractError(f"{what} must be a non-empty string without surrounding spaces, got {value!r}")


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


__all__ = [
    "GOLD_SPLITS",
    "KINDS",
    "LABEL_FORMAT",
    "LABEL_VERSION",
    "SOURCES",
    "SPLITS",
    "TRAINING_SPLITS",
    "Label",
    "current",
    "for_diagnoser",
    "for_training",
    "label_record_id",
]
