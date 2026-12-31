"""Honing's side of Reef (#137): the records it writes, the route its chat calls take, and the data provider.

Reef runs as its own service in its own Python 3.12 environment. Honing
reaches it only from this package, through ``reef-client`` (the ``reef``
extra) or Reef's OpenAI-compatible routes, and never imports ``reef`` itself.
See ``README.md`` here for the record format and the Reef code each module
follows.

``recorder`` (the decision server's recorder, #223), ``reporter`` (the
grader's reports, #225) and ``labelstore`` (#259) import ``reef_client``, so
they are not imported here: import ``honing.backends.reef.recorder``,
``.reporter`` or ``.labelstore`` itself.
"""

from honing.backends.reef.artifacts import check_artifacts, run_artifacts
from honing.backends.reef.chat import ReefChatRoute, chat_model
from honing.backends.reef.labels import Label, current, for_diagnoser, for_training, label_record_id
from honing.backends.reef.provider import JOB_FORMAT, JOB_VERSION, ReefDataProvider, decisions_from_job
from honing.backends.reef.records import (
    ARTIFACT_KINDS,
    DECISION_FORMAT,
    DECISION_VERSION,
    DECISION_VERSIONS,
    ELIGIBILITY,
    EPISODE_FORMAT,
    EPISODE_VERSION,
    EPISODE_VERSIONS,
    MAX_BATCH_BYTES,
    MAX_BATCH_RECORDS,
    OVERRIDE_KINDS,
    REPLY_KEYS,
    SPLITS,
    TAG_HEADER_PREFIX,
    TAG_NAMES,
    TRAINING_SPLITS,
    ArtifactRef,
    DecisionAction,
    EpisodeReport,
    Override,
    RecordedDecision,
    batches,
    decide_reply,
    decision_record_id,
    episode_report_id,
    tag_headers,
)

__all__ = [
    "ARTIFACT_KINDS",
    "DECISION_FORMAT",
    "DECISION_VERSION",
    "DECISION_VERSIONS",
    "ELIGIBILITY",
    "EPISODE_FORMAT",
    "EPISODE_VERSION",
    "EPISODE_VERSIONS",
    "JOB_FORMAT",
    "JOB_VERSION",
    "MAX_BATCH_BYTES",
    "MAX_BATCH_RECORDS",
    "OVERRIDE_KINDS",
    "REPLY_KEYS",
    "SPLITS",
    "TAG_HEADER_PREFIX",
    "TAG_NAMES",
    "TRAINING_SPLITS",
    "ArtifactRef",
    "DecisionAction",
    "EpisodeReport",
    "Label",
    "Override",
    "RecordedDecision",
    "ReefChatRoute",
    "ReefDataProvider",
    "batches",
    "chat_model",
    "check_artifacts",
    "current",
    "decide_reply",
    "decision_record_id",
    "decisions_from_job",
    "episode_report_id",
    "for_diagnoser",
    "for_training",
    "label_record_id",
    "run_artifacts",
    "tag_headers",
]
