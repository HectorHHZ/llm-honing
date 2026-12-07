"""Read and append Honing's labels (#259, point 5) in a Reef scenario.

A label's record id names its target, kind, source and revision
(:func:`~honing.backends.reef.labels.label_record_id`), so :func:`read_labels`
asks Reef for revision 1, 2, ... by id, through Reef's audit read
``GET /reef/scenarios/{scenario}/records/{id}``, which serves consumed records
too, until Reef has none. It lists no records. A revision that Reef's record
budget evicted ends the read there.

:func:`append_label` writes the next revision. Reef refuses a revision another
writer took first (409), and then it reads again and takes the one after.
Appending what is already the newest revision writes nothing, so a resend
after a lost answer does not add a revision.

Follows Reef's ``read_record`` (reef/control/scenario/history.py) and
``import_records`` (reef/api/request_handling.py), Reef bc8c150.
"""

from __future__ import annotations

from dataclasses import replace

from reef_client import ReefClient, ReefClientError

from honing.backends.reef.labels import Label, label_record_id
from honing.core import ContractError

#: How many times :func:`append_label` reads again after another writer took its revision.
MAX_RACES = 5


def read_labels(client: ReefClient, scenario: str, target: str, kind: str, source: str) -> list[Label]:
    """Every revision of ``target``'s ``kind`` label from ``source`` that Reef keeps, oldest first."""
    labels: list[Label] = []
    while True:
        record_id = label_record_id(target, kind, source, len(labels) + 1)
        try:
            record = client.get(f"/reef/scenarios/{scenario}/records/{record_id}")
        except ReefClientError as error:
            if error.status == 404:
                return labels
            raise
        labels.append(Label.from_payload(record["payload"]))


def append_label(client: ReefClient, scenario: str, label: Label) -> Label:
    """Write ``label`` as the next revision of its target, kind and source, and return it as written."""
    for _ in range(MAX_RACES):
        written = read_labels(client, scenario, label.target, label.kind, label.source)
        if written and replace(written[-1], revision=label.revision) == label:
            return written[-1]
        label = replace(label, revision=len(written) + 1)
        try:
            client.post("/reef/records/batch", scenario, {"records": [label.to_record()]})
        except ReefClientError as error:
            if error.status != 409:
                raise
            continue
        return label
    raise ContractError(f"{MAX_RACES} other writers took the next revision of {label.key} first")


__all__ = ["MAX_RACES", "append_label", "read_labels"]
