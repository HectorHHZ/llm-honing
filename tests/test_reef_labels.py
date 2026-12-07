"""Labels on Reef records (#259, point 5): typed, appended by revision, gold ones out of training and diagnosis."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest

from honing.backends.reef.labels import Label, current, for_diagnoser, for_training, label_record_id
from honing.backends.reef.records import decision_record_id, episode_report_id
from honing.core import ContractError
from honing.harness.diagnosis import DiagnosedDecision, Diagnosis

DIAGNOSIS = Diagnosis(
    episode_id="ep-1",
    cause="weights",
    confidence=0.8,
    explanation="fired into the wall",
    release_id="r1",
    harness_id="h1",
    decisions=(DiagnosedDecision(step=3, question="fire", option="hold"),),
)
DECISION = decision_record_id("ep-1", "req-3")


def label(kind: str = "score", body: dict[str, Any] | None = None, **fields: Any) -> Label:
    return Label(
        **{
            "target": episode_report_id("ep-1"),
            "episode": "ep-1",
            "kind": kind,
            "source": "grader",
            "producer": "tank grader",
            "split": "train",
            "body": body or {"score": 1.0},
            **fields,
        }
    )


@pytest.mark.unit
def test_a_label_reads_back_from_its_payload() -> None:
    corrected = label("corrected_action", {"chosen": {"fire": "hold"}}, target=DECISION, source="teacher", revision=2)
    assert Label.from_payload(corrected.to_record()["payload"]) == corrected
    assert corrected.to_record()["request_type"] == "inference"
    assert corrected.to_record()["payload"]["metadata"]["tags"] == {"episode": "ep-1"}


@pytest.mark.unit
def test_a_diagnosis_label_holds_the_diagnosis() -> None:
    held = Label.from_diagnosis(DIAGNOSIS, source="system2", producer="codex diagnoser v0", split="train")
    assert held.target == episode_report_id("ep-1")
    assert Label.from_payload(held.payload()).diagnosis() == DIAGNOSIS
    with pytest.raises(ContractError, match="holds no diagnosis"):
        label().diagnosis()


@pytest.mark.unit
def test_the_record_id_names_target_kind_source_and_revision() -> None:
    first = label()
    assert first.record_id == label_record_id(first.target, "score", "grader", 1)
    assert len({first.record_id, replace(first, revision=2).record_id, replace(first, source="user").record_id}) == 3
    assert label(producer="another grader").record_id == first.record_id


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kind", "body", "fields", "message"),
    [
        ("score", {"score": float("nan")}, {}, "finite number"),
        ("score", {"score": True}, {}, "finite number"),
        ("feedback", {"text": " "}, {}, "feedback label's text"),
        ("feedback", {"words": "x"}, {}, "'text'"),
        ("corrected_action", {"chosen": {}}, {}, "question: option"),
        ("corrected_action", {"chosen": {"fire": ""}}, {}, "corrected option of fire"),
        ("diagnosis", {"cause": "weights"}, {}, "has keys"),
        ("diagnosis", {**DIAGNOSIS.__dict__, "cause": "luck"} | {"decisions": []}, {}, "not a diagnosis"),
        ("score", {"score": 1.0}, {"revision": 0}, "whole number from 1"),
        ("score", {"score": 1.0}, {"revision": True}, "whole number from 1"),
        ("score", {"score": 1.0}, {"split": "test"}, "split"),
        ("score", {"score": 1.0}, {"source": "oracle"}, "source"),
        ("rating", {"score": 1.0}, {}, "kind"),
        ("score", {"score": 1.0}, {"producer": ""}, "producer"),
        ("score", ["score"], {}, "an object"),
    ],
)
def test_a_malformed_label_is_refused(kind: str, body: Any, fields: dict[str, Any], message: str) -> None:
    if isinstance(body, dict):
        body = {k: v for k, v in body.items() if k != "episode_id"}
    with pytest.raises(ContractError, match=message):
        label(kind, body, **fields)


@pytest.mark.unit
def test_another_format_or_version_is_refused() -> None:
    payload = label().payload()
    with pytest.raises(ContractError, match="not a honing-label"):
        Label.from_payload({**payload, "honing": {**payload["honing"], "format": "honing-decision"}})
    with pytest.raises(ContractError, match="version 2"):
        Label.from_payload({**payload, "honing": {**payload["honing"], "version": 2}})
    with pytest.raises(ContractError, match="has keys"):
        Label.from_payload({**payload, "honing": {**payload["honing"], "extra": 1}})
    with pytest.raises(ContractError, match="episode"):
        Label.from_payload({**payload, "metadata": None})


@pytest.mark.unit
def test_the_newest_revision_wins_and_sources_stay_apart() -> None:
    first, second = label(), label(body={"score": 0.5}, revision=2)
    user = label(source="user", producer="xuan")
    assert current([second, user, first]) == [second, user]
    with pytest.raises(ContractError, match="two different labels"):
        current([first, replace(first, body={"score": 0.0})])
    assert current([first, first]) == [first]


@pytest.mark.unit
def test_gold_labels_never_train_or_reach_a_diagnoser() -> None:
    train = Label.from_diagnosis(DIAGNOSIS, source="system2", producer="diagnoser", split="train")
    gold = Label.from_diagnosis(DIAGNOSIS, source="user", producer="annotator", split="heldout")
    val = label(split="val")
    demo = label(
        "corrected_action", {"chosen": {"fire": "hold"}}, target=DECISION, source="teacher", split="demonstration"
    )
    assert for_training([train, gold, val, demo]) == [train, demo]
    assert for_diagnoser([train, gold, val, demo]) == [train, demo]


@pytest.mark.functional
class TestStore:
    """``labelstore`` against the fake Reef: append by revision, read back, the decision record untouched."""

    @pytest.fixture
    def reef(self) -> Iterator[Any]:
        pytest.importorskip("reef_client")
        from tests.fakes.reef import FakeReef

        fake = FakeReef()
        yield fake
        fake.close()

    def test_append_keeps_the_original_and_every_revision(self, reef: Any) -> None:
        from reef_client import ReefClient

        from honing.backends.reef.labelstore import append_label, read_labels

        client = ReefClient(reef.url)
        decision = {"agent_record_id": DECISION, "request_type": "inference", "payload": {"honing": {"x": 1}}}
        client.post("/reef/records/batch", "s", {"records": [decision]})
        corrected = label("corrected_action", {"chosen": {"fire": "hold"}}, target=DECISION, source="teacher")
        assert append_label(client, "s", corrected).revision == 1
        assert append_label(client, "s", corrected).revision == 1  # a resend adds nothing
        newer = append_label(client, "s", replace(corrected, body={"chosen": {"fire": "turn"}}))
        assert newer.revision == 2
        assert read_labels(client, "s", DECISION, "corrected_action", "teacher") == [corrected, newer]
        assert read_labels(client, "s", DECISION, "corrected_action", "system2") == []
        assert reef.payloads("s")[DECISION] == {"honing": {"x": 1}}

    def test_a_writer_that_lost_the_race_takes_the_next_revision(self, reef: Any, monkeypatch: Any) -> None:
        from reef_client import ReefClient

        from honing.backends.reef import labelstore

        client = ReefClient(reef.url)
        theirs, mine = label(producer="them"), label(producer="me")
        reads = labelstore.read_labels

        def read_then_lose(*args: Any) -> list[Label]:
            # Another writer takes revision 1 between this writer's read and its write.
            found = reads(*args)
            if not found:
                client.post("/reef/records/batch", "s", {"records": [theirs.to_record()]})
            return found

        monkeypatch.setattr(labelstore, "read_labels", read_then_lose)
        assert labelstore.append_label(client, "s", mine) == replace(mine, revision=2)
        assert reads(client, "s", mine.target, "score", "grader") == [theirs, replace(mine, revision=2)]

    def test_errors_other_than_a_lost_race_raise(self, reef: Any, monkeypatch: Any) -> None:
        from reef_client import ReefClient, ReefClientError

        from honing.backends.reef import labelstore

        client = ReefClient(reef.url)
        reef.down = True
        with pytest.raises(ReefClientError):
            labelstore.read_labels(client, "s", DECISION, "score", "grader")
        reef.down = False
        monkeypatch.setattr(labelstore, "read_labels", lambda *args: [])
        reef.records[("s", label().record_id)] = ("inference", {"other": True})
        with pytest.raises(ContractError, match="other writers took"):
            labelstore.append_label(client, "s", label())
        reef.answer = 400
        with pytest.raises(ReefClientError):
            labelstore.append_label(client, "s", label())
