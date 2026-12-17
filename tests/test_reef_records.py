"""The Reef record format (#222): decisions and episode reports read back to what the decision log gives."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from honing.backends.reef import (
    DECISION_FORMAT,
    EPISODE_FORMAT,
    EPISODE_VERSION,
    MAX_BATCH_RECORDS,
    SPLITS,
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
from honing.backends.reef.tank import run_records, run_tags
from honing.backends.tank.decisions import decisions_from_log
from honing.core import ContractError

FIXTURES = sorted((Path(__file__).parent / "fixtures" / "decision_traces").glob("*/decisions.jsonl"))
TAGS = {"episode": "s3114-a", "task": "tank-3114", "release": "r1", "harness": "h1", "policy": "c0ffee"}


def import_tank_runs(argv: list[str]) -> int:
    """``scripts/reef/import_tank_runs.py``'s ``main``."""
    path = Path(__file__).resolve().parents[1] / "scripts/reef/import_tank_runs.py"
    spec = importlib.util.spec_from_file_location("import_tank_runs", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result: int = module.main(argv)
    return result


def rows(log: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def through_json(value: Any) -> Any:
    """``value`` as Reef hands it back: its stores sort object keys."""
    return json.loads(json.dumps(value, sort_keys=True))


@pytest.mark.unit
@pytest.mark.parametrize("log", FIXTURES, ids=lambda log: log.parent.name)
@pytest.mark.parametrize("behavior", [True, False])
def test_records_and_report_give_the_decision_logs_samples(log: Path, behavior: bool) -> None:
    logged = rows(log)
    tags = {**TAGS, "episode": log.parent.name}
    stored = {
        record["agent_record_id"]: through_json(record["payload"])
        for record in (RecordedDecision.from_row(row, tags).to_record() for row in logged)
    }
    report = EpisodeReport.from_payload(
        through_json(EpisodeReport.from_rows(logged, episode=tags["episode"], score=1.0, task="tank-3114").payload())
    )
    kwargs: dict[str, Any] = {"reward": 1.0, "group": "tank-3114", "release_id": "r1", "harness_id": "h1"}

    samples = [
        RecordedDecision.from_payload(stored[record_id]).sample(chosen, behavior=behavior, **kwargs)
        for record_id, chosen in report.decisions
    ]

    assert len(stored) == len(logged)
    assert samples == decisions_from_log(log.parent, behavior=behavior, **kwargs)


@pytest.mark.unit
def test_a_record_reads_back_whole() -> None:
    row = rows(FIXTURES[0])[0]
    decision = RecordedDecision.from_row(row, TAGS)
    back = RecordedDecision.from_payload(through_json(decision.payload()))
    assert back == RecordedDecision(
        request_id=row["request_id"],
        parts=row["contextParts"],
        questions=row["questions"],
        answers=row["answers"],
        tags=TAGS,
    )
    assert back.record_id == decision.record_id == decision_record_id("s3114-a", row["request_id"])
    assert decision.to_record()["request_type"] == "inference"
    assert decision.payload()["metadata"] == {"tags": TAGS}


@pytest.mark.unit
def test_ids_are_stable_and_name_the_episode() -> None:
    # A changed derivation would orphan every stored record, so the value is pinned.
    assert decision_record_id("ep", "blue-3114-1:motion") == "482791861431155914b0c6f20fc3c8fb"
    assert decision_record_id("ep", "blue-3114-1:motion") != decision_record_id("ep2", "blue-3114-1:motion")
    assert episode_report_id("ep") != decision_record_id("ep", "ep")
    assert len(episode_report_id("ep")) == 32


@pytest.mark.unit
def test_a_report_reads_back_whole() -> None:
    logged = rows(FIXTURES[0])
    report = EpisodeReport.from_rows(logged, episode="ep", score=-0.5, feedback="lost", task="t")
    payload = report.payload()
    assert set(payload) == {"score", "feedback", "references", "metadata"}
    assert payload["references"] == [decision_record_id("ep", row["request_id"]) for row in logged]
    assert EpisodeReport.from_payload(through_json(payload)) == report
    assert report.to_record()["agent_record_id"] == episode_report_id("ep")


@pytest.mark.parametrize(
    ("tags", "message"),
    [
        ({"task": "t"}, "episode tag"),
        ({"episode": "ep", "seat": "blue"}, "unknown tags"),
        ({"episode": "ep", "task": " t"}, "task tag"),
        ({"episode": "ep", "split": "validation"}, "split tag 'validation' is not one of"),
    ],
)
@pytest.mark.unit
def test_tags_are_refused(tags: dict[str, str], message: str) -> None:
    with pytest.raises(ContractError, match=message):
        RecordedDecision.from_row(rows(FIXTURES[0])[0], tags)


@pytest.mark.unit
def test_a_record_carries_what_its_episode_was_played_for() -> None:
    for split in SPLITS:
        decision = RecordedDecision.from_row(rows(FIXTURES[0])[0], {"episode": "ep", "split": split})
        assert RecordedDecision.from_payload(decision.payload()).tags["split"] == split
    assert set(TRAINING_SPLITS) == {"train", "demonstration"} < set(SPLITS)


@pytest.mark.unit
def test_an_import_takes_the_split_the_run_was_played_as_and_refuses_another(tmp_path: Path) -> None:
    run = tmp_path / "tank-val-s2001-red--h--p--abc"
    shutil.copytree(FIXTURES[0].parent, run)
    manifest = json.loads((run / "manifest.json").read_text())
    assert run_tags(run) == {"episode": run.name, "task": "tank-val-s2001-red"}
    assert run_tags(run, split="demonstration")["split"] == "demonstration"

    (run / "manifest.json").write_text(json.dumps({**manifest, "reef_tags": {"episode": "e", "split": "val"}}))
    assert run_tags(run)["split"] == "val"
    assert run_tags(run, split="val")["split"] == "val"
    with pytest.raises(ContractError, match="was played as split val, not demonstration"):
        run_tags(run, split="demonstration")
    with pytest.raises(ContractError, match="was played as split val"):
        import_tank_runs([str(run), "--out", str(tmp_path / "records.jsonl"), "--split", "train"])


@pytest.mark.unit
def test_tag_headers() -> None:
    assert tag_headers({"policy": "c", "episode": "e"}) == {"x-reef-tag-episode": "e", "x-reef-tag-policy": "c"}


@pytest.mark.unit
def test_a_choice_outside_the_options_is_refused() -> None:
    row = rows(FIXTURES[0])[0]
    decision = RecordedDecision.from_row(row, TAGS)
    key = next(iter(row["questions"]))
    for chosen, message in (({key: "nowhere"}, "not an option"), ({}, "the report chose")):
        with pytest.raises(ContractError, match=message):
            decision.sample(chosen, reward=None, group=None, release_id=None, harness_id=None, behavior=False)


@pytest.mark.unit
def test_a_record_without_a_probability_per_option_is_refused() -> None:
    row = rows(FIXTURES[0])[0]
    key = next(iter(row["questions"]))
    answers = {**row["answers"], key: {**row["answers"][key], "probabilities": {}}}
    with pytest.raises(ContractError, match="a probability per option"):
        RecordedDecision.from_row({**row, "answers": answers}, TAGS)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda p: p["honing"].update(version=3), "version 3"),
        (lambda p: p["honing"].update(version=2), "has keys"),
        (lambda p: p["honing"].update(format="other"), "not a honing-decision"),
        (lambda p: p["honing"].update(extra=1), "has keys"),
        (lambda p: p.pop("metadata"), "metadata.tags"),
    ],
)
@pytest.mark.unit
def test_another_format_is_refused(change: Any, message: str) -> None:
    payload = through_json(RecordedDecision.from_row(rows(FIXTURES[0])[0], TAGS).payload())
    change(payload)
    with pytest.raises(ContractError, match=message):
        RecordedDecision.from_payload(payload)


@pytest.mark.unit
def test_a_report_is_refused() -> None:
    with pytest.raises(ContractError, match="each record once"):
        EpisodeReport(episode="ep", score=1.0, decisions=(("a", {"q": "x"}), ("a", {"q": "y"})))
    with pytest.raises(ContractError, match="finite number"):
        EpisodeReport(episode="ep", score=float("nan"))
    payload = through_json(EpisodeReport(episode="ep", score=1.0, decisions=(("a", {"q": "x"}),)).payload())
    payload["references"].append("b")
    with pytest.raises(ContractError, match="one choice per reference"):
        EpisodeReport.from_payload(payload)


@pytest.mark.unit
def test_batches_keep_order_under_both_limits() -> None:
    records = [
        {"agent_record_id": str(i), "request_type": "inference", "payload": {"x": "y" * 100}} for i in range(25)
    ]
    by_count = list(batches(records, max_records=10))
    assert [len(batch) for batch in by_count] == [10, 10, 5]
    by_bytes = list(batches(records, max_bytes=600))
    assert all(len(json.dumps({"records": batch}).encode()) <= 600 for batch in by_bytes)
    assert [r for batch in by_bytes for r in batch] == records == [r for batch in by_count for r in batch]
    assert MAX_BATCH_RECORDS == 1000
    with pytest.raises(ContractError, match="over 100"):
        list(batches(records, max_bytes=100))


# Three actions kept apart (#259).

#: A rollout's motion row whose safety projection changed the motion.
PROJECTED = {
    "sampled_from": "model",
    "applied": {"options": {"motion": "stop_none"}, "controls": {"drive": "stop", "turn": "none", "fire": False}},
    "override": {
        "kind": "safety_projection",
        "detail": "motion forward_left is not admissible, projected to stop_none",
    },
    "ack": None,
    "eligibility": "behavior",
    "eligibility_reason": None,
}


def action(**changes: Any) -> dict[str, Any]:
    return {**PROJECTED, **changes}


@pytest.mark.unit
def test_an_action_reads_back_whole_and_a_row_without_one_reads_as_unknown() -> None:
    read = DecisionAction.from_json(through_json(PROJECTED))
    assert read == DecisionAction(
        sampled_from="model",
        eligibility="behavior",
        applied=PROJECTED["applied"],
        override=Override("safety_projection", PROJECTED["override"]["detail"]),
    )
    assert read.to_json() == PROJECTED
    assert DecisionAction.from_row({"action": PROJECTED}) == read
    assert DecisionAction.from_row(rows(FIXTURES[0])[0]) is None
    explicit = DecisionAction.from_json(action(sampled_from={"motion": {"stop_none": 0.5, "forward_left": 0.5}}))
    assert explicit.sampled_from == {"motion": {"stop_none": 0.5, "forward_left": 0.5}}
    acknowledged = DecisionAction.from_json(action(ack={"frame_hash": "abc"}))
    assert acknowledged.ack == {"frame_hash": "abc"}


@pytest.mark.unit
def test_a_greedy_choice_is_a_label_that_says_why() -> None:
    greedy = DecisionAction.from_json(action(sampled_from="greedy", eligibility="label", eligibility_reason="greedy"))
    assert (greedy.eligibility, greedy.eligibility_reason) == ("label", "greedy")
    teacher = DecisionAction.from_json(action(sampled_from="greedy", eligibility="label"))
    assert teacher.eligibility_reason is None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"sampled_from": "greedy"}, "greedy is not a behavior sample"),
        ({"sampled_from": None}, "not drawn is not a behavior sample"),
        ({"sampled_from": "argmax"}, "sampled_from must be"),
        ({"sampled_from": {"motion": {"stop_none": 2.0}}}, "out of"),
        ({"eligibility": "maybe"}, "eligibility 'maybe'"),
        ({"eligibility": "ineligible"}, "ineligible decision gives its reason"),
        ({"eligibility_reason": "greedy"}, "behavior sample gives no eligibility reason"),
        ({"override": {"kind": "fault", "detail": "x"}}, "override kind 'fault'"),
        ({"override": {"kind": None, "detail": "swap_selected_turn"}}, "nothing reported has no detail"),
        ({"override": {"kind": "forced"}}, "kind and detail"),
        ({"applied": {"options": {"motion": "stop_none"}}}, "options .* and the raw controls"),
        ({"ack": "frame"}, "acknowledgement"),
        ({"extra": 1}, "has keys"),
    ],
)
@pytest.mark.unit
def test_an_action_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ContractError, match=message):
        DecisionAction.from_json(action(**changes))


def projected_report(*actions: dict[str, Any] | None, chosen: str = "forward_left") -> EpisodeReport:
    return EpisodeReport(
        episode="ep",
        score=1.0,
        decisions=tuple((f"r{i}", {"motion": chosen}) for i in range(len(actions))),
        actions=tuple(None if a is None else DecisionAction.from_json(a) for a in actions),
    )


@pytest.mark.unit
def test_a_report_keeps_selected_and_applied_apart_and_reads_back_whole() -> None:
    applied_as_selected = action(
        applied={**PROJECTED["applied"], "options": {"motion": "forward_left"}}, override=None
    )
    report = projected_report(PROJECTED, applied_as_selected, None)
    payload = through_json(report.payload())
    # Without artifacts a report is still version 2, as #274 wrote it.
    assert payload["metadata"]["honing"]["version"] == 2 and EPISODE_VERSION == 3
    assert payload["metadata"]["honing"]["chosen"] == [{"motion": "forward_left"}] * 3
    assert payload["metadata"]["honing"]["actions"] == [PROJECTED, applied_as_selected, None]
    assert EpisodeReport.from_payload(payload) == report
    # Without actions every decision's is unknown.
    assert EpisodeReport(episode="ep", score=1.0, decisions=(("a", {"q": "x"}),)).actions == (None,)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"override": None}, "differs from the selected one, with no override"),
        ({"applied": {"options": {"weapon": "hold"}, "controls": {}}}, "applied answers"),
        ({"sampled_from": {"weapon": {"hold": 1.0}}}, "must cover the questions"),
    ],
)
@pytest.mark.unit
def test_a_report_refuses_an_action_that_does_not_fit_its_choice(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ContractError, match=message):
        projected_report(action(**changes))


@pytest.mark.unit
def test_only_a_replacing_override_can_apply_the_selected_action() -> None:
    with pytest.raises(ContractError, match="safety_projection' changed nothing"):
        projected_report(PROJECTED, chosen="stop_none")
    with pytest.raises(ContractError, match="kind None changed nothing"):
        projected_report(action(override={"kind": None, "detail": None}), chosen="stop_none")
    forced = action(
        override={"kind": "forced", "detail": "one legal action"},
        sampled_from=None,
        eligibility="ineligible",
        eligibility_reason="forced",
    )
    assert projected_report(forced, chosen="stop_none").actions[0] is not None
    with pytest.raises(ContractError, match="needs the applied action"):
        projected_report(action(applied=None))


@pytest.mark.unit
def test_a_version_1_report_still_reads_with_no_actions() -> None:
    # As #229's EpisodeReport wrote it.
    v1 = {
        "score": 1.0,
        "feedback": None,
        "references": ["a", "b"],
        "metadata": {
            "task": "t",
            "honing": {"format": EPISODE_FORMAT, "version": 1, "episode": "ep", "chosen": [{"q": "x"}, {"q": "y"}]},
        },
    }
    report = EpisodeReport.from_payload(v1)
    assert report.decisions == (("a", {"q": "x"}), ("b", {"q": "y"})) and report.actions == (None, None)
    for version, change in ((1, {"actions": [None, None]}), (2, {}), (3, {"actions": [None, None]})):
        body = {**v1["metadata"]["honing"], "version": version, **change}  # type: ignore[dict-item]
        with pytest.raises(ContractError, match=r"has keys|reads versions"):
            EpisodeReport.from_payload({**v1, "metadata": {**v1["metadata"], "honing": body}})


@pytest.mark.unit
def test_the_report_id_did_not_move_with_the_version() -> None:
    # A changed derivation would make a second report for an episode already reported, so the value is pinned.
    assert episode_report_id("ep") == hashlib.sha256(b"honing-episode\x001\x00ep").hexdigest()[:32]


@pytest.mark.unit
def test_the_label_is_the_selected_action_with_its_own_probabilities_never_the_applied_one() -> None:
    row = next(row for row in rows(FIXTURES[0]) if set(row["questions"]) == {"motion"})
    selected = row["chosen"]["motion"]
    other = next(option for option in row["questions"]["motion"]["criteria"] if option != selected)
    moved = action(
        applied={"options": {"motion": other}, "controls": {}},
        override={"kind": None, "detail": None},
    )
    report = EpisodeReport.from_rows([{**row, "action": moved}], episode="ep", score=1.0)
    record = RecordedDecision.from_row(row, TAGS)
    [(_, chosen)] = report.decisions
    sample = record.sample(chosen, reward=1.0, group="g", release_id=None, harness_id=None, behavior=True)
    assert sample.chosen == (("motion", selected),)
    assert sample.behavior_probs == (
        ("motion", tuple((o, float(p)) for o, p in row["answers"]["motion"]["probabilities"].items())),
    )


@pytest.mark.unit
def test_a_row_names_its_branch_and_an_older_row_reads_as_no_branch() -> None:
    row = rows(FIXTURES[0])[0]
    assert "branch" not in row and RecordedDecision.from_row(row, TAGS).branch is None
    kept = RecordedDecision.from_row({**row, "branch": "forward_left"}, TAGS)
    assert kept.branch == "forward_left"
    assert RecordedDecision.from_payload(through_json(kept.payload())) == kept
    assert RecordedDecision.from_row({**row, "branch": None}, TAGS).branch is None


# What a decision record keeps of its reply, and the files a report names (#259 point 3).


#: A reply as a Jev server sends it, for the first fixture row's request.
def jev_reply(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["request_id"],
        "answers": row["answers"],
        "stateText": "\n".join(row["contextParts"]["essential"]),
        "trimmed": [{"section": "logs", "text": "an old log line"}],
        "tokenAudit": {key: {"inputTokens": 310, "stateTruncated": False} for key in row["questions"]},
        "modelResult": {"probabilities": [[0.25, 0.75]]},
        "latencyMs": 12.5,
    }


@pytest.mark.unit
def test_a_record_keeps_what_the_reply_said_the_model_was_given_as_version_2() -> None:
    row = rows(FIXTURES[0])[0]
    kept = decide_reply(jev_reply(row))
    assert kept == {
        "stateTextSha256": hashlib.sha256(row["contextParts"]["essential"][0].encode("utf-8")).hexdigest(),
        "trimmed": [{"section": "logs", "text": "an old log line"}],
        "tokenAudit": jev_reply(row)["tokenAudit"],
    }
    decision = RecordedDecision.from_row({**row, "reply": kept}, TAGS)
    payload = through_json(decision.payload())
    assert payload["honing"]["version"] == 2 and payload["honing"]["reply"] == kept
    assert RecordedDecision.from_payload(payload) == decision
    # The id does not move with the version, so a resend of either is a retry of its own record.
    assert decision.record_id == RecordedDecision.from_row(row, TAGS).record_id


@pytest.mark.unit
def test_a_record_without_a_reply_is_still_version_1_unchanged() -> None:
    row = rows(FIXTURES[0])[0]
    assert "reply" not in row and decide_reply({"stateText": "s", "trimmed": []}) is None
    decision = RecordedDecision.from_row(row, TAGS)
    payload = through_json(decision.payload())
    assert payload["honing"]["version"] == 1 and "reply" not in payload["honing"]
    assert RecordedDecision.from_payload(payload) == decision and decision.reply is None
    assert RecordedDecision.from_row({**row, "reply": None}, TAGS) == decision


@pytest.mark.unit
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.update(stateTextSha256="ABC"), "not a SHA-256"),
        (lambda r: r.update(trimmed=[{"section": "logs"}]), "list of"),
        (lambda r: r.update(tokenAudit={"elsewhere": {}}), "one entry per question"),
        (lambda r: r.update(tokenAudit=dict.fromkeys(r["tokenAudit"], 1)), "entries are objects"),
        (lambda r: r.update(extra=1), "has keys"),
    ],
)
def test_a_reply_that_does_not_fit_its_record_is_refused(change: Any, message: str) -> None:
    row = rows(FIXTURES[0])[0]
    kept = decide_reply(jev_reply(row))
    assert kept is not None
    change(kept)
    with pytest.raises(ContractError, match=message):
        RecordedDecision.from_row({**row, "reply": kept}, TAGS)


@pytest.mark.unit
def test_a_version_2_record_without_its_reply_is_refused() -> None:
    row = rows(FIXTURES[0])[0]
    payload = through_json(RecordedDecision.from_row({**row, "reply": decide_reply(jev_reply(row))}, TAGS).payload())
    payload["honing"]["reply"] = None
    with pytest.raises(ContractError, match=f"version 2 {DECISION_FORMAT} record holds a reply"):
        RecordedDecision.from_payload(payload)


def ref(location: str = "states.jsonl", **changes: Any) -> ArtifactRef:
    return ArtifactRef(
        **{"kind": "raw_states", "location": location, "format_version": 1, "sha256": "a" * 64, **changes}
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"kind": "screenshot"}, "artifact kind"),
        ({"location": "/runs/x/states.jsonl"}, "not a path under"),
        ({"location": "../other/states.jsonl"}, "not a path under"),
        ({"location": "a//b"}, "not a path under"),
        ({"location": "a\\b"}, "not a path under"),
        ({"format_version": True}, "positive integer"),
        ({"format_version": 0}, "positive integer"),
        ({"sha256": "A" * 64}, "lowercase hex"),
        ({"sha256": "a" * 63}, "lowercase hex"),
    ],
)
def test_an_artifact_ref_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ContractError, match=message):
        ref(**changes)


@pytest.mark.unit
def test_a_report_names_its_artifacts_as_version_3_and_reads_back() -> None:
    artifacts = (ref("manifest.json", kind="manifest"), ref("states.jsonl", format_version=2))
    report = EpisodeReport(episode="ep", score=1.0, decisions=(("a", {"q": "x"}),), artifacts=artifacts)
    payload = through_json(report.payload())
    assert payload["metadata"]["honing"]["version"] == EPISODE_VERSION == 3
    assert payload["metadata"]["honing"]["artifacts"] == [artifact.to_json() for artifact in artifacts]
    assert EpisodeReport.from_payload(payload) == report
    with pytest.raises(ContractError, match="each artifact once"):
        EpisodeReport(episode="ep", score=1.0, artifacts=(ref(), ref(kind="events")))
    for artifacts_given, message in (([], "names its artifacts"), ([{"kind": "manifest"}], "artifact ref has keys")):
        changed = through_json(payload)
        changed["metadata"]["honing"]["artifacts"] = artifacts_given
        with pytest.raises(ContractError, match=message):
            EpisodeReport.from_payload(changed)


@pytest.mark.unit
def test_a_version_1_or_2_report_reads_with_no_artifacts() -> None:
    report = EpisodeReport(episode="ep", score=1.0, decisions=(("a", {"q": "x"}),))
    payload = through_json(report.payload())
    assert payload["metadata"]["honing"]["version"] == 2 and "artifacts" not in payload["metadata"]["honing"]
    assert EpisodeReport.from_payload(payload).artifacts == ()
    with pytest.raises(ContractError, match="has keys"):
        payload["metadata"]["honing"]["artifacts"] = [ref().to_json()]
        EpisodeReport.from_payload(payload)


@pytest.mark.unit
def test_an_imported_tank_run_names_the_files_its_round_left(tmp_path: Path) -> None:
    run = tmp_path / "tank-s3114"
    shutil.copytree(FIXTURES[0].parent, run)
    *_, report = run_records(run, run_tags(run))
    artifacts = report["payload"]["metadata"]["honing"]["artifacts"]
    outputs = json.loads((run / "manifest.json").read_text())["outputs"]
    assert [(a["kind"], a["location"]) for a in artifacts] == [("manifest", "manifest.json")] + [
        ({"decisions.jsonl": "decisions", "events.jsonl": "events", "result.json": "result"}[name], name)
        for name in outputs
    ]
    assert all(a["sha256"] == outputs[a["location"]] for a in artifacts[1:])
    # A file that changed after the round is refused, so a report never names it.
    with (run / "events.jsonl").open("a") as events:
        events.write("{}\n")
    with pytest.raises(ContractError, match=r"events\.jsonl changed after the round"):
        run_records(run, run_tags(run))


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node 22")
def test_a_teacher_round_imports_with_no_model_reply(tmp_path: Path) -> None:
    """The planner teacher is no model: its rows keep no reply, so its round imports as version 1 records."""
    integration = Path(__file__).resolve().parents[1] / "integrations/tank-war"
    run = tmp_path / "demo"
    arguments = ["--teacher", "--seed=2001", "--seat=blue", "--seconds=2", f"--out={run}"]
    subprocess.run(["node", "scripts/match.mjs", *arguments], cwd=integration, check=True, capture_output=True)
    assert all(row["reply"] is None for row in rows(run / "decisions.jsonl"))
    out = tmp_path / "records.jsonl"
    assert import_tank_runs([str(run), "--out", str(out), "--split", "demonstration"]) == 0
    payloads = [r["payload"].get("honing", {}) for r in rows(out)]
    decisions = [p for p in payloads if p.get("format") == DECISION_FORMAT]
    assert decisions and all(d["version"] == 1 for d in decisions)
