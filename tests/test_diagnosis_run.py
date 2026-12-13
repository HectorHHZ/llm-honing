"""The System 2 diagnoser: requests, replies, records, caps, reruns and the CLI, with scripted chat models.

The shared Exp 0 tools are the reference for what a request holds and what a
record looks like: the request must be the text their Codex runner sends, each
saved answer must validate against their schema with their schema checker, and
their scorer must read the records as they are.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from honing.core import ChatMessage, ChatReply, ContractError
from honing.harness.diagnosis import (
    DIAGNOSES_FILE,
    SUMMARY_FILE,
    AnswerSchema,
    DiagnosedDecision,
    DiagnosisRecord,
    DiagnosisRun,
    Episode,
    Example,
)
from tests.conftest import REPO_ROOT, load_script
from tests.fakes.harness import FakeChatModel

EXP0 = REPO_ROOT / "integrations/_shared/exp0"
PROMPT = (EXP0 / "diagnosis_prompt.txt").read_text(encoding="utf-8")
SCHEMA_TEXT = (EXP0 / "diagnosis_schema.json").read_text(encoding="utf-8")
DECISIONS_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "cause": {"enum": ["harness", "weights", "controller", "uncertain"]},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "explanation": {"type": "string", "minLength": 1},
            "decisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"step": {"type": "integer"}, "question": {"type": "string"}},
                    "required": ["step", "question"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["cause", "confidence", "explanation"],
        "additionalProperties": False,
    }
)
EPISODES = (
    Episode("ab001", "The tank turned left and was hit.", probes="Repeats matched the reference."),
    Episode("ab002", "The tank fired and missed twice.", probes="Two repeats chose another option."),
)
EXAMPLE = Example(
    "dev001",
    "A reviewed development game.",
    {"cause": "controller", "confidence": 0.9, "explanation": "executed differs from selected"},
    probes="Example repeats.",
)


def answer(cause: str = "weights", confidence: float = 0.7) -> str:
    return json.dumps({"cause": cause, "confidence": confidence, "explanation": f"because {cause}"})


def make_run(
    chat: object, mode: str = "read", schema: str = SCHEMA_TEXT, prompt: str = PROMPT, **settings: object
) -> DiagnosisRun:
    if mode.endswith("+fewshot"):
        settings.setdefault("examples", (EXAMPLE,))
    return DiagnosisRun(
        chat=chat,  # type: ignore[arg-type]
        model_settings={"client": "scripted"},
        prompt=prompt,
        schema=AnswerSchema(schema),
        mode=mode,
        **settings,  # type: ignore[arg-type]
    )


def records(out: Path) -> list[DiagnosisRecord]:
    lines = (out / DIAGNOSES_FILE).read_text(encoding="utf-8").splitlines()
    return [DiagnosisRecord.from_json(json.loads(line)) for line in lines]


def summary(out: Path) -> dict[str, object]:
    return json.loads((out / SUMMARY_FILE).read_text(encoding="utf-8"))


@pytest.mark.unit
def test_scripted_replies_become_diagnoses_and_records_that_read_back(tmp_path: Path) -> None:
    fenced = "```json\n" + answer("controller", 0.4) + "\n```"
    chat = FakeChatModel([answer("weights", 0.7), fenced])

    result = make_run(chat).run(EPISODES, tmp_path)

    saved = records(tmp_path)
    assert [(r.episode_id, r.cause, r.diagnosis.confidence) for r in saved] == [  # type: ignore[union-attr]
        ("ab001", "weights", 0.7),
        ("ab002", "controller", 0.4),
    ]
    assert saved[0].diagnosis.explanation == "because weights"  # type: ignore[union-attr]
    assert result["status"] == "complete" and result["causes"]["weights"] == 1  # type: ignore[index]
    assert summary(tmp_path) == result


@pytest.mark.unit
def test_every_saved_answer_validates_against_the_schema_with_the_shared_checker(tmp_path: Path) -> None:
    schema_lite = load_script("integrations/_shared/exp0/schema_lite.py")
    schema = json.loads(SCHEMA_TEXT)
    chat = FakeChatModel([answer("harness", 1.0), "not json", "still not json"])

    make_run(chat).run(EPISODES, tmp_path)

    rows = [json.loads(line) for line in (tmp_path / DIAGNOSES_FILE).read_text(encoding="utf-8").splitlines()]
    valid = [row for row in rows if row.get("status") != "invalid"]
    assert len(valid) == 1
    for row in valid:
        assert schema_lite.errors({name: row[name] for name in ("cause", "confidence", "explanation")}, schema) == []


@pytest.mark.unit
def test_a_malformed_reply_is_retried_once_with_the_reason(tmp_path: Path) -> None:
    chat = FakeChatModel(['{"cause": "chance", "confidence": 0.5, "explanation": "luck"}', answer("uncertain", 0.2)])

    make_run(chat).run(EPISODES[:1], tmp_path)

    [record] = records(tmp_path)
    assert (record.cause, record.attempts) == ("uncertain", 2)
    retry = chat.conversations[1]
    assert retry[:-2] == chat.conversations[0]
    assert retry[-2] == ChatMessage("assistant", '{"cause": "chance", "confidence": 0.5, "explanation": "luck"}')
    assert "must be one of" in retry[-1].content


@pytest.mark.unit
def test_two_malformed_replies_save_the_episode_as_invalid_with_the_last_reply(tmp_path: Path) -> None:
    chat = FakeChatModel(["I think it was the harness.", '{"cause": "weights", "confidence": 2}'])

    result = make_run(chat).run(EPISODES[:1], tmp_path)

    [record] = records(tmp_path)
    assert (record.cause, record.attempts, record.diagnosis) == ("invalid", 2, None)
    assert record.raw_reply == '{"cause": "weights", "confidence": 2}'
    row = json.loads((tmp_path / DIAGNOSES_FILE).read_text(encoding="utf-8"))
    assert row["status"] == "invalid" and "cause" not in row
    assert result["causes"]["invalid"] == 1  # type: ignore[index]


@pytest.mark.unit
def test_the_shared_scorer_reads_the_records_and_counts_invalid_as_incorrect(tmp_path: Path) -> None:
    score = load_script("integrations/_shared/exp0/score.py")
    chat = FakeChatModel([answer("weights"), "no", "no"], cost_per_call=0.01)
    make_run(chat).run(EPISODES, tmp_path)
    replies = {row["episode_id"]: row for row in map(json.loads, (tmp_path / DIAGNOSES_FILE).open(encoding="utf-8"))}
    index = [
        {"episode_id": "ab001", "verified_component": "weights", "annotation_status": "verified"},
        {"episode_id": "ab002", "verified_component": "harness", "annotation_status": "verified"},
    ]

    scores = score.mode_scores(index, replies)

    assert (scores["correct"], scores["invalid_rate"], scores["attempts_total"]) == (1, 0.5, 3)
    totals = summary(tmp_path)
    assert scores["reported_usage_totals"] == {
        "input_tokens": totals["input_tokens"],
        "output_tokens": totals["output_tokens"],
    }
    assert scores["cost_usd"] == pytest.approx(totals["cost_usd"])


@pytest.mark.unit
def test_the_episode_turn_is_the_text_the_shared_codex_runner_sends() -> None:
    contract = load_script("integrations/_shared/exp0/contract.py")
    episode = EPISODES[0]

    read = make_run(FakeChatModel([])).messages(episode)
    probe = make_run(FakeChatModel([]), "probe").messages(episode)

    payload = {"episode_id": episode.episode_id, "trace": episode.text}
    assert read[-1] == ChatMessage("user", PROMPT.strip() + "\n\n" + contract.canonical(payload))
    with_probes = {**payload, "probe_results": episode.probes}
    assert probe[-1] == ChatMessage("user", PROMPT.strip() + "\n\n" + contract.canonical(with_probes))
    assert read[0].role == "system" and SCHEMA_TEXT in read[0].content


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["read", "probe", "read+fewshot", "probe+fewshot"])
def test_probe_results_reach_the_request_in_the_probe_modes_and_never_in_the_read_modes(
    tmp_path: Path, mode: str
) -> None:
    chat = FakeChatModel([answer(), answer()])

    make_run(chat, mode).run(EPISODES, tmp_path)

    for conversation, episode in zip(chat.conversations, EPISODES, strict=True):
        request = "\n".join(message.content for message in conversation)
        assert (episode.probes in request) == mode.startswith("probe")
        assert ("Example repeats." in request) == (mode == "probe+fewshot")
        assert ('"probe_results"' in request) == mode.startswith("probe")


@pytest.mark.unit
def test_examples_reach_the_request_as_answered_turns(tmp_path: Path) -> None:
    chat = FakeChatModel([answer()])

    make_run(chat, "read+fewshot").run(EPISODES[:1], tmp_path)

    system, example_turn, example_answer, episode_turn = chat.conversations[0]
    assert (system.role, example_turn.role, example_answer.role, episode_turn.role) == (
        "system",
        "user",
        "assistant",
        "user",
    )
    assert '"episode_id":"dev001","trace":"A reviewed development game."' in example_turn.content
    assert json.loads(example_answer.content) == EXAMPLE.answer
    assert records(tmp_path)[0].examples_sha256 is not None


@pytest.mark.unit
@pytest.mark.parametrize("taken", ["by id", "by text"])
def test_an_example_taken_from_an_episode_under_diagnosis_is_refused(tmp_path: Path, taken: str) -> None:
    source = EPISODES[1]
    example = (
        Example(source.episode_id, "other text", EXAMPLE.answer)
        if taken == "by id"
        else Example("dev009", source.text, EXAMPLE.answer)
    )
    chat = FakeChatModel([answer(), answer()])

    with pytest.raises(ContractError, match="examples taken from episodes under diagnosis"):
        make_run(chat, "read+fewshot", examples=(example,)).run(EPISODES, tmp_path)
    assert chat.conversations == []


@pytest.mark.unit
def test_an_example_whose_answer_the_schema_refuses_is_refused() -> None:
    bad = Example("dev002", "text", {"cause": "chance", "confidence": 0.5, "explanation": "luck"})
    with pytest.raises(ContractError, match="dev002"):
        make_run(FakeChatModel([]), "read+fewshot", examples=(bad,))


@pytest.mark.unit
def test_a_probe_fewshot_example_without_probe_results_is_refused() -> None:
    bare = Example("dev003", "A reviewed game with no probes.", EXAMPLE.answer)

    with pytest.raises(ContractError, match=r"probe results for every example, missing: \['dev003'\]"):
        make_run(FakeChatModel([]), "probe+fewshot", examples=(EXAMPLE, bare))
    # In read+fewshot no example's probe results are shown, so one without them is fine.
    make_run(FakeChatModel([]), "read+fewshot", examples=(bare,))


@pytest.mark.unit
def test_a_request_with_a_forbidden_term_is_refused_before_any_call(tmp_path: Path) -> None:
    leaky = Episode("ab003", "The INJECTED controller swapped the turn.")
    chat = FakeChatModel([answer(), answer(), answer()])

    with pytest.raises(ContractError, match=r"ab003 \(inject\)"):
        make_run(chat, forbidden_terms=("inject", "fault")).run([*EPISODES, leaky], tmp_path / "out")
    assert chat.conversations == []
    assert not (tmp_path / "out").exists()


@pytest.mark.unit
def test_the_token_cap_stops_the_run_and_the_summary_says_so(tmp_path: Path) -> None:
    chat = FakeChatModel([answer(), answer()])

    result = make_run(chat, max_total_tokens=10).run(EPISODES, tmp_path)

    assert (result["status"], result["diagnosed"], len(chat.conversations)) == ("token_cap", 1, 1)
    assert summary(tmp_path)["status"] == "token_cap"


@pytest.mark.unit
def test_the_dollar_cap_stops_the_run_and_the_summary_says_so(tmp_path: Path) -> None:
    chat = FakeChatModel([answer(), answer()], cost_per_call=0.03)

    result = make_run(chat, max_usd=0.02).run(EPISODES, tmp_path)

    assert (result["status"], result["diagnosed"]) == ("dollar_cap", 1)
    assert result["cost_usd"] == pytest.approx(0.03)


@pytest.mark.unit
def test_a_dollar_cap_refuses_a_chat_model_without_prices() -> None:
    with pytest.raises(ContractError, match="carry a price"):
        make_run(FakeChatModel([answer()]), max_usd=1.0)


@pytest.mark.unit
def test_a_failed_call_stops_the_run_and_leaves_the_episode_for_a_rerun(tmp_path: Path) -> None:
    result = make_run(FakeChatModel([answer()])).run(EPISODES, tmp_path)

    assert (result["status"], result["diagnosed"]) == ("chat_error", 1)
    assert "no scripted replies left" in str(result["error"])
    assert [record.episode_id for record in records(tmp_path)] == ["ab001"]


@pytest.mark.unit
def test_the_replies_before_a_failed_call_count_toward_the_caps_in_every_rerun(tmp_path: Path) -> None:
    # The first reply is malformed, and the retry's call fails: one reply was paid for and nothing was recorded.
    first = make_run(FakeChatModel(["not json"], cost_per_call=0.25), max_usd=1.0).run(EPISODES[:1], tmp_path)

    assert (first["status"], first["diagnosed"], first["attempts"], first["cost_usd"]) == ("chat_error", 0, 1, 0.25)
    assert first["unrecorded"] == {
        "input_tokens": first["input_tokens"],
        "output_tokens": first["output_tokens"],
        "cost_usd": 0.25,
        "attempts": 1,
    }
    assert first["input_tokens"] > 0 and not (tmp_path / DIAGNOSES_FILE).read_text(encoding="utf-8")

    capped = FakeChatModel([answer()], cost_per_call=0.25)
    assert make_run(capped, max_usd=0.2).run(EPISODES[:1], tmp_path)["status"] == "dollar_cap"
    assert capped.conversations == []

    rerun = make_run(FakeChatModel([answer()], cost_per_call=0.25), max_usd=1.0).run(EPISODES[:1], tmp_path)

    [record] = records(tmp_path)
    assert (rerun["status"], rerun["attempts"], rerun["unrecorded"]) == ("complete", 2, first["unrecorded"])
    assert rerun["cost_usd"] == pytest.approx(0.5)
    assert rerun["input_tokens"] == first["input_tokens"] + record.input_tokens


@pytest.mark.unit
def test_a_rerun_refuses_a_summary_written_another_way(tmp_path: Path) -> None:
    make_run(FakeChatModel(["not json"])).run(EPISODES[:1], tmp_path)

    with pytest.raises(ContractError, match="written by a run with another mode"):
        make_run(FakeChatModel([]), temperature=0.7).run(EPISODES[:1], tmp_path)


@pytest.mark.unit
def test_a_rerun_makes_no_call_for_an_episode_already_diagnosed(tmp_path: Path) -> None:
    make_run(FakeChatModel([answer()]), max_total_tokens=10).run(EPISODES, tmp_path)
    chat = FakeChatModel([answer("controller")])

    result = make_run(chat, max_total_tokens=10_000).run(EPISODES, tmp_path)

    assert len(chat.conversations) == 1
    assert "ab002" in chat.conversations[0][-1].content
    assert [record.episode_id for record in records(tmp_path)] == ["ab001", "ab002"]
    assert (result["status"], result["diagnosed"]) == ("complete", 2)

    again = FakeChatModel([])
    assert make_run(again, max_total_tokens=10_000).run(EPISODES, tmp_path)["status"] == "complete"
    assert again.conversations == []


@pytest.mark.unit
@pytest.mark.parametrize("change", ["prompt", "mode", "model", "text"])
def test_a_rerun_refuses_records_made_another_way(tmp_path: Path, change: str) -> None:
    make_run(FakeChatModel([answer(), answer()])).run(EPISODES, tmp_path)
    episodes = EPISODES
    run = make_run(FakeChatModel([]))
    if change == "prompt":
        run = make_run(FakeChatModel([]), prompt=PROMPT + " Be brief.")
    elif change == "mode":
        run = make_run(FakeChatModel([]), "probe")
    elif change == "model":
        run = make_run(FakeChatModel([]), temperature=0.7)
    else:
        episodes = (Episode("ab001", "A different rendering."), EPISODES[1])

    with pytest.raises(ContractError, match="was made"):
        run.run(episodes, tmp_path)


@pytest.mark.unit
def test_every_replys_tokens_and_dollars_add_up_to_the_summary(tmp_path: Path) -> None:
    chat = FakeChatModel(["bad", answer(), answer()], cost_per_call=0.0125)

    result = make_run(chat).run(EPISODES, tmp_path)

    replies = [
        ChatReply(
            text,
            sum(len(m.content.split()) for m in conversation),
            len(text.split()),
            0.0125,
        )
        for conversation, text in zip(chat.conversations, ["bad", answer(), answer()], strict=True)
    ]
    assert result["attempts"] == len(replies) == 3
    assert result["input_tokens"] == sum(reply.input_tokens for reply in replies)
    assert result["output_tokens"] == sum(reply.output_tokens for reply in replies)
    assert result["cost_usd"] == pytest.approx(sum(reply.cost_usd or 0.0 for reply in replies))
    assert result["input_tokens"] == sum(record.input_tokens for record in records(tmp_path))


@pytest.mark.unit
def test_decisions_an_answer_points_at_are_kept_when_the_schema_allows_them(tmp_path: Path) -> None:
    reply = json.dumps(
        {
            "cause": "weights",
            "confidence": 0.8,
            "explanation": "chose the wrong turn",
            "decisions": [{"step": 3, "question": "motion"}],
        }
    )

    make_run(FakeChatModel([reply]), schema=DECISIONS_SCHEMA).run(EPISODES[:1], tmp_path)

    [record] = records(tmp_path)
    assert record.diagnosis.decisions == (DiagnosedDecision(3, "motion"),)  # type: ignore[union-attr]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("schema", "message"),
    [
        ({**json.loads(SCHEMA_TEXT), "anyOf": []}, "keywords this runner does not check"),
        ({**json.loads(SCHEMA_TEXT), "additionalProperties": True}, "additionalProperties false"),
        ({**json.loads(SCHEMA_TEXT), "required": ["cause"]}, "must require"),
        (
            {
                **json.loads(SCHEMA_TEXT),
                "properties": {**json.loads(SCHEMA_TEXT)["properties"], "cause": {"enum": ["harness", "chance"]}},
            },
            "one of exactly",
        ),
        (
            {**json.loads(SCHEMA_TEXT), "properties": {**json.loads(SCHEMA_TEXT)["properties"], "window": {}}},
            "only the properties",
        ),
    ],
)
def test_a_schema_the_runner_cannot_check_or_record_is_refused(schema: dict[str, object], message: str) -> None:
    with pytest.raises(ContractError, match=message):
        AnswerSchema(json.dumps(schema))


@pytest.mark.unit
def test_probe_modes_need_probe_results_for_every_episode(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="missing: \\['ab009'\\]"):
        make_run(FakeChatModel([]), "probe").run([EPISODES[0], Episode("ab009", "text")], tmp_path)


# ---------------------------------------------------------------------------------------------------- the CLI

CLI = "scripts/system2/diagnose.py"
KEY_ENV = "HONING_TEST_DIAGNOSIS_KEY"
KEY = "sk-diagnosis-test-5e1d0c9b8a7f"


def write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    inputs, probes = tmp_path / "read-inputs.jsonl", tmp_path / "probe-inputs.jsonl"
    inputs.write_text("".join(json.dumps({"episode_id": e.episode_id, "text": e.text}) + "\n" for e in EPISODES))
    probes.write_text("".join(json.dumps({"episode_id": e.episode_id, "text": e.probes}) + "\n" for e in EPISODES))
    return inputs, probes


def cli_args(inputs: Path, out: Path, mode: str, *extra: str) -> list[str]:
    return [
        *("--inputs", str(inputs), "--mode", mode, "--out", str(out)),
        *("--prompt", str(EXP0 / "diagnosis_prompt.txt"), "--schema", str(EXP0 / "diagnosis_schema.json")),
        *extra,
    ]


@pytest.mark.functional
@pytest.mark.parametrize("mode", ["read", "probe"])
def test_the_cli_diagnoses_jsonl_inputs_with_a_scripted_model(tmp_path: Path, mode: str) -> None:
    inputs, probes = write_inputs(tmp_path)
    factory = ("--chat-factory", "tests.fakes.harness:diagnosis_chat")
    chat_args = ("--chat-args", json.dumps({"expect_probes": mode == "probe", "cause": "controller"}))
    probe_args = ("--probes", str(probes)) if mode == "probe" else ()

    code = load_script(CLI).main(cli_args(inputs, tmp_path / "out", mode, *factory, *chat_args, *probe_args))

    assert code == 0
    assert [record.cause for record in records(tmp_path / "out")] == ["controller", "controller"]


@pytest.mark.functional
def test_the_cli_refuses_probes_in_a_read_mode(tmp_path: Path) -> None:
    inputs, probes = write_inputs(tmp_path)
    with pytest.raises(SystemExit):
        load_script(CLI).main(cli_args(inputs, tmp_path / "out", "read", "--model", "x", "--probes", str(probes)))


class DiagnosisStub(BaseHTTPRequestHandler):
    """An OpenAI-compatible endpoint that answers every request with one valid diagnosis."""

    def log_message(self, *_: object) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        payload = {
            "id": "chatcmpl-stub",
            "object": "chat.completion",
            "created": 1,
            "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer()}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 9, "total_tokens": 49},
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    pytest.importorskip("litellm", reason="the chat client needs the 'litellm' extra")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv(KEY_ENV, KEY)
    server = ThreadingHTTPServer(("127.0.0.1", 0), DiagnosisStub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.functional
def test_no_api_key_is_written_under_the_output_directory(tmp_path: Path, stub: str) -> None:
    inputs, _ = write_inputs(tmp_path)
    out = tmp_path / "out"
    model = ("--model", "openai/stub-model", "--api-base", stub, "--api-key-env", KEY_ENV)

    assert load_script(CLI).main(cli_args(inputs, out, "read", *model)) == 0

    saved = records(out)
    assert [record.cause for record in saved] == ["weights", "weights"]
    assert saved[0].model["api_key_env"] == KEY_ENV
    files = [path for path in out.rglob("*") if path.is_file()]
    assert {path.name for path in files} == {DIAGNOSES_FILE, SUMMARY_FILE}
    assert not [path for path in files if KEY in path.read_text(encoding="utf-8")]
