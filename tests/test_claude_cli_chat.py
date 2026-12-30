"""The Claude CLI chat model: the conversation it sends, the reply it reads, and how it fails."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from honing.core import ChatMessage, ChatModel, ContractError
from honing.harness.claude_cli import (
    MAX_SYSTEM_PROMPT_CHARS,
    TRANSCRIPT_INTRO,
    ClaudeCliChatModel,
    parse_result,
    split_conversation,
)
from honing.harness.models import ChatModelError


def _result(text: str = "OK", **fields: Any) -> str:
    usage = {"input_tokens": 3, "cache_creation_input_tokens": 700, "cache_read_input_tokens": 50, "output_tokens": 4}
    return json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": text,
            "usage": usage,
            "total_cost_usd": 0.02,
            **fields,
        }
    )


class Sessions:
    """A stand-in for ``subprocess.run`` that answers with scripted sessions and keeps what it was given."""

    def __init__(self, *outcomes: Any) -> None:
        self.outcomes, self.calls = list(outcomes), []

    def __call__(self, command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        system = None
        if "--system-prompt" in command:
            system = command[command.index("--system-prompt") + 1]
        self.calls.append({"command": command, "system": system, **options})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        code, stdout = outcome
        return subprocess.CompletedProcess(command, code, stdout, "")


def _model(sessions: Sessions, **options: Any) -> ClaudeCliChatModel:
    return ClaudeCliChatModel("claude-opus-5-5", run=sessions, sleep=lambda seconds: None, **options)


@pytest.mark.unit
def test_a_single_user_turn_is_the_prompt_as_it_is() -> None:
    assert split_conversation([ChatMessage("user", "Reflect.")]) == (None, "Reflect.")
    assert split_conversation([ChatMessage("system", "Schema."), ChatMessage("user", "Diagnose.")]) == (
        "Schema.",
        "Diagnose.",
    )


@pytest.mark.unit
def test_several_turns_become_a_transcript_ending_with_the_last_user_turn() -> None:
    system, prompt = split_conversation(
        [
            ChatMessage("system", "Schema."),
            ChatMessage("user", "Example episode."),
            ChatMessage("assistant", '{"cause": "weights"}'),
            ChatMessage("user", "This episode."),
        ]
    )

    assert system == "Schema."
    assert prompt == (
        f"{TRANSCRIPT_INTRO}\n\n"
        '<turn role="user">\nExample episode.\n</turn>\n\n'
        '<turn role="assistant">\n{"cause": "weights"}\n</turn>\n\n'
        '<turn role="user">\nThis episode.\n</turn>'
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "messages",
    [
        [],
        [ChatMessage("system", "Schema.")],
        [ChatMessage("user", "One."), ChatMessage("system", "Late."), ChatMessage("user", "Two.")],
        [ChatMessage("user", "One."), ChatMessage("assistant", "Last.")],
    ],
)
def test_a_conversation_the_cli_cannot_take_is_refused(messages: list[ChatMessage]) -> None:
    with pytest.raises(ContractError):
        split_conversation(messages)


@pytest.mark.unit
def test_a_system_prompt_too_long_for_the_command_line_is_refused_before_any_session() -> None:
    sessions = Sessions()
    longest = "x" * MAX_SYSTEM_PROMPT_CHARS

    assert split_conversation([ChatMessage("system", longest), ChatMessage("user", "Hi.")])[0] == longest
    with pytest.raises(ContractError, match="command line"):
        _model(sessions).complete(
            [ChatMessage("system", longest + "x"), ChatMessage("user", "Hi.")], max_tokens=10, temperature=0
        )
    assert sessions.calls == []


@pytest.mark.unit
def test_a_result_counts_all_input_tokens_and_keeps_the_cli_price() -> None:
    reply = parse_result(_result("Hello"))

    assert reply is not None
    assert (reply.text, reply.input_tokens, reply.output_tokens, reply.cost_usd) == ("Hello", 753, 4, 0.02)
    assert parse_result(_result(total_cost_usd=None)).cost_usd is None  # type: ignore[union-attr]


@pytest.mark.unit
@pytest.mark.parametrize(
    "stdout",
    [
        "not json",
        "[]",
        _result(is_error=True),
        _result(type="system"),
        _result(result=None),
        _result(usage={"output_tokens": -1}),
        _result(usage="none"),
    ],
)
def test_a_failed_or_malformed_result_is_no_reply(stdout: str) -> None:
    assert parse_result(stdout) is None


@pytest.mark.unit
def test_a_session_has_no_tools_settings_or_saved_session_and_reads_the_prompt_from_stdin() -> None:
    sessions = Sessions((0, _result("Fine")))
    model = _model(sessions, effort="high", environment={"CLAUDE_CONFIG_DIR": "/config"})

    assert isinstance(model, ChatModel)
    reply = model.complete(
        [ChatMessage("system", "Be brief."), ChatMessage("user", "Hi.")], max_tokens=10, temperature=1
    )

    assert reply.text == "Fine"
    (call,) = sessions.calls
    command = call["command"]
    assert command[:7] == [
        "claude",
        "-p",
        "--output-format",
        "json",
        "--model",
        "claude-opus-5-5",
        "--setting-sources",
    ]
    assert command[command.index("--setting-sources") + 1] == ""
    assert command[command.index("--tools") + 1] == ""
    assert {"--disable-slash-commands", "--strict-mcp-config", "--no-session-persistence"} <= set(command)
    assert command[command.index("--effort") + 1] == "high"
    assert call["system"] == "Be brief."
    assert call["input"] == "Hi."
    assert call["env"]["CLAUDE_CONFIG_DIR"] == "/config"
    assert call["timeout"] == 600.0
    assert not Path(call["cwd"]).exists()  # the session ran in an empty directory, removed after it
    assert "--system-prompt" not in model.command(None)


@pytest.mark.unit
def test_a_failed_session_is_retried_and_the_last_failure_names_no_text() -> None:
    sessions = Sessions((1, ""), (0, _result(is_error=True)), subprocess.TimeoutExpired("claude", 1))
    model = _model(sessions, max_attempts=3)

    with pytest.raises(ChatModelError) as raised:
        model.complete([ChatMessage("user", "secret prompt")], max_tokens=10, temperature=0)

    assert len(sessions.calls) == 3
    assert raised.value.error_type == "Timeout"
    assert raised.value.attempts == 3
    assert "secret prompt" not in str(raised.value)
    assert (
        _model(Sessions((2, ""), (0, _result("Back"))))
        .complete([ChatMessage("user", "Hi.")], max_tokens=10, temperature=0)
        .text
        == "Back"
    )


@pytest.mark.unit
def test_a_cli_that_cannot_start_is_not_retried() -> None:
    sessions = Sessions(FileNotFoundError("claude"), (0, _result()))

    with pytest.raises(ChatModelError) as raised:
        _model(sessions).complete([ChatMessage("user", "Hi.")], max_tokens=10, temperature=0)

    assert len(sessions.calls) == 1
    assert raised.value.error_type == "FileNotFoundError"


@pytest.mark.unit
def test_settings_say_sampling_is_left_to_the_cli_and_bad_settings_are_refused() -> None:
    settings = ClaudeCliChatModel("opus").settings()

    assert settings["client"] == "claude-cli"
    assert ClaudeCliChatModel("opus").prices_replies()
    assert "not applied" in str(settings["temperature"]) and "not applied" in str(settings["max_tokens"])
    for options in ({"executable": ()}, {"executable": ("",)}, {"timeout_seconds": 0}, {"max_attempts": 0}):
        with pytest.raises(ContractError):
            ClaudeCliChatModel("opus", **options)  # type: ignore[arg-type]
    with pytest.raises(ContractError):
        ClaudeCliChatModel("opus").complete([ChatMessage("user", "Hi.")], max_tokens=0, temperature=0)


FAKE_CLAUDE = """
import json, os, sys
from pathlib import Path
record = Path(os.environ["FAKE_CLAUDE_RECORD"])
count = record.with_suffix(".count")
calls = int(count.read_text()) + 1 if count.exists() else 1
count.write_text(str(calls))
args = sys.argv[1:]
system = args[args.index("--system-prompt") + 1] if "--system-prompt" in args else None
record.write_text(json.dumps({"argv": args, "stdin": sys.stdin.read(), "system": system, "cwd": os.getcwd(),
                              "extra": os.environ.get("FAKE_CLAUDE_EXTRA")}))
if calls <= int(os.environ.get("FAKE_CLAUDE_FAILURES", "0")):
    sys.exit(1)
usage = {"input_tokens": 2, "cache_creation_input_tokens": 10, "cache_read_input_tokens": 0, "output_tokens": 5}
print(json.dumps({"type": "result", "is_error": False, "result": "reply " + str(calls), "usage": usage,
                  "total_cost_usd": 0.001}))
"""


@pytest.mark.functional
def test_the_cli_process_gets_the_prompt_on_stdin_and_a_retry_after_a_failed_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE_CLAUDE)
    record = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_CLAUDE_RECORD", str(record))
    monkeypatch.setenv("FAKE_CLAUDE_FAILURES", "1")
    model = ClaudeCliChatModel(
        "claude-opus-5-5",
        executable=(sys.executable, str(script)),
        environment={"FAKE_CLAUDE_EXTRA": "given"},
        retry_backoff_seconds=0,
    )

    reply = model.complete(
        [
            ChatMessage("system", "Schema."),
            ChatMessage("user", "Example."),
            ChatMessage("assistant", "{}"),
            ChatMessage("user", "Episode."),
        ],
        max_tokens=100,
        temperature=0.0,
    )

    assert (reply.text, reply.input_tokens, reply.output_tokens, reply.cost_usd) == ("reply 2", 12, 5, 0.001)
    seen = json.loads(record.read_text())
    assert seen["system"] == "Schema."
    assert seen["stdin"].startswith(TRANSCRIPT_INTRO) and seen["stdin"].endswith(
        '<turn role="user">\nEpisode.\n</turn>'
    )
    assert seen["extra"] == "given"
    assert seen["argv"][:5] == ["-p", "--output-format", "json", "--model", "claude-opus-5-5"]
    assert not Path(seen["cwd"]).exists()


@pytest.mark.unit
def test_the_component_factory_expands_variables_and_the_loader_meters_the_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from honing.campaign.cost import MeteredChatModel
    from honing.e2e.components import PipelineContext, build_component
    from honing.harness.claude_cli import chat_model

    monkeypatch.setenv("EXP_CLAUDE", "/opt/claude/bin/claude")
    monkeypatch.setenv("EXP_LOGIN", "/home/someone/.claude")
    entry = {
        "factory": "honing.harness.claude_cli:chat_model",
        "args": {
            "model": "claude-opus-5-5",
            "executable": ["$EXP_CLAUDE"],
            "environment": {"CLAUDE_CONFIG_DIR": "$EXP_LOGIN"},
            "effort": "high",
            "timeout_seconds": 300,
        },
    }

    built = build_component(entry, PipelineContext(tmp_path, tmp_path / "work"), "chat", ChatModel)

    assert isinstance(built, MeteredChatModel)
    client = chat_model(object(), **entry["args"])  # type: ignore[arg-type]
    assert client.executable == ("/opt/claude/bin/claude",)
    assert client.environment == {"CLAUDE_CONFIG_DIR": "/home/someone/.claude"}
    assert (client.model, client.effort, client.timeout_seconds, client.max_attempts) == (
        "claude-opus-5-5",
        "high",
        300,
        2,
    )
    assert chat_model(object(), "claude-opus-5-5").environment is None
