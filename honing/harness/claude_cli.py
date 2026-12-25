"""A :class:`honing.core.ChatModel` that runs the ``claude`` CLI headless, one session per call.

This is for an experiment whose reflection or diagnosis calls go through a
person's own Claude Code login rather than an API key, as Griddly's Exp 1
does (#289). The CLI runs where that person is logged in, so no key is put
on a shared machine.

Each call is one ``claude -p`` session with no tools, no setting sources, no
slash commands, no MCP servers and no saved session, in an empty temporary
directory. A first message with the ``system`` role replaces Claude Code's
system prompt. It goes on the command line (``--system-prompt``), so a Windows
CLI started from WSL reads it with no path the two systems share, and it may
hold at most :data:`MAX_SYSTEM_PROMPT_CHARS` characters. That fits in one
argument on Linux and in a whole command line on Windows. The rest of the
conversation goes to the CLI's standard input. A single user turn goes as it is. Several turns go
as a transcript: each turn in a ``<turn role="...">`` element, in order, ending
with the user turn the reply answers. The CLI takes no assistant turns of its
own, so a few-shot example reaches the model as text in that transcript, not
as an earlier reply of its own.

The CLI chooses its own sampling and output length, so ``temperature`` and
``max_tokens`` are checked but not applied, and :meth:`settings` says so. A
reply's input tokens count all of its input, cached or not. Its price is the
CLI's own ``total_cost_usd``.

A session fails when it exits nonzero, marks its result as an error, prints
something other than the CLI's JSON result, or runs past ``timeout_seconds``,
when it is killed. A failed session is retried, up to ``max_attempts``
sessions in all. Retry ``n`` waits ``retry_backoff_seconds`` times
``2 ** (n - 1)``. The last failure is raised as
:class:`~honing.harness.models.ChatModelError`, whose message holds no prompt
or reply text.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from honing.core import ChatMessage, ChatReply, ContractError, require
from honing.harness.models import ChatModelError

#: The longest system prompt a session takes. One Linux argument holds 128 KiB,
#: and a whole Windows command line 32,767 characters.
MAX_SYSTEM_PROMPT_CHARS = 30_000
TRANSCRIPT_INTRO = (
    "The conversation so far follows, one turn per element, in order. Reply as the assistant to the last user turn."
)


def split_conversation(messages: Sequence[ChatMessage]) -> tuple[str | None, str]:
    """The system prompt (``None`` without one) and the text the CLI reads as its prompt.

    Only the first message may be a system message, and the last must be a
    user message.
    """
    require(bool(messages), "a conversation needs at least one message")
    system = messages[0].content if messages[0].role == "system" else None
    turns = list(messages[1:] if system is not None else messages)
    require(bool(turns), "a conversation needs a user message after its system message")
    if any(turn.role == "system" for turn in turns):
        raise ContractError("only the first message of a conversation may be a system message")
    require(turns[-1].role == "user", "a conversation must end with a user message")
    require(
        system is None or len(system) <= MAX_SYSTEM_PROMPT_CHARS,
        f"a system prompt goes on the command line and may hold at most {MAX_SYSTEM_PROMPT_CHARS} characters",
    )
    if len(turns) == 1:
        return system, turns[0].content
    body = "\n\n".join(f'<turn role="{turn.role}">\n{turn.content}\n</turn>' for turn in turns)
    return system, f"{TRANSCRIPT_INTRO}\n\n{body}"


def parse_result(stdout: str) -> ChatReply | None:
    """The reply in the CLI's ``--output-format json`` result, or ``None`` for a failed or malformed one."""
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(result, dict) or result.get("type") != "result" or result.get("is_error"):
        return None
    text, usage, cost = result.get("result"), result.get("usage"), result.get("total_cost_usd")
    if not isinstance(text, str) or not isinstance(usage, dict):
        return None
    counts = [usage.get(key, 0) for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")]
    output = usage.get("output_tokens", 0)
    if not all(_count(value) for value in (*counts, output)):
        return None
    cost_usd: float | None = None
    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and math.isfinite(cost) and cost >= 0:
        cost_usd = float(cost)
    return ChatReply(text=text, input_tokens=sum(counts), output_tokens=output, cost_usd=cost_usd)


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


@dataclass(frozen=True)
class ClaudeCliChatModel:
    """Runs ``executable`` (``claude`` by default) once per call and returns its reply, tokens and price.

    ``executable`` is the command that starts the CLI, as a list, so it can
    name an interpreter and a script, or a Windows CLI reached from WSL.
    ``environment`` is added to this process's environment for the CLI, for
    example ``CLAUDE_CONFIG_DIR`` for a CLI whose login is not in the default
    place. A Windows CLI started from WSL sees only the variables that
    ``WSLENV`` names, so give ``WSLENV`` here too. The model gets no tools, so
    it cannot read that environment.
    ``effort`` is the CLI's ``--effort``, if any.
    """

    model: str
    executable: Sequence[str] = ("claude",)
    environment: Mapping[str, str] | None = None
    effort: str | None = None
    timeout_seconds: float = 600.0
    max_attempts: int = 2
    retry_backoff_seconds: float = 5.0
    sleep: Callable[[float], None] = field(default=time.sleep, repr=False, compare=False)
    run: Callable[..., subprocess.CompletedProcess[str]] = field(default=subprocess.run, repr=False, compare=False)

    def __post_init__(self) -> None:
        require(bool(self.model), "model must name a model the CLI runs, by alias or full name")
        require(
            bool(self.executable) and all(isinstance(part, str) and part for part in self.executable),
            "executable must be a nonempty list of nonempty strings",
        )
        require(
            math.isfinite(self.timeout_seconds) and self.timeout_seconds > 0,
            f"timeout_seconds must be > 0, got {self.timeout_seconds}",
        )
        require(self.max_attempts >= 1, f"max_attempts must be >= 1, got {self.max_attempts}")
        require(
            math.isfinite(self.retry_backoff_seconds) and self.retry_backoff_seconds >= 0,
            f"retry_backoff_seconds must be >= 0, got {self.retry_backoff_seconds}",
        )

    def settings(self) -> Mapping[str, object]:
        """The client's configuration as JSON-native values, for a method to record."""
        return {
            "client": "claude-cli",
            "model": self.model,
            "effort": self.effort,
            "timeout_seconds": self.timeout_seconds,
            "max_attempts": self.max_attempts,
            "temperature": "not applied: the CLI sets its own sampling",
            "max_tokens": "not applied: the CLI sets its own output length",
        }

    def prices_replies(self) -> bool:
        """The CLI reports each session's price."""
        return True

    def command(self, system_prompt: str | None) -> list[str]:
        """The CLI's arguments for one session; the prompt goes to its standard input."""
        command = [*self.executable, "-p", "--output-format", "json", "--model", self.model]
        command += ["--setting-sources", "", "--tools", "", "--disable-slash-commands", "--strict-mcp-config"]
        command.append("--no-session-persistence")
        if system_prompt is not None:
            command += ["--system-prompt", system_prompt]
        if self.effort:
            command += ["--effort", self.effort]
        return command

    def complete(self, messages: Sequence[ChatMessage], *, max_tokens: int, temperature: float) -> ChatReply:
        require(max_tokens >= 1, f"max_tokens must be >= 1, got {max_tokens}")
        require(math.isfinite(temperature) and temperature >= 0, f"temperature must be >= 0, got {temperature}")
        system, prompt = split_conversation(messages)
        environment = {**os.environ, **(self.environment or {})}
        command = self.command(system)
        with tempfile.TemporaryDirectory(prefix="honing-claude-cli-") as directory:
            failure = "no attempt"
            for attempt in range(1, self.max_attempts + 1):
                if attempt > 1:
                    self.sleep(self.retry_backoff_seconds * 2 ** (attempt - 2))
                reply, failure = self._attempt(command, prompt, environment, directory, attempt)
                if reply is not None:
                    return reply
        raise ChatModelError(self.model, failure, None, self.max_attempts)

    def _attempt(
        self, command: list[str], prompt: str, environment: dict[str, str], directory: str, attempt: int
    ) -> tuple[ChatReply | None, str]:
        try:
            done: Any = self.run(
                command,
                input=prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=environment,
                cwd=directory,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return None, "Timeout"
        except OSError as error:
            # A CLI that cannot start will not start on a retry either.
            hint = f"could not start {self.executable[0]!r}"
            raise ChatModelError(self.model, type(error).__name__, None, attempt, hint) from None
        reply = parse_result(done.stdout or "")
        if done.returncode == 0 and reply is not None:
            return reply, ""
        return None, "ErrorResult" if done.returncode == 0 else f"Exit{done.returncode}"


def chat_model(
    context: object,
    model: str,
    executable: Sequence[str] = ("claude",),
    environment: Mapping[str, str] | None = None,
    effort: str | None = None,
    timeout_seconds: float = 600.0,
    max_attempts: int = 2,
) -> ClaudeCliChatModel:
    """The client a config's ``chat`` entry names, for the component loader.

    Environment variables in ``executable`` and in the values of ``environment`` are expanded, so a config can
    name the CLI and its login through ``$VARIABLE`` instead of one machine's paths.
    """
    return ClaudeCliChatModel(
        model=model,
        executable=tuple(os.path.expandvars(part) for part in executable),
        environment={name: os.path.expandvars(value) for name, value in (environment or {}).items()} or None,
        effort=effort,
        timeout_seconds=timeout_seconds,
        max_attempts=max_attempts,
    )
