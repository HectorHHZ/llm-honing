"""Claude Code as a proposer agent: the ``claude`` CLI run headless, as upstream Meta-Harness runs it.

The command follows upstream's ``claude_wrapper.build_command``
(``reference_examples/terminal_bench_2/claude_wrapper.py``): the user's
settings, slash commands, MCP servers, and plugins are all shut out, and the
method's skill is appended to the system prompt rather than installed.

Deliberate differences from upstream:

- Upstream skips every permission check (``--dangerously-skip-permissions``).
  Here the proposer's tools are approved by name with ``--allowedTools``
  instead, so permission rules still apply, and ``settings`` (a file passed
  with ``--settings``) can deny paths outside the archive and turn on Claude
  Code's Bash sandbox. Without such settings the agent can read any file the
  user can, including other runs' ground truth.
- The CLI gets a minimal environment, not Honing's: cloud and tracking
  credentials stay out of reach of the agent's Bash.
- The CLI runs in its own process group, so a timeout also kills the
  commands and subagents it started.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from honing.core import ContractError, require
from honing.harness.diagnosis import AgentSession

#: Upstream's ``PROPOSER_ALLOWED_TOOLS``.
DEFAULT_TOOLS = ("Read", "Glob", "Grep", "Agent", "Write", "Edit", "Bash")
#: The exit code a timed-out session reports, as upstream's ``run_cmd`` does.
TIMEOUT_EXIT_CODE = 124
#: What a diagnosing agent's Bash may read besides its working directory: what a shell and its tools need on
#: macOS and Linux. ``/var/select`` is where macOS's ``/usr/bin`` shims find the developer tools.
SYSTEM_READ = (
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/etc",
    "/private/etc",
    "/var/select",
    "/private/var/select",
    "/System",
    "/Library",
    "/dev",
    "/opt/homebrew",
    "/proc",
    "/sys",
)
#: A diagnosing agent's built-in tools, and the MCP tools of its ``diagnosis`` server.
DIAGNOSIS_TOOLS = ("Read", "Glob", "Grep", "Bash")
DIAGNOSIS_MCP_TOOLS = ("mcp__diagnosis__submit_answer", "mcp__diagnosis__probe")

# What the CLI inherits from Honing's environment: enough to run and to find its own login. Everything else,
# such as AWS_* or WANDB_API_KEY, stays out of reach of the agent's Bash.
_INHERITED = frozenset({"PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TMPDIR", "TERM"})
_INHERITED_PREFIXES = ("LC_", "ANTHROPIC_", "CLAUDE_CODE_")


class ClaudeCodeProposer:
    """Runs ``claude -p`` in the working directory and logs its stream-json events under ``log_dir``.

    Each session writes ``session-<k>.jsonl`` (stdout) and ``session-<k>.stderr``,
    ``<k>`` the next unused index.

    Args:
        model: The model the CLI runs, by alias or full name.
        log_dir: Where sessions are logged.
        tools: The tools the agent may use, each approved by name.
        effort: The CLI's ``--effort``, if any.
        timeout_seconds: A session still running after this is killed with
            every process it started, and reports exit code 124.
        settings: A settings file passed with ``--settings``.
        base_url: An Anthropic-compatible API root to call instead of
            Anthropic's, such as an engine Honing serves; it becomes the CLI's
            ``ANTHROPIC_BASE_URL``.
        inherit_environment: Names of further variables the CLI takes from
            Honing's environment, such as ``HTTPS_PROXY``. The CLI otherwise
            sees only ``PATH``, ``HOME``, ``USER``, ``LOGNAME``, ``SHELL``,
            ``LANG``, ``TMPDIR``, ``TERM``, ``LC_*``, ``ANTHROPIC_*`` and
            ``CLAUDE_CODE_*``.
        skill: The name the instructions are appended under.
        mcp_config: An MCP configuration file passed with ``--mcp-config``;
            without it the session has no MCP server.
        mcp_tools: The MCP tools the agent may use, each approved by name,
            such as ``mcp__diagnosis__submit_answer``.
        max_budget_usd: The CLI's ``--max-budget-usd``: the session stops once
            its calls cost this much.
        environment: Variables set for the CLI whatever Honing's environment
            holds, such as a session's own ``TMPDIR``.

    ``last_session`` is the stream-json log of the latest session, or ``None``
    before the first.
    """

    def __init__(
        self,
        model: str,
        log_dir: Path,
        *,
        tools: Sequence[str] = DEFAULT_TOOLS,
        effort: str | None = None,
        timeout_seconds: float | None = None,
        settings: Path | None = None,
        base_url: str | None = None,
        inherit_environment: Iterable[str] = (),
        skill: str = "meta-harness",
        mcp_config: Path | None = None,
        mcp_tools: Sequence[str] = (),
        max_budget_usd: float | None = None,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        require(max_budget_usd is None or max_budget_usd > 0, f"max_budget_usd must be > 0, got {max_budget_usd}")
        self.model = model
        self.log_dir = log_dir
        self.tools = tuple(tools)
        self.effort = effort
        self.timeout_seconds = timeout_seconds
        self.settings = settings
        self.base_url = base_url
        self.inherit = frozenset(inherit_environment)
        self.skill = skill
        self.mcp_config = mcp_config
        self.mcp_tools = tuple(mcp_tools)
        self.max_budget_usd = max_budget_usd
        self.fixed_environment = dict(environment or {})
        self.last_session: Path | None = None
        for name in self.inherit:
            require(bool(name) and "=" not in name, f"inherit_environment names variables, got {name!r}")

    def command(self, prompt: str, instructions: str, plugin_dir: Path) -> list[str]:
        command = [
            "claude",
            "-p",
            prompt,
            "--output-format",
            "stream-json",
            "--verbose",
            "--model",
            self.model,
            "--setting-sources",
            "",
        ]
        if self.tools:
            command.extend(["--tools", ",".join(self.tools)])
        if self.tools or self.mcp_tools:
            command.extend(["--allowedTools", *self.tools, *self.mcp_tools])
        command.extend(["--disable-slash-commands", "--strict-mcp-config", "--plugin-dir", str(plugin_dir)])
        if self.mcp_config is not None:
            command.extend(["--mcp-config", str(self.mcp_config)])
        command.extend(
            [
                "--append-system-prompt",
                f"Follow these skill instructions:\n\n## Skill: {self.skill}\n{instructions}\n\n",
            ]
        )
        if self.settings is not None:
            command.extend(["--settings", str(self.settings)])
        if self.effort:
            command.extend(["--effort", self.effort])
        if self.max_budget_usd is not None:
            command.extend(["--max-budget-usd", str(self.max_budget_usd)])
        return command

    def environment(self, source: Mapping[str, str]) -> dict[str, str]:
        """The CLI's environment, taken from ``source`` (normally ``os.environ``)."""
        inherited = {
            name: value
            for name, value in source.items()
            if name in _INHERITED or name.startswith(_INHERITED_PREFIXES) or name in self.inherit
        }
        if self.base_url is not None:
            inherited["ANTHROPIC_BASE_URL"] = self.base_url
        return {**inherited, **self.fixed_environment}

    def run(self, prompt: str, workdir: Path, *, instructions: str) -> int:
        executable = shutil.which("claude")
        if executable is None:
            raise ContractError("the Claude Code proposer needs the 'claude' CLI on PATH")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        index = 0
        while (self.log_dir / f"session-{index}.jsonl").exists():
            index += 1
        self.last_session = self.log_dir / f"session-{index}.jsonl"
        with tempfile.TemporaryDirectory() as plugin_dir:
            command = [executable, *self.command(prompt, instructions, Path(plugin_dir))[1:]]
            with (
                (self.log_dir / f"session-{index}.jsonl").open("w", encoding="utf-8") as stdout,
                (self.log_dir / f"session-{index}.stderr").open("w", encoding="utf-8") as stderr,
            ):
                process = subprocess.Popen(
                    command,
                    cwd=workdir,
                    env=self.environment(os.environ),
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    start_new_session=True,
                )
                try:
                    return process.wait(timeout=self.timeout_seconds)
                except subprocess.TimeoutExpired:
                    _kill_group(process.pid)
                    process.wait()
                    return TIMEOUT_EXIT_CODE
                except BaseException:
                    _kill_group(process.pid)
                    process.wait()
                    raise


def _kill_group(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)


class ClaudeCodeDiagnoser:
    """Claude Code as System 2's diagnosing agent: one sandboxed ``claude -p`` session per episode.

    A :class:`~honing.harness.diagnosis.DiagnosisAgent`. Each session runs
    through :class:`ClaudeCodeProposer` with :data:`DIAGNOSIS_TOOLS`, and with
    the episode's tool server as the ``diagnosis`` MCP server. Reading is denied
    by default, so labels kept anywhere beside the data stay out of reach. The
    session's settings, written beside its log:

    - run Bash in Claude Code's sandbox with unsandboxed commands off, which
      keeps it off the network, and deny it every read
      (``sandbox.filesystem.denyRead`` of ``/``) except the working directory,
      the session's own temporary directory, :data:`SYSTEM_READ`, and the
      ``/tmp`` link and ``cwd-*`` files Claude Code needs to track the shell;
    - make the file tools refuse reads outside the working directory
      (``permissions.blockReadsOutsideWorkingDirectories``), and deny them the
      home directory, the log directory and every path in ``deny``.

    The session's ``TMPDIR`` and ``CLAUDE_CODE_TMPDIR`` point at its own
    temporary directory, which is removed after the session. Claude Code starts
    the MCP server itself, outside the sandbox, so the server reads what the
    agent may not and returns only its tools' answers. These rules were checked
    live on macOS with Claude Code 2.1.281.

    A session's tokens and cost come from the ``result`` event of its log, with
    cache writes and reads counted as input. A session killed at
    ``timeout_seconds`` has no such event: its tokens are summed from its
    messages and its cost is unknown. A session that ends without a result for
    any other reason raises :class:`~honing.core.ContractError`, so the episode
    is tried again on a rerun. ``inherit_environment`` is passed to the
    proposer: names of further variables the CLI, and the agent's Bash, see.
    """

    def __init__(
        self,
        model: str,
        *,
        deny: Sequence[Path] = (),
        timeout_seconds: float | None = None,
        max_budget_usd: float | None = None,
        effort: str | None = None,
        base_url: str | None = None,
        inherit_environment: Iterable[str] = (),
    ) -> None:
        require(all(path.is_absolute() for path in deny), "deny takes absolute paths")
        self.model = model
        self.deny = tuple(deny)
        self.timeout_seconds = timeout_seconds
        self.max_budget_usd = max_budget_usd
        self.effort = effort
        self.base_url = base_url
        self.inherit_environment = tuple(inherit_environment)

    def settings(self) -> dict[str, object]:
        """What a diagnosis record keeps of the agent. Holds no key."""
        return {
            "client": "claude-code",
            "model": self.model,
            "effort": self.effort,
            "timeout_seconds": self.timeout_seconds,
            "max_budget_usd": self.max_budget_usd,
            "base_url": self.base_url,
        }

    def prices_replies(self) -> bool:
        """Whether sessions carry a price: the CLI prices Anthropic's API, not a server named by ``base_url``."""
        return self.base_url is None

    def diagnose(
        self, prompt: str, workdir: Path, *, instructions: str, tools: Sequence[str], log_dir: Path
    ) -> AgentSession:
        require(bool(tools), "a diagnosing session needs its tool server's command")
        log_dir.mkdir(parents=True, exist_ok=True)
        private = (*self.deny, log_dir.resolve())
        inside = [path for path in private if workdir.resolve().is_relative_to(path)]
        require(not inside, f"the session's working directory {workdir} is under a denied path: {inside}")
        # A rule's leading slash anchors it at the file system's root, as Claude Code reads permission paths.
        denied = ["~/**", *(f"/{path}/**" if path.is_dir() else f"/{path}" for path in private)]
        session_tmp = Path(tempfile.mkdtemp(prefix="diagnosis-tmp-")).resolve()
        # Claude Code tracks the shell's directory in /tmp/claude-<uid>/cwd-* whatever TMPDIR says.
        readable = [str(workdir.resolve()), str(session_tmp), "/tmp", f"/private/tmp/claude-{os.getuid()}/cwd-*"]
        settings = {
            "permissions": {
                "deny": [f"{tool}({path})" for path in denied for tool in ("Read", "Edit")],
                "blockReadsOutsideWorkingDirectories": True,
            },
            "sandbox": {
                "enabled": True,
                "autoAllowBashIfSandboxed": True,
                "allowUnsandboxedCommands": False,
                "filesystem": {"denyRead": ["/"], "allowRead": [*readable, *SYSTEM_READ]},
            },
        }
        (log_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        servers = {"mcpServers": {"diagnosis": {"command": tools[0], "args": list(tools[1:])}}}
        (log_dir / "mcp.json").write_text(json.dumps(servers, indent=2) + "\n", encoding="utf-8")
        proposer = ClaudeCodeProposer(
            self.model,
            log_dir,
            tools=DIAGNOSIS_TOOLS,
            effort=self.effort,
            timeout_seconds=self.timeout_seconds,
            settings=log_dir / "settings.json",
            base_url=self.base_url,
            inherit_environment=self.inherit_environment,
            skill="diagnosis",
            mcp_config=log_dir / "mcp.json",
            mcp_tools=DIAGNOSIS_MCP_TOOLS,
            max_budget_usd=self.max_budget_usd,
            environment={"TMPDIR": str(session_tmp), "CLAUDE_CODE_TMPDIR": str(session_tmp)},
        )
        try:
            code = proposer.run(prompt, workdir, instructions=instructions)
        finally:
            shutil.rmtree(session_tmp, ignore_errors=True)
        assert proposer.last_session is not None
        session = session_usage(proposer.last_session)
        if session is None:
            if code != TIMEOUT_EXIT_CODE:
                raise ContractError(f"the Claude Code session exited {code} without a result; see {log_dir}")
            session = session_usage(proposer.last_session, finished=False)
        assert session is not None
        return session


def session_usage(log: Path, *, finished: bool = True) -> AgentSession | None:
    """A session's tokens, cost and last text from its stream-json log.

    With ``finished``, they come from the ``result`` event, or the result is
    ``None`` when the log has none. Without it, the tokens are summed over the
    assistant messages, counting each message once, and the cost is unknown.
    """
    events = []
    for line in log.read_text(encoding="utf-8").splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            events.append(json.loads(line))
    if finished:
        results = [event for event in events if event.get("type") == "result"]
        if not results:
            return None
        result = results[-1]
        usage = result.get("usage") or {}
        cost = result.get("total_cost_usd")
        return AgentSession(
            input_tokens=_input_tokens(usage),
            output_tokens=int(usage.get("output_tokens") or 0),
            cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
            final_text=str(result.get("result") or ""),
        )
    messages: dict[str, dict[str, object]] = {}
    text = ""
    for event in events:
        message = event.get("message") or {}
        if event.get("type") != "assistant" or not isinstance(message, dict):
            continue
        # The stream repeats a message for each content block, with the same id and usage.
        messages[str(message.get("id"))] = message.get("usage") or {}
        text = (
            "".join(block.get("text", "") for block in message.get("content", []) if isinstance(block, dict)) or text
        )
    return AgentSession(
        input_tokens=sum(_input_tokens(usage) for usage in messages.values()),
        output_tokens=sum(int(usage.get("output_tokens") or 0) for usage in messages.values()),  # type: ignore[call-overload]
        cost_usd=None,
        final_text=text,
    )


def _input_tokens(usage: dict[str, object]) -> int:
    names = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    return sum(int(usage.get(name) or 0) for name in names)  # type: ignore[call-overload]
