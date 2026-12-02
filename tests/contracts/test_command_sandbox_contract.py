"""Every :class:`~honing.harness.graders.CommandSandbox` gives its command ``HONING_AGENT_EXEC``.

A grader starts the agent's code behind that prefix, so a sandbox that leaves it out
makes the grader fail, or run the agent's code as itself if it falls back to nothing.
The protocol cannot say which variables a command sees, so this checks each
implementation in ``honing/``: the ones it finds by their methods must be the ones it
knows how to run, and each one, run with no variables from the caller, must set it.
"""

from __future__ import annotations

import ast
import asyncio
import json
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from unittest.mock import patch

import pytest

from honing.harness.graders import AGENT_EXEC_ENV, CommandSandbox, local_workspace
from tests.conftest import REPO_ROOT

# What a class must define to be a CommandSandbox.
_METHODS = frozenset({"add_grader_files", "write_file", "exec"})
_SHOW_ENVIRONMENT = [sys.executable, "-c", "import json, os; print(json.dumps(dict(os.environ)))"]


def _implementations() -> set[str]:
    """``module:Class`` for every class under ``honing/``, the protocol itself aside, that defines its methods."""
    found = set()
    for path in sorted((REPO_ROOT / "honing").rglob("*.py")):
        module = ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            protocol = isinstance(node, ast.ClassDef) and any(ast.unparse(base) == "Protocol" for base in node.bases)
            if isinstance(node, ast.ClassDef) and not protocol:
                defined = {item.name for item in node.body if isinstance(item, ast.AsyncFunctionDef | ast.FunctionDef)}
                if defined >= _METHODS:
                    found.add(f"{module}:{node.name}")
    return found


async def _local_environment(tmp_path: Path) -> tuple[CommandSandbox, Mapping[str, str]]:
    async with local_workspace(tmp_path) as sandbox:
        result = await sandbox.exec(_SHOW_ENVIRONMENT, env={}, timeout_seconds=30, max_output_bytes=1 << 20)
    assert result.exit_code == 0, result
    return sandbox, json.loads(result.stdout)


class _RecordingContainer:
    """Stands in for LocalContainerSandbox, which needs a daemon: keeps the environment ``exec_argv`` is given."""

    def __init__(self) -> None:
        self.environments: list[dict[str, str]] = []

    async def exec_argv(self, argv: Sequence[str], *, env: dict[str, str], **_: object) -> object:
        from honing.backends.docker.sandbox import ArgvResult

        self.environments.append(env)
        return ArgvResult(0, "", "")


async def _docker_environment(tmp_path: Path) -> tuple[CommandSandbox, Mapping[str, str]]:
    from honing.backends.docker.grading import DockerWorkspace

    container = _RecordingContainer()
    sandbox = DockerWorkspace(container, 10001)  # type: ignore[arg-type]
    await sandbox.exec(_SHOW_ENVIRONMENT, env={}, timeout_seconds=30, max_output_bytes=1 << 20)
    [environment] = container.environments
    return sandbox, environment


async def _landlock_environment(tmp_path: Path) -> tuple[CommandSandbox, Mapping[str, str]]:
    # confine.py needs Linux, so the command is not run: run_command gets the environment it would have.
    from honing.backends.landlock import grading
    from honing.harness.graders import CommandResult

    environments: list[Mapping[str, str]] = []

    async def record(argv: Sequence[str], *, env: Mapping[str, str], **_: object) -> CommandResult:
        environments.append(env)
        return CommandResult(exit_code=0, stdout="", stderr="")

    for directory in ("workspace", "private", "tmp"):
        (tmp_path / directory).mkdir()
    sandbox = grading.LandlockWorkspace(tmp_path, grading.LandlockGrading())
    with patch.object(grading, "run_command", record):
        await sandbox.exec(_SHOW_ENVIRONMENT, env={}, timeout_seconds=30, max_output_bytes=1 << 20)
    [environment] = environments
    return sandbox, environment


# Each implementation, and how to see the environment its command gets. A new CommandSandbox goes here.
ENVIRONMENTS: dict[str, Callable[[Path], Awaitable[tuple[CommandSandbox, Mapping[str, str]]]]] = {
    "honing.harness.graders:LocalWorkspace": _local_environment,
    "honing.backends.docker.grading:DockerWorkspace": _docker_environment,
    "honing.backends.landlock.grading:LandlockWorkspace": _landlock_environment,
}


@pytest.mark.unit
def test_every_command_sandbox_in_honing_is_checked_here() -> None:
    assert _implementations() == set(ENVIRONMENTS)


@pytest.mark.functional
@pytest.mark.parametrize("name", sorted(ENVIRONMENTS))
def test_every_command_sandbox_gives_its_command_the_agent_prefix(tmp_path: Path, name: str) -> None:
    sandbox, environment = asyncio.run(ENVIRONMENTS[name](tmp_path))
    assert isinstance(sandbox, CommandSandbox)
    assert type(sandbox).__name__ == name.rpartition(":")[2]
    assert AGENT_EXEC_ENV in environment
