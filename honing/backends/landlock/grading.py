"""Grade on this machine under landlock and seccomp, where the agent's code cannot reach the grader.

:class:`LandlockGrading` is a :data:`~honing.harness.graders.SandboxOpener` for
:class:`~honing.harness.graders.CommandGrader`, for machines with no Docker daemon
and no root, such as the Orchard cluster's nodes: ``CommandGrader(suite,
open_sandbox=LandlockGrading())``. Each grade gets its own directory under the
machine's temporary directory, removed afterwards:

- ``workspace/``: a copy of the agent's workspace, by
  :func:`~honing.harness.graders.copy_workspace`, with the same refusals as the
  other openers.
- ``private/``: the grader's files, the final output and metadata files, the
  grader's ``HOME`` and ``TMPDIR``, and the two policies below.
- ``tmp/``: scratch space, ``HOME`` and ``TMPDIR`` for the agent's code.

Everything runs as the current user, so file permissions protect nothing; every
process is confined by :mod:`~honing.backends.landlock.confine` instead. The
grader runs in a landlock domain that reads the system's directories and writes
only its grade directory, with no network. ``HONING_AGENT_EXEC`` runs ``confine.py``
again, which puts the agent's code in a domain nested inside the grader's: it can
read the workspace but not write it, write only ``tmp/``, and cannot open
``private/``, signal the grader, or look into the grader's processes
(``/proc/<pid>/cwd``, ``/proc/<pid>/environ``). Both get a seccomp filter for what
landlock does not cover. It refuses sockets other than TCP, ``io_uring`` and
keyrings. ``chmod``, ``chown`` and ``utime`` by path, which could otherwise change
any file the user owns, on shared storage too, report success and change
nothing; by descriptor they work.

What this does not give, unlike a container (see :mod:`honing.backends.docker.grading`):

- ``stat`` works on any path, so the agent's code can learn which files exist
  and their sizes and times, though not read them.
- ``/proc/<pid>/cmdline`` and ``status`` of every process on the machine stay
  readable. Nothing secret may go in a command line.
- No cap on the grade's memory, processes or disk as a whole. Memory is capped
  per process (``RLIMIT_AS``); processes per user, counting every process of the
  user (``RLIMIT_NPROC``); disk per file (``RLIMIT_FSIZE``), and in total by a
  watchdog that stops the grade when the directory grows past ``disk_bytes``,
  which a fast writer can overshoot between two checks.
- Because ``chmod`` and ``utime`` by path do nothing, a copy made with
  ``shutil.copy`` or ``copy2`` gets the default mode and its own times, not the
  source's, and ``chmod +x`` on a new script leaves it unrunnable.

The kernel needs landlock ABI 6 (Linux 6.12) by default, for the signal and
abstract-socket scopes. ``min_abi=4`` is accepted for local testing, with a
warning: below 6 the agent's code can signal the grader.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
import shutil
import stat
import tempfile
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, fields
from pathlib import Path

from honing.backends.landlock import confine
from honing.core import ContractError, HoningError
from honing.harness.graders import (
    AGENT_EXEC_ENV,
    WORKSPACE_ENV,
    CommandResult,
    CommandSandbox,
    CommandStartError,
    UngradableWorkspaceError,
    copy_workspace,
    not_runnable,
    remove_tree,
    run_command,
)

_LOGGER = logging.getLogger(__name__)

# Read and run, for everything the grader and the agent's code need from the system. The ones a
# machine lacks are skipped. Nothing under /home, /project, /run, /var or /tmp is in it.
SYSTEM_PATHS = ("/usr", "/lib", "/lib32", "/lib64", "/libx32", "/bin", "/sbin", "/etc", "/proc")
# Read and write. Not /dev as a whole: /dev/shm is shared by everything on the machine.
DEVICES = ("/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom")
_PATH = "/usr/local/bin:/usr/bin:/bin"
# The lowest ABI accepted at all: below 4 landlock cannot refuse TCP, so the grader would have a network.
_LOWEST_ABI = 4


class LandlockUnavailableError(HoningError):
    """This machine cannot confine a grade as asked: no landlock, too old an ABI, or no room for the grade."""


class SandboxSetupError(HoningError):
    """``confine.py`` could not set up the sandbox, so the grader did not run."""


def disk_usage(root: Path) -> tuple[int, int]:
    """The bytes (allocated blocks) and inodes under ``root``, each inode once.

    A directory the agent's code made unreadable (``fchmod`` on its own
    descriptor) is made readable again first, so its contents still count.
    """
    seen: set[tuple[int, int]] = set()
    allocated = 0
    for directory, subdirectories, files in os.walk(root):
        for name in subdirectories:
            path = Path(directory) / name
            try:
                mode = path.lstat().st_mode
                if stat.S_ISDIR(mode) and mode & stat.S_IRWXU != stat.S_IRWXU:
                    path.chmod(mode | stat.S_IRWXU)
            except OSError:
                pass
        for name in (*subdirectories, *files):
            try:
                info = (Path(directory) / name).lstat()
            except OSError:
                continue
            if (info.st_dev, info.st_ino) not in seen:
                seen.add((info.st_dev, info.st_ino))
                allocated += info.st_blocks * 512
    return allocated, len(seen)


class LandlockWorkspace:
    """A :class:`~honing.harness.graders.CommandSandbox` in one grade's directory; see :class:`LandlockGrading`."""

    def __init__(self, root: Path, settings: LandlockGrading) -> None:
        self.root = root
        self.workspace = root / "workspace"
        self.private = root / "private"
        self.scratch = root / "tmp"
        self._settings = settings
        self._confine = self.private / "confine.py"
        self._grader_policy = self.private / "grader.json"
        self._agent_policy = self.private / "agent.json"
        self.agent_exec = shlex.join(
            [settings.python, "-I", "-S", str(self._confine), "--policy", str(self._agent_policy), "--"]
        )

    def write_policies(self) -> None:
        settings = self._settings
        common = [
            *({"path": path, "access": "read", "optional": True} for path in (*SYSTEM_PATHS, *settings.read_paths)),
            *({"path": path, "access": "write", "optional": True} for path in DEVICES),
        ]
        limits = {
            "min_abi": settings.min_abi,
            "rlimits": {
                "core_bytes": 0,
                "file_bytes": settings.disk_bytes,
                "open_files": settings.open_files,
                "address_space_bytes": settings.memory_bytes,
            },
            "processes": settings.processes,
        }
        grader = {
            **limits,
            "rules": [
                *common,
                {"path": str(self.workspace), "access": "write"},
                {"path": str(self.private), "access": "write"},
                {"path": str(self.scratch), "access": "write"},
            ],
        }
        agent = {
            **limits,
            "rules": [
                *common,
                {"path": str(self.workspace), "access": "read"},
                {"path": str(self.scratch), "access": "write"},
            ],
            "environment": {"HOME": str(self.scratch), "TMPDIR": str(self.scratch)},
        }
        shutil.copyfile(confine.__file__, self._confine)
        self._grader_policy.write_text(json.dumps(grader, indent=1))
        self._agent_policy.write_text(json.dumps(agent, indent=1))

    async def add_grader_files(self, source: Path) -> str:
        # A directory of its own under private/, which the agent's code cannot open.
        directory = Path(tempfile.mkdtemp(prefix="grader-", dir=self.private)) / "files"
        await asyncio.to_thread(shutil.copytree, source, directory, symlinks=True)
        return str(directory)

    async def write_file(self, name: str, content: bytes) -> str:
        path = self.private / "scratch" / name
        await asyncio.to_thread(path.write_bytes, content)
        return str(path)

    def _watchdog(self) -> Callable[[], Awaitable[str | None]]:
        settings, checked = self._settings, [0.0]

        async def check() -> str | None:
            now = time.monotonic()
            if now - checked[0] < settings.watch_interval_seconds:
                return None
            checked[0] = now
            allocated, inodes = await asyncio.to_thread(disk_usage, self.root)
            if allocated > settings.disk_bytes:
                return f"the grade was stopped: it used {allocated} bytes of disk, over its {settings.disk_bytes}"
            if inodes > settings.disk_inodes:
                return f"the grade was stopped: it made {inodes} files, over its {settings.disk_inodes}"
            return None

        return check

    async def exec(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout_seconds: float,
        max_output_bytes: int,
        cwd: str | None = None,
    ) -> CommandResult:
        settings = self._settings
        environment = {
            "PATH": settings.path,
            "HOME": str(self.private / "home"),
            "TMPDIR": str(self.private / "tmp"),
            "LANG": "C.UTF-8",
            WORKSPACE_ENV: str(self.workspace),
            AGENT_EXEC_ENV: self.agent_exec,
            **env,
        }
        directory = str(self.workspace) if cwd is None else cwd
        status_read, status_write = os.pipe()
        try:
            supervised = [
                settings.python,
                "-I",
                "-S",
                str(self._confine),
                "--policy",
                str(self._grader_policy),
                "--check",
                str(self._agent_policy),
                "--supervise",
                "--status-fd",
                str(status_write),
                "--",
                *argv,
            ]
            try:
                result = await run_command(
                    supervised,
                    env=environment,
                    cwd=directory,
                    timeout_seconds=timeout_seconds,
                    max_output_bytes=max_output_bytes,
                    check=self._watchdog(),
                    grace_seconds=settings.grace_seconds,
                    pass_fds=(status_write,),
                )
            except CommandStartError as failed:
                # The interpreter that runs confine.py is the sandbox's, never the agent's.
                raise SandboxSetupError(f"cannot start {settings.python!r}: {failed.error}") from failed.error
            os.close(status_write)
            status_write = -1
            events = _read_events(status_read)
        finally:
            os.close(status_read)
            if status_write >= 0:
                os.close(status_write)
        for event in events:
            if event.get("event") == "setup_failed":
                raise SandboxSetupError(f"the grading sandbox could not be set up: {event.get('reason')}")
            if event.get("event") == "exec_failed":
                error = OSError(int(event.get("errno", 0)), str(event.get("reason", "")))  # type: ignore[call-overload]
                return not_runnable(self.workspace, argv, directory, settings.path, error)
        return result


def _read_events(descriptor: int) -> list[dict[str, object]]:
    """What ``confine.py`` reported on its status descriptor, read once every writer has closed it."""
    os.set_blocking(descriptor, False)
    data = b""
    try:
        while chunk := os.read(descriptor, 65536):
            data += chunk
    except BlockingIOError:
        pass
    events = []
    for line in data.decode("utf-8", errors="replace").split("\n"):
        if line.strip():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                events.append(event)
    return events


@dataclass(frozen=True)
class LandlockGrading:
    """Opens a fresh landlock-confined grade directory per grade; see the module docstring.

    Attributes:
        min_abi: The lowest landlock ABI to grade under, 6 by default. 4 grades
            without the signal and abstract-socket scopes, for local testing
            only, and logs a warning. Lower is refused.
        workspace_bytes: The cap on the workspace copy. A workspace larger than
            it scores 0, as the agent's doing.
        disk_bytes: The cap on everything under the grade's directory, the
            workspace copy included, and on any one file (``RLIMIT_FSIZE``).
        disk_inodes: The cap on files and directories under it.
        memory_bytes: Address space per process (``RLIMIT_AS``), not per grade.
        processes: How many more processes the user may have once a grade starts
            (``RLIMIT_NPROC`` counts all of the user's processes).
        open_files: ``RLIMIT_NOFILE``.
        read_paths: More paths to read and run from, beyond :data:`SYSTEM_PATHS`,
            such as an interpreter installed elsewhere.
        python: The interpreter that runs ``confine.py``, also readable by the
            agent's code. Its standard library must be under a readable path.
        path: ``PATH`` for the grader.
        scratch_root: Where grade directories go; the temporary directory by default.
            Use a machine-local one, not shared storage.
        watch_interval_seconds: How often the disk watchdog looks.
        grace_seconds: How long a stopped grade has to kill what it started
            before its process group is killed.
    """

    min_abi: int = confine.SCOPED_ABI
    workspace_bytes: int = 256 * 2**20
    disk_bytes: int = 512 * 2**20
    disk_inodes: int = 65536
    memory_bytes: int = 4 * 2**30
    processes: int = 512
    open_files: int = 1024
    read_paths: tuple[str, ...] = ()
    python: str = "/usr/bin/python3"
    path: str = _PATH
    scratch_root: str | None = None
    watch_interval_seconds: float = 0.25
    grace_seconds: float = 5.0

    def __post_init__(self) -> None:
        if self.min_abi < _LOWEST_ABI:
            raise ContractError(
                f"min_abi must be at least {_LOWEST_ABI}, where landlock can refuse TCP; got {self.min_abi}"
            )
        for name in ("workspace_bytes", "disk_bytes", "disk_inodes", "memory_bytes", "processes", "open_files"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ContractError(f"{name} must be a positive integer, got {value!r}")
        if self.disk_bytes <= self.workspace_bytes:
            raise ContractError(
                f"disk_bytes ({self.disk_bytes}) must exceed workspace_bytes ({self.workspace_bytes}), "
                "which it includes"
            )
        if not os.path.isabs(self.python):
            raise ContractError(f"python must be an absolute path, got {self.python!r}")
        if any(not os.path.isabs(path) for path in self.read_paths):
            raise ContractError(f"read_paths must be absolute, got {list(self.read_paths)!r}")
        if self.watch_interval_seconds <= 0 or self.grace_seconds < 0:
            raise ContractError("watch_interval_seconds must be > 0 and grace_seconds >= 0")
        if self.min_abi < confine.SCOPED_ABI:
            _LOGGER.warning(
                "landlock grading with min_abi=%d: below ABI %d the agent's code can signal the grader "
                "and reach its abstract unix sockets; use it only for local testing",
                self.min_abi,
                confine.SCOPED_ABI,
            )

    def __call__(self, workspace: Path) -> AbstractAsyncContextManager[CommandSandbox]:
        return self._open(workspace)

    def _check_machine(self, root: Path) -> None:
        abi = confine.landlock_abi()
        if abi < self.min_abi:
            raise LandlockUnavailableError(f"landlock ABI {abi} on this machine is below min_abi={self.min_abi}")
        if not os.access(self.python, os.X_OK):
            raise LandlockUnavailableError(f"the sandbox's interpreter {self.python!r} cannot be run")
        space = os.statvfs(root)
        if space.f_bavail * space.f_frsize < self.disk_bytes:
            raise LandlockUnavailableError(
                f"{str(root)!r} has {space.f_bavail * space.f_frsize} bytes free, "
                f"less than disk_bytes={self.disk_bytes}"
            )

    @asynccontextmanager
    async def _open(self, workspace: Path) -> AsyncGenerator[CommandSandbox, None]:
        root = Path(tempfile.mkdtemp(prefix="honing-landlock-", dir=self.scratch_root))
        try:
            self._check_machine(root)
            sandbox = LandlockWorkspace(root, self)
            await asyncio.to_thread(copy_workspace, workspace, sandbox.workspace)
            allocated, _ = await asyncio.to_thread(disk_usage, sandbox.workspace)
            if allocated > self.workspace_bytes:
                raise UngradableWorkspaceError(
                    f"the workspace takes {allocated} bytes, over the grader's {self.workspace_bytes}"
                )
            for directory in (
                sandbox.private,
                sandbox.private / "home",
                sandbox.private / "tmp",
                sandbox.private / "scratch",
                sandbox.scratch,
            ):
                directory.mkdir(mode=0o700)
            await asyncio.to_thread(sandbox.write_policies)
            yield sandbox
        finally:
            await asyncio.to_thread(remove_tree, root)


_FIELDS = frozenset(item.name for item in fields(LandlockGrading))


def landlock_grading(config: Mapping[str, object]) -> LandlockGrading:
    """A :class:`LandlockGrading` from a configuration block of its fields. Unknown keys are refused."""
    unknown = set(config) - _FIELDS
    if unknown:
        raise ContractError(f"unknown landlock grading settings: {sorted(unknown)}")
    settings = dict(config)
    if isinstance(settings.get("read_paths"), list):
        settings["read_paths"] = tuple(settings["read_paths"])  # type: ignore[arg-type]
    try:
        return LandlockGrading(**settings)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ContractError(f"invalid landlock grading settings: {error}") from error
