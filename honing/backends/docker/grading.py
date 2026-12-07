"""Grade in a fresh Docker container, where the agent's code runs as a user that cannot reach the grader.

:class:`DockerGrading` is a :data:`~honing.harness.graders.SandboxOpener` for
:class:`~honing.harness.graders.CommandGrader`: ``CommandGrader(suite, open_sandbox=DockerGrading(image))``.
Each grade gets its own :class:`~honing.backends.docker.sandbox.LocalContainerSandbox`,
removed afterwards, with no network, a read-only root filesystem, and three
size-capped tmpfs mounts:

- ``/grade/workspace`` (mode 0755): a copy of the agent's workspace, every file
  root's and read-only to everyone else.
- ``/grade/private`` (mode 0700): the grader's files, the final output and
  metadata files, and the grader's ``HOME`` and ``TMPDIR``. Only root can open it.
- ``/tmp`` (mode 1777): scratch space for the agent's code.

The grader runs as root. ``HONING_AGENT_EXEC`` is ``setpriv`` to another uid
(``agent_uid``) with no groups, so agent code the grader starts behind it can
read the workspace but cannot write to it, cannot open ``/grade/private``, and
cannot look into the grader's processes (``/proc/<pid>/cwd``, ``/proc/<pid>/mem``).
The container keeps only the capabilities that needs: SETUID and SETGID for
``setpriv``, and KILL for root to stop the agent's processes.

The workspace is copied in rather than mounted, because Docker on a Mac (colima)
cannot see the host's temporary directories. It is first copied on the host by
:func:`~honing.harness.graders.copy_workspace`, with the same refusals as
:func:`~honing.harness.graders.local_workspace`, so both openers score the same
workspace the same way. Docker failing (no daemon, no image, a container that
will not start) raises; it is never the agent's doing.
"""

from __future__ import annotations

import asyncio
import os
import posixpath
import shlex
import tarfile
import tempfile
import uuid
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, fields, replace
from pathlib import Path

from honing.backends.docker.sandbox import ContainerLimits, LocalContainerSandbox, Tmpfs
from honing.core import ContractError
from honing.harness.graders import (
    AGENT_EXEC_ENV,
    WORKSPACE_ENV,
    CommandResult,
    CommandSandbox,
    GraderStartError,
    UngradableWorkspaceError,
    copy_workspace,
    remove_tree,
)

WORKSPACE = "/grade/workspace"
PRIVATE = "/grade/private"
SCRATCH = "/tmp"
# The image's own PATH entries, none of which the agent can write to.
_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
_CAPABILITIES = ("SETUID", "SETGID", "KILL")
_DEFAULT_LIMITS = ContainerLimits(cpus=2.0, memory_bytes=2 * 2**30, pids=512)
# What tmpfs spends on each file and directory beyond its bytes, rounded up to a page.
_PAGE_BYTES = 4096


def _tree_bytes(root: Path) -> int:
    """About what ``root`` takes on a tmpfs: a page per entry, plus each regular file's bytes rounded up to pages."""
    total = _PAGE_BYTES
    for directory, subdirectories, files in os.walk(root):
        total += _PAGE_BYTES * len(subdirectories)
        for name in files:
            path = Path(directory) / name
            size = 0 if path.is_symlink() else path.lstat().st_size
            total += _PAGE_BYTES + -(-size // _PAGE_BYTES) * _PAGE_BYTES
    return total


def _as_root(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """Root's file, readable by everyone and writable by no one else: 0755 for directories and executables, else 0644.

    Set-id and sticky bits go too, whatever the agent left.
    """
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    if info.isdir() or (info.isreg() and info.mode & 0o111):
        info.mode = 0o755
    elif info.isreg():
        info.mode = 0o644
    return info


def archive_tree(root: Path, archive: Path) -> None:
    """Write the contents of ``root`` to the tar file ``archive``, every entry root's (see :func:`_as_root`).

    Links are stored as links, not followed.
    """
    with tarfile.open(archive, "w", format=tarfile.PAX_FORMAT) as tar:
        for child in sorted(root.iterdir()):
            tar.add(child, arcname=child.name, recursive=True, filter=_as_root)


def _inside(path: str, directory: str) -> bool:
    """Whether the container path ``path`` is ``directory`` or below it, judged by how it is spelled."""
    normal = posixpath.normpath(path)
    return normal == directory or normal.startswith(directory + "/")


class DockerWorkspace:
    """A :class:`~honing.harness.graders.CommandSandbox` in a grading container. :class:`DockerGrading` opens one."""

    def __init__(self, sandbox: LocalContainerSandbox, agent_uid: int) -> None:
        self._sandbox = sandbox
        self._agent_exec = shlex.join(
            ["setpriv", f"--reuid={agent_uid}", f"--regid={agent_uid}", "--clear-groups", "--"]
        )

    async def add_grader_files(self, source: Path) -> str:
        directory = f"{PRIVATE}/{uuid.uuid4().hex}/files"
        with tempfile.TemporaryDirectory(prefix="honing-grader-") as host:
            archive = Path(host) / "files.tar"
            await asyncio.to_thread(archive_tree, source, archive)
            await self._sandbox.extract(archive, directory)
        return directory

    async def write_file(self, name: str, content: bytes) -> str:
        path = f"{PRIVATE}/scratch/{name}"
        await self._sandbox.write_file(path, content)
        return path

    async def exec(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout_seconds: float,
        max_output_bytes: int,
        cwd: str | None = None,
    ) -> CommandResult:
        environment = {
            "PATH": _PATH,
            "HOME": f"{PRIVATE}/home",
            "TMPDIR": f"{PRIVATE}/tmp",
            "LANG": "C.UTF-8",
            WORKSPACE_ENV: WORKSPACE,
            AGENT_EXEC_ENV: self._agent_exec,
            **env,
        }
        directory = WORKSPACE if cwd is None else cwd
        result = await self._sandbox.exec_argv(
            argv,
            env=environment,
            timeout_seconds=timeout_seconds,
            max_output_bytes=max_output_bytes,
            workdir=directory,
            # Only root can create files in PRIVATE, so the agent's code, run as agent_uid, cannot forge a refusal.
            status_path=f"{PRIVATE}/start-{uuid.uuid4().hex}",
        )
        if result.not_runnable is not None:
            # The agent can delete or break what is in its workspace; anything else is the suite's or the image's.
            # A name with no slash was looked up on PATH, which holds none of the workspace, and found nowhere.
            path = result.not_runnable
            if "/" not in path or not _inside(posixpath.join(directory, path), WORKSPACE):
                raise GraderStartError(f"the grader command {argv[0]!r} cannot start: {result.not_runnable!r}")
            return CommandResult(exit_code=127, stdout="", stderr=f"cannot run {argv[0]!r}: {result.not_runnable!r}")
        return CommandResult(
            exit_code=result.exit_code, stdout=result.stdout, stderr=result.stderr, timed_out=result.timed_out
        )


@dataclass(frozen=True)
class DockerGrading:
    """Opens a fresh grading container per grade, on ``image``; see the module docstring.

    Attributes:
        image: An image with what the suite's grader needs (python3 for
            ``integrations/python-bugfix``), and ``setpriv``, ``tar`` and ``sh``,
            which Debian's base images have. It must already be present unless
            ``pull_missing`` is set.
        limits: CPUs, memory and processes. The tmpfs sizes count against the
            memory limit and must add up to less than it.
        workspace_bytes: The cap on the workspace copy. A workspace larger than
            it scores 0, as the agent's doing.
        private_bytes: The cap on ``/grade/private``.
        scratch_bytes: The cap on ``/tmp``.
        agent_uid: The uid agent code runs as: not root, and owning nothing in the image.
    """

    image: str
    limits: ContainerLimits = _DEFAULT_LIMITS
    workspace_bytes: int = 256 * 2**20
    private_bytes: int = 64 * 2**20
    scratch_bytes: int = 128 * 2**20
    agent_uid: int = 10001
    lifetime_seconds: int = 3600
    docker: str = "docker"
    pull_missing: bool = False

    def __post_init__(self) -> None:
        if not self.image:
            raise ContractError("a grading container needs an image")
        if self.agent_uid <= 0:
            raise ContractError(f"agent_uid must be a positive uid other than root's, got {self.agent_uid}")
        # Builds the mounts, so sizes that cannot fit the memory limit fail here, not at the first grade.
        self._sandbox()

    def _mounts(self) -> tuple[Tmpfs, ...]:
        return (
            Tmpfs(WORKSPACE, self.workspace_bytes, 0o755),
            Tmpfs(PRIVATE, self.private_bytes, 0o700),
            Tmpfs(SCRATCH, self.scratch_bytes, 0o1777),
        )

    def _sandbox(self) -> LocalContainerSandbox:
        return LocalContainerSandbox(
            self.image,
            limits=self.limits,
            network="none",
            lifetime_seconds=self.lifetime_seconds,
            docker=self.docker,
            name_prefix="honing-grade",
            pull_missing=self.pull_missing,
            read_only_root=True,
            tmpfs=self._mounts(),
            capabilities=_CAPABILITIES,
        )

    def __call__(self, workspace: Path) -> AbstractAsyncContextManager[CommandSandbox]:
        return self._open(workspace)

    @asynccontextmanager
    async def _open(self, workspace: Path) -> AsyncGenerator[CommandSandbox, None]:
        host = Path(tempfile.mkdtemp(prefix="honing-grade-"))
        try:
            copy = host / "workspace"
            await asyncio.to_thread(copy_workspace, workspace, copy)
            size = await asyncio.to_thread(_tree_bytes, copy)
            if size > self.workspace_bytes:
                raise UngradableWorkspaceError(
                    f"the workspace takes about {size} bytes, over the grader's {self.workspace_bytes}"
                )
            archive = host / "workspace.tar"
            await asyncio.to_thread(archive_tree, copy, archive)
            async with self._sandbox() as sandbox:
                await sandbox.extract(archive, WORKSPACE)
                await sandbox.exec(f"mkdir -p {PRIVATE}/home {PRIVATE}/tmp {PRIVATE}/scratch", timeout=30, check=True)
                yield DockerWorkspace(sandbox, self.agent_uid)
        finally:
            await asyncio.to_thread(remove_tree, host)


_FIELDS = frozenset(item.name for item in fields(DockerGrading)) - {"limits"}
_LIMIT_FIELDS = frozenset(item.name for item in fields(ContainerLimits))


def docker_grading(config: Mapping[str, object]) -> DockerGrading:
    """A :class:`DockerGrading` from a configuration block: its fields, and ``cpus``, ``memory_bytes`` and ``pids``.

    Unknown keys are refused, so a misspelled cap does not silently fall back to its default.
    """
    unknown = set(config) - _FIELDS - _LIMIT_FIELDS
    if unknown:
        raise ContractError(f"unknown docker grading settings: {sorted(unknown)}")
    limits = {name: value for name, value in config.items() if name in _LIMIT_FIELDS}
    settings = {name: value for name, value in config.items() if name in _FIELDS}
    try:
        if limits:
            settings["limits"] = replace(_DEFAULT_LIMITS, **limits)  # type: ignore[arg-type]
        return DockerGrading(**settings)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ContractError(f"invalid docker grading settings: {error}") from error
