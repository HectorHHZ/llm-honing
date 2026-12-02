"""A Docker container on this machine as slime's agent ``Sandbox``.

Slime runs its coding agents in ``slime.agent.sandbox.E2BSandbox``, a remote service.
:class:`LocalContainerSandbox` satisfies the same ``Sandbox`` protocol at the pinned
commit (``SLIME_REVISION``) with a local container, so the helpers built on it
(``exec_and_wait``, ``ensure_agent_user``, ``install_npm_cli``) and slime's
``ClaudeCodeHarness`` run unchanged. The agent runs with its permission checks off
(``--permission-mode bypassPermissions``), so the container is what isolates it.

The protocol is structural, so this module imports neither slime nor the rest of
Honing, only the standard library. It runs wherever Honing does, and in Slime's
image with the Honing source on ``PYTHONPATH``, like :mod:`~honing.backends.slime.worker`.

The image needs bash, coreutils (``timeout``), ``useradd`` and git for
``ensure_agent_user``, and tar for ``install_node22``; ``sandbox.Dockerfile`` next to
this module is the smallest one. With the default network the agent reaches the host as
``host.docker.internal`` (``host-gateway``: the bridge gateway on Linux, the Mac's
loopback under colima and Docker Desktop), so an adapter on the host is at
``http://host.docker.internal:<port>``. On Linux it must listen on the bridge gateway's
address, not only on 127.0.0.1.

The container keeps four Linux capabilities, the ones root's work for the agent needs
(``_CAPABILITIES``), and no process in it can gain more (``no-new-privileges``).
The defaults do not limit outbound network or disk use. The default ``bridge`` network
reaches the internet and the host's network, and on a Mac that includes the Mac's
loopback: ``host-gateway`` lands there, so anything listening on 127.0.0.1 is reachable
(``test_the_container_reaches_a_server_on_the_host`` binds there), an SSH tunnel to an
SGLang engine for one, whose ``/update_weights_from_disk`` and ``/abort_request`` take no
key in 0.5.21 when it starts without one. So the slime agent worker puts each agent's
sandbox on an :class:`~honing.backends.docker.egress.EgressRoute`, whose only way out is
the adapter, and gives it a read-only root (``read_only_root``) with size-capped tmpfs
mounts (:class:`Tmpfs`) as the only writable paths: ``--storage-opt size=`` is silently
ignored on colima's overlayfs, so it cannot cap the writable layer there. ``environment``
sets variables for every process in the container, git's system config path for one.

Grading (:mod:`~honing.backends.docker.grading`) uses the same container with the
options an agent's does not need: ``network="none"``, a read-only root filesystem,
size-capped tmpfs mounts (:class:`Tmpfs`), and its own capabilities.
:meth:`LocalContainerSandbox.exec_argv` runs an argv rather than a shell command,
keeps only the end of its output, and reports a command that could not start.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import IO, TypeVar

_LOGGER = logging.getLogger(__name__)
_T = TypeVar("_T")

ExecResult = tuple[int, str, str]

# How long ``timeout`` waits after its TERM before it sends KILL.
_KILL_AFTER_SECONDS = 5
# How much longer than a command's own limit the host waits for ``docker exec`` itself.
_CLIENT_GRACE_SECONDS = 15.0
_CREATE_SECONDS = 600.0
_START_SECONDS = 60.0
_REMOVE_SECONDS = 30.0
_FILE_SECONDS = 600.0
_REAP_SECONDS = 5.0
# The longest a caller waits: ``exec(timeout=T)`` takes at most ``T + EXEC_GRACE_SECONDS``, and
# ``read_file`` or ``write_file`` at most ``FILE_SECONDS``, before it raises.
EXEC_GRACE_SECONDS = _KILL_AFTER_SECONDS + _CLIENT_GRACE_SECONDS
FILE_SECONDS = _FILE_SECONDS
# coreutils ``timeout`` exits 124 when it stopped the command, 137 when it had to KILL it.
_TIMED_OUT_CODES = frozenset({124, 137})
# Every ``docker exec`` runs its argv behind this wrapper, which prints ``_STARTED`` on
# stderr and then becomes the command. A stderr without that line means the command never
# ran: Docker failed (no such container or user, no daemon, a runtime error), whatever its
# wording and whatever the command would have printed. ``exec`` keeps the command's pid.
_STARTED = "honing-sandbox-exec-started"
_STARTED_LINE = _STARTED + "\n"
_WRAPPER = ("sh", "-c", 'printf "%s\\n" "$0" >&2 && exec "$@"', _STARTED)
# The only capabilities the container keeps. Root needs them for slime's helpers and the
# episode worker: CHOWN for useradd's home and the chowns to the agent user, DAC_OVERRIDE
# to read and write in the agent's files when its home is private, FOWNER for tar restoring
# modes on files it has handed to their owner (Node's tarball is not root's), and KILL to
# stop the agent user's processes. ``docker exec --user`` works without SETUID and SETGID,
# and nothing run as root here switches user, so neither is kept.
_CAPABILITIES = ("CHOWN", "DAC_OVERRIDE", "FOWNER", "KILL")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_WRITE_SCRIPT = 'mkdir -p -- "$(dirname -- "$1")" && cat > "$1"'
_EXTRACT_SCRIPT = 'mkdir -p -- "$1" && exec tar -x -f - -C "$1" --no-same-owner'
# ``exec_argv`` starts its argv through this script, which finds the executable as ``exec``
# would and, when ``exec`` would refuse it, writes the path it tried (the first file found on
# PATH, or the name as given) to the status file named by ``$0`` and exits 127, instead of
# starting it. Refused: no such file, not an executable regular file, a ``#!`` line whose
# interpreter is not one, and a file that is neither a script nor an ELF program (``exec``'s
# ENOEXEC, which ``sh`` would otherwise run as a shell script). The status goes to a file and
# not to stderr because the command shares stderr with whatever it starts, the agent's code
# included, which could print the same line. The line it prints on stderr, ``_NOT_RUNNABLE``,
# a tab and the path, is for people reading the output and is never parsed.
_NOT_RUNNABLE = "honing-sandbox-not-runnable"
_NOT_RUNNABLE_CODE = 127
# Prints the status file and removes it; exits ``_NO_STATUS_CODE`` when there is none.
_NO_STATUS_CODE = 3
_READ_STATUS_SCRIPT = '[ -e "$1" ] || exit 3; cat -- "$1" && rm -f -- "$1"'
_RESOLVE_SCRIPT = """name=$1
case $name in
*/*) found=$name ;;
*)
  found= first=
  set -f
  IFS=:
  for dir in $PATH; do
    candidate=${dir:-.}/$name
    if [ -f "$candidate" ] && [ -x "$candidate" ]; then found=$candidate; break; fi
    if [ -z "$first" ] && { [ -e "$candidate" ] || [ -L "$candidate" ]; }; then first=$candidate; fi
  done
  unset IFS
  set +f
  [ -n "$found" ] || found=$first ;;
esac
runnable=
if [ -n "$found" ] && [ -f "$found" ] && [ -x "$found" ]; then
  if [ "$(head -c 2 -- "$found")" = "#!" ]; then
    IFS= read -r line < "$found"
    rest=${line#??}
    rest=${rest#"${rest%%[! 	]*}"}
    interpreter=${rest%%[ 	]*}
    if [ -n "$interpreter" ] && [ -f "$interpreter" ] && [ -x "$interpreter" ]; then runnable=1; fi
  elif [ "$(head -c 4 -- "$found")" = "$(printf '\\177ELF')" ]; then
    runnable=1
  fi
fi
if [ -n "$runnable" ]; then exec "$@"; fi
printf '%s' "${found:-$name}" > "$0"
printf '%s\\t%s\\n' honing-sandbox-not-runnable "${found:-$name}" >&2
exit 127
"""
# How much of the start of stderr ``exec_argv`` keeps besides its end: enough for the
# CLI's own warnings and the wrapper's line.
_STDERR_HEAD_BYTES = 4096


class SandboxError(RuntimeError):
    """Docker could not do what the sandbox asked: create, exec, write, or remove.

    A ``RuntimeError``, as slime's own sandbox raises, because this module does not
    import Honing's errors.
    """


class SandboxTimeoutError(SandboxError, TimeoutError):
    """A command ran past its time limit and was killed, with everything it started in its group."""


@dataclass(frozen=True)
class ContainerLimits:
    """Resources one sandbox may use. Swap is off: the memory limit is the whole limit."""

    cpus: float = 2.0
    memory_bytes: int = 4 * 2**30
    pids: int = 1024

    def __post_init__(self) -> None:
        # Docker refuses less than 6 MiB of memory.
        if self.cpus <= 0 or self.memory_bytes < 6 * 2**20 or self.pids <= 0:
            raise ValueError(f"limits must be positive, memory at least 6 MiB: {self}")


@dataclass(frozen=True)
class Tmpfs:
    """A tmpfs mount: its path in the container, its size cap, its mode, and optionally its file cap.

    Its pages count against the container's memory limit, so a sandbox refuses
    mounts whose sizes add up to the limit or more. ``inodes`` caps how many files
    and directories it holds (``nr_inodes``); empty files take no pages, so without
    it only the kernel's default caps them. A create past either cap fails with ENOSPC.
    """

    path: str
    size_bytes: int
    mode: int = 0o755
    inodes: int | None = None

    def __post_init__(self) -> None:
        if not self.path.startswith("/") or "," in self.path or ":" in self.path:
            raise ValueError(f"a tmpfs path must be absolute, without ',' or ':': {self.path!r}")
        if self.size_bytes <= 0 or not 0 <= self.mode <= 0o7777:
            raise ValueError(f"a tmpfs needs a positive size and a mode in 0..0o7777: {self}")
        if self.inodes is not None and self.inodes <= 0:
            raise ValueError(f"a tmpfs's inode cap must be positive: {self}")

    def argument(self) -> str:
        """``--tmpfs``'s value. Docker mounts a tmpfs ``noexec`` unless told ``exec``."""
        inodes = "" if self.inodes is None else f",nr_inodes={self.inodes}"
        return f"{self.path}:rw,exec,nosuid,nodev,size={self.size_bytes}{inodes},mode={self.mode:04o}"


@dataclass(frozen=True)
class ArgvResult:
    """What :meth:`LocalContainerSandbox.exec_argv` ran.

    ``not_runnable`` is the path the command could not start from (``exec_argv``'s
    script found no executable file there and said so in its status file); the
    command then never ran, and ``exit_code`` is 127.
    """

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    not_runnable: str | None = None


class _Kept:
    """The first ``head_bytes`` and the last ``tail_bytes`` of a stream, however long it runs."""

    def __init__(self, head_bytes: int, tail_bytes: int) -> None:
        self.head_bytes, self.tail_bytes = head_bytes, tail_bytes
        self.head, self.tail = bytearray(), bytearray()

    def add(self, chunk: bytes) -> None:
        room = self.head_bytes - len(self.head)
        if room > 0:
            self.head += chunk[:room]
            chunk = chunk[room:]
        self.tail += chunk
        if len(self.tail) > self.tail_bytes:
            del self.tail[: len(self.tail) - self.tail_bytes]

    def value(self) -> bytes:
        return bytes(self.head + self.tail)


async def _keep(stream: asyncio.StreamReader | None, kept: _Kept) -> None:
    if stream is not None:
        while chunk := await stream.read(65536):
            kept.add(chunk)


async def _run(
    argv: Sequence[str],
    *,
    stdin: bytes | Path | None = None,
    timeout_seconds: float,
    max_output_bytes: int | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[int, bytes, bytes] | None:
    """Run a docker CLI command on the host. ``None`` means it ran past ``timeout_seconds`` and was killed.

    With ``max_output_bytes``, only the last that many bytes of stdout are kept, and
    of stderr its first ``_STDERR_HEAD_BYTES`` (where the markers are) and its last
    ``max_output_bytes``, so a command that prints without end cannot fill the
    host's memory; it takes no ``stdin`` then. ``env``, when given, is the command's whole
    environment instead of this process's.

    The client is killed and reaped on every way out, cancellation included, so no
    transport is left to a closed loop. Killing the client does not stop what it
    started in a container: the caller's in-container ``timeout`` and the container's
    removal do.
    """
    if max_output_bytes is not None and stdin is not None:
        raise ValueError("a run that keeps only the end of its output takes no stdin")
    with contextlib.ExitStack() as files:
        source: int | IO[bytes] = asyncio.subprocess.DEVNULL
        if isinstance(stdin, Path):
            source = files.enter_context(stdin.open("rb"))
        elif stdin is not None:
            source = asyncio.subprocess.PIPE
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=source,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=None if env is None else dict(env),
        )
        data = stdin if isinstance(stdin, bytes) else None
        try:
            if max_output_bytes is None:
                stdout, stderr = await asyncio.wait_for(process.communicate(data), timeout_seconds)
            else:
                out, err = _Kept(0, max_output_bytes), _Kept(_STDERR_HEAD_BYTES, max_output_bytes)
                reading = asyncio.gather(_keep(process.stdout, out), _keep(process.stderr, err), process.wait())
                await asyncio.wait_for(reading, timeout_seconds)
                stdout, stderr = out.value(), err.value()
        except asyncio.TimeoutError:
            await _kill(process)
            return None
        except BaseException:
            await _kill(process)
            raise
    assert process.returncode is not None
    return process.returncode, stdout, stderr


async def _through_cancellation(task: asyncio.Future[_T]) -> bool:
    """Wait for ``task`` to finish even if the caller is cancelled meanwhile; return whether it was.

    ``asyncio.shield`` keeps the task running; each cancellation of the caller is held
    and reported, for the caller to re-raise once the task is done. A cancellation can
    land in the same step as the task finishes, so a finished task is not taken to have
    been cancelled: only ``task.cancelled()`` says that.
    """
    held = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:  # noqa: PERF203 (catching each cancellation is the loop's purpose)
            if task.cancelled():
                break
            held = True
        except Exception:  # the task's own failure, which the caller reads from the task
            break
    return held


async def _kill(process: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError):
        process.kill()
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(process.wait(), _REAP_SECONDS)


def _split_started(err: str) -> tuple[str, str] | None:
    """``err`` before and after the wrapper's line, or ``None`` if it has none and the command never ran.

    The first line equal to ``_STARTED`` is the wrapper's, wherever it falls: the CLI may
    print a warning of its own before the container's output, and the command, which
    starts after the wrapper, can print the same text only later.
    """
    start = 0
    while True:
        found = err.find(_STARTED_LINE, start)
        if found < 0:
            return None
        if found == 0 or err[found - 1] == "\n":
            return err[:found], err[found + len(_STARTED_LINE) :]
        start = found + 1


def _without_started(err: str) -> str | None:
    """``err`` without the wrapper's line, or ``None`` if it has none and the command never ran."""
    parts = _split_started(err)
    return None if parts is None else parts[0] + parts[1]


def _decode(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def _env_file(env: dict[str, str]) -> str:
    """Write ``env`` to a file only this user can read, for ``docker exec --env-file``.

    A file rather than ``-e NAME=VALUE`` because the arguments show in the host's
    process list, and the values include the agent's session token. Docker reads the
    file a line at a time, so a value cannot hold a newline.
    """
    for name, value in env.items():
        if not _ENV_NAME.fullmatch(name):
            raise ValueError(f"not an environment variable name: {name!r}")
        if "\n" in value or "\r" in value or "\0" in value:
            raise ValueError(f"the value of {name} holds a line break or NUL, which docker's env file cannot carry")
    descriptor, path = tempfile.mkstemp(prefix="honing-sandbox-env-")
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.writelines(f"{name}={value}\n" for name, value in env.items())
    return path


class LocalContainerSandbox:
    """slime's ``Sandbox`` as a Docker container that is removed on every way out.

    ``async with`` creates the container and removes it afterwards: on success, on an
    exception, and on cancellation, a second cancellation during removal included.
    The container's main process is ``sleep lifetime_seconds`` and it runs with
    ``--rm``, so one whose owner was killed outright removes itself when that ends;
    all carry the label ``honing.sandbox=1``. A missing image is pulled first, unless
    ``pull_missing`` is off; then it raises :class:`SandboxError`.

    ``exec`` runs ``cmd`` under ``bash -c`` as ``user``, in ``/`` with that user's
    ``HOME``, inside coreutils ``timeout``: the limit is enforced in the container,
    because killing the host's ``docker exec`` client leaves the command running.
    A command past its limit is killed with its process group and raises
    :class:`SandboxTimeoutError`, as slime's E2B sandbox raises. A command that
    detaches with ``setsid`` (``exec_and_wait``) leaves the group and runs on until
    the container goes. ``idempotent`` is accepted and ignored: nothing is retried.
    A command that ran returns its own exit code and output, whatever it prints;
    :class:`SandboxError` means Docker could not run it.
    """

    def __init__(
        self,
        image: str,
        *,
        limits: ContainerLimits | None = None,
        network: str = "bridge",
        host_alias: str = "host.docker.internal",
        host_address: str = "host-gateway",
        lifetime_seconds: int = 3600,
        docker: str = "docker",
        name_prefix: str = "honing-sandbox",
        pull_missing: bool = True,
        read_only_root: bool = False,
        tmpfs: Sequence[Tmpfs] = (),
        capabilities: Sequence[str] = _CAPABILITIES,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        if lifetime_seconds <= 0:
            raise ValueError(f"lifetime_seconds must be positive, not {lifetime_seconds}")
        self.image = image
        self.limits = limits if limits is not None else ContainerLimits()
        if sum(mount.size_bytes for mount in tmpfs) >= self.limits.memory_bytes:
            # tmpfs pages are charged to the container's memory, so the mounts could fill it.
            raise ValueError(f"the tmpfs mounts add up to the memory limit or more: {tmpfs}, {self.limits}")
        if len({mount.path for mount in tmpfs}) != len(tmpfs):
            raise ValueError(f"two tmpfs mounts share a path: {tmpfs}")
        self.read_only_root = read_only_root
        self.tmpfs = tuple(tmpfs)
        self.capabilities = tuple(capabilities)
        # Set for every process in the container, in the create command's arguments: not for secrets.
        self.environment = dict(environment or {})
        for name, value in self.environment.items():
            if not _ENV_NAME.fullmatch(name) or "\0" in value:
                raise ValueError(f"not an environment variable: {name!r}={value!r}")
        self.network = network
        self.host_alias = host_alias
        self.host_address = host_address
        self.lifetime_seconds = lifetime_seconds
        self.docker = docker
        self.pull_missing = pull_missing
        # Named before it exists, so it can be removed by name whatever point creation reached.
        self.sandbox_id = f"{name_prefix}-{uuid.uuid4().hex}"
        self._entered = False

    def create_argv(self) -> list[str]:
        """The ``docker create`` command for the container; the image must already be present."""
        limits = self.limits
        return [
            self.docker,
            "create",
            "--pull",
            "never",
            "--rm",
            "--init",
            "--name",
            self.sandbox_id,
            "--label",
            "honing.sandbox=1",
            "--cpus",
            str(limits.cpus),
            "--memory",
            str(limits.memory_bytes),
            "--memory-swap",
            str(limits.memory_bytes),
            "--pids-limit",
            str(limits.pids),
            "--network",
            self.network,
            # A container with no network has no host to reach.
            *(() if self.network == "none" else ("--add-host", f"{self.host_alias}:{self.host_address}")),
            *(("--read-only",) if self.read_only_root else ()),
            *(argument for name, value in self.environment.items() for argument in ("--env", f"{name}={value}")),
            *(argument for mount in self.tmpfs for argument in ("--tmpfs", mount.argument())),
            "--security-opt",
            "no-new-privileges",
            "--cap-drop",
            "ALL",
            *(argument for capability in self.capabilities for argument in ("--cap-add", capability)),
            self.image,
            "sleep",
            str(self.lifetime_seconds),
        ]

    async def __aenter__(self) -> LocalContainerSandbox:
        if self._entered:
            raise SandboxError(f"sandbox {self.sandbox_id} was already entered")
        self._entered = True
        try:
            await self._pull()
            await self._create()
            self._check("start", await _run([self.docker, "start", self.sandbox_id], timeout_seconds=_START_SECONDS))
        except BaseException:
            # ``async with`` does not call __aexit__ when __aenter__ fails, and the container
            # may exist by now. Creation always finishes before this runs, so a container
            # created at all is found by name.
            await self._remove(raise_on_failure=False)
            raise
        return self

    async def _pull(self) -> None:
        """Pull the image if it is missing, or raise without ``pull_missing``.

        Cancelling a pull is safe: no container exists yet.
        """
        present = await _run([self.docker, "image", "inspect", self.image], timeout_seconds=_START_SECONDS)
        if present is None or present[0] != 0:
            if not self.pull_missing:
                detail = _decode(present[2])[-500:] if present is not None else "docker image inspect did not finish"
                raise SandboxError(f"the image {self.image} is not present; build or pull it first: {detail}")
            self._check(
                "pull", await _run([self.docker, "pull", "--quiet", self.image], timeout_seconds=_CREATE_SECONDS)
            )

    async def _create(self) -> None:
        """``docker create`` the container, finishing even if cancelled meanwhile.

        A ``docker run`` (or a ``docker create``) whose client is killed can still create
        the container after the removal by name has run, and a container that is created
        but never started is removed by neither ``--rm`` nor its ``sleep``. So creation,
        which takes seconds once the image is present, is waited out, and a cancellation
        is re-raised after it, when removal by name will find the container.
        """
        creation = asyncio.ensure_future(_run(self.create_argv(), timeout_seconds=_CREATE_SECONDS))
        if await _through_cancellation(creation):
            raise asyncio.CancelledError
        self._check("create", creation.result())

    def _check(self, step: str, result: tuple[int, bytes, bytes] | None) -> None:
        if result is None:
            raise SandboxError(f"docker {step} did not finish in time for {self.sandbox_id} ({self.image})")
        if result[0] != 0:
            raise SandboxError(
                f"docker {step} failed (exit={result[0]}) for {self.image}: {_decode(result[2])[-1000:]}"
            )

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        # A failed removal raises only when nothing else is on its way out, so it never hides the body's error.
        await self._remove(raise_on_failure=exc_type is None)

    async def _remove(self, *, raise_on_failure: bool) -> None:
        """``docker rm -f`` this container, and wait for it even through a cancellation.

        The removal runs as its own task behind ``asyncio.shield``: a cancellation that
        arrives meanwhile is held until the removal has finished, then re-raised.
        """
        removal = asyncio.ensure_future(
            _run([self.docker, "rm", "--force", self.sandbox_id], timeout_seconds=_REMOVE_SECONDS)
        )
        cancelled = await _through_cancellation(removal)
        failure: str | None = None
        if removal.cancelled():
            failure = "the removal itself was cancelled"
        elif (error := removal.exception()) is not None:
            failure = f"{type(error).__name__}: {error}"
        elif (result := removal.result()) is None:
            failure = f"docker rm did not finish in {_REMOVE_SECONDS:.0f}s"
        elif result[0] != 0:
            failure = f"docker rm failed (exit={result[0]}): {_decode(result[2])[-500:]}"
        if failure is not None:
            message = f"could not remove sandbox {self.sandbox_id}: {failure}"
            if raise_on_failure and not cancelled:
                raise SandboxError(message)
            _LOGGER.warning("%s", message)
        if cancelled:
            raise asyncio.CancelledError

    async def _exec(
        self,
        argv: Sequence[str],
        *,
        user: str,
        env: dict[str, str] | None,
        stdin: bytes | Path | None,
        timeout_seconds: float,
        workdir: str | None = None,
        max_output_bytes: int | None = None,
    ) -> tuple[int, str, str] | None:
        """``docker exec`` ``argv`` as ``user``. ``None`` means the client ran past ``timeout_seconds``."""
        result = await self._exec_split(
            argv,
            user=user,
            env=env,
            stdin=stdin,
            timeout_seconds=timeout_seconds,
            workdir=workdir,
            max_output_bytes=max_output_bytes,
        )
        if result is None:
            return None
        code, out, (before, after) = result
        return code, out, before + after

    async def _exec_split(
        self,
        argv: Sequence[str],
        *,
        user: str,
        env: dict[str, str] | None,
        stdin: bytes | Path | None,
        timeout_seconds: float,
        workdir: str | None,
        max_output_bytes: int | None,
    ) -> tuple[int, str, tuple[str, str]] | None:
        """``_exec``, with stderr split at the wrapper's line: what the CLI printed before it, and the command's."""
        env_path = _env_file(env) if env else None
        try:
            command = [self.docker, "exec", "--user", user]
            if stdin is not None:
                command.append("--interactive")
            if env_path is not None:
                command += ["--env-file", env_path]
            if workdir is not None:
                command += ["--workdir", workdir]
            result = await _run(
                [*command, self.sandbox_id, *_WRAPPER, *argv],
                stdin=stdin,
                timeout_seconds=timeout_seconds,
                max_output_bytes=max_output_bytes,
            )
        finally:
            if env_path is not None:
                os.unlink(env_path)
        if result is None:
            return None
        code, stdout, stderr = result
        out, err = _decode(stdout), _decode(stderr)
        parts = _split_started(err)
        if parts is None:
            raise SandboxError(f"docker exec failed in {self.sandbox_id} (exit={code}): {(err or out)[-1000:]}")
        return code, out, parts

    async def exec(
        self,
        cmd: str,
        *,
        user: str = "root",
        env: dict[str, str] | None = None,
        timeout: int = 120,
        check: bool = False,
        idempotent: bool = True,
    ) -> ExecResult:
        # coreutils reads a zero limit as no limit at all.
        if timeout <= 0:
            raise ValueError(f"timeout must be positive, not {timeout}")
        argv = ["timeout", "--kill-after", str(_KILL_AFTER_SECONDS), str(timeout), "bash", "-c", cmd]
        client_seconds = timeout + _KILL_AFTER_SECONDS + _CLIENT_GRACE_SECONDS
        started = time.monotonic()
        result = await self._exec(argv, user=user, env=env, stdin=None, timeout_seconds=client_seconds)
        # A command can exit 124 by itself; one that did so before its limit was not stopped.
        if result is None or (result[0] in _TIMED_OUT_CODES and time.monotonic() - started >= timeout):
            raise SandboxTimeoutError(f"exec ran past its {timeout}s limit in {self.sandbox_id}: {cmd[:120]}")
        code, out, err = result
        if check and code != 0:
            raise RuntimeError(f"docker exec failed (exit={code}): {cmd[:120]}\n{err[:400]}")
        return code, out, err

    async def exec_argv(
        self,
        argv: Sequence[str],
        *,
        env: dict[str, str],
        timeout_seconds: float,
        max_output_bytes: int,
        workdir: str,
        status_path: str,
        user: str = "root",
    ) -> ArgvResult:
        """Run ``argv`` as ``user`` in ``workdir``, not through a shell, keeping the end of its output.

        Each stream keeps its last ``max_output_bytes`` (stderr its start too). The
        limit is enforced in the container as :meth:`exec` enforces it, but a
        command past it is reported (``timed_out``) rather than raised. When ``argv[0]``
        names no file the command could start from, it is reported (``not_runnable``)
        and nothing runs. :class:`SandboxError` means Docker could not run it.

        ``status_path`` is a file in the container, not yet there, where the start
        script records a command it refused. Nothing the command starts may be able to
        create it: put it in a directory only ``user`` can write, and give each call
        its own. It is read, and removed, only when the command exits 127.
        """
        if timeout_seconds <= 0 or not argv:
            raise ValueError(f"exec_argv needs a command and a positive timeout, not {argv!r}, {timeout_seconds}")
        limit = repr(float(timeout_seconds))
        wrapped = ["timeout", "--kill-after", str(_KILL_AFTER_SECONDS), limit, "sh", "-c", _RESOLVE_SCRIPT]
        started = time.monotonic()
        result = await self._exec_split(
            [*wrapped, status_path, *argv],
            user=user,
            env=env,
            stdin=None,
            timeout_seconds=timeout_seconds + _KILL_AFTER_SECONDS + _CLIENT_GRACE_SECONDS,
            workdir=workdir,
            max_output_bytes=max_output_bytes,
        )
        if result is None:
            return ArgvResult(exit_code=-1, stdout="", stderr="", timed_out=True)
        code, out, (before, after) = result
        path = await self._refused(status_path, user) if code == _NOT_RUNNABLE_CODE else None
        if path is not None:
            return ArgvResult(exit_code=code, stdout=out, stderr=before + after, not_runnable=path)
        # A command can exit 124 by itself; one that did so before its limit was not stopped.
        timed_out = code in _TIMED_OUT_CODES and time.monotonic() - started >= timeout_seconds
        return ArgvResult(exit_code=code, stdout=out, stderr=before + after, timed_out=timed_out)

    async def _refused(self, status_path: str, user: str) -> str | None:
        """The path ``_RESOLVE_SCRIPT`` wrote to ``status_path``, removing the file, or ``None`` if it wrote none."""
        result = await self._exec(
            ["sh", "-c", _READ_STATUS_SCRIPT, "sh", status_path],
            user=user,
            env=None,
            stdin=None,
            timeout_seconds=_FILE_SECONDS,
        )
        if result is None:
            raise SandboxError(f"reading {status_path} did not finish in {_FILE_SECONDS:.0f}s")
        code, out, err = result
        if code == _NO_STATUS_CODE:
            return None
        if code != 0:
            raise SandboxError(f"cannot read {status_path} as {user} (exit={code}): {err[-500:]}")
        return out

    async def extract(self, archive: Path, directory: str) -> None:
        """Unpack the tar file ``archive`` from the host into ``directory``, as root, creating it.

        The files keep the archive's modes and belong to root. Like
        :meth:`write_file`, nothing is mounted.
        """
        result = await self._exec(
            ["sh", "-c", _EXTRACT_SCRIPT, "sh", directory],
            user="root",
            env=None,
            stdin=archive,
            timeout_seconds=_FILE_SECONDS,
        )
        if result is None:
            raise SandboxTimeoutError(f"unpacking into {directory} did not finish in {_FILE_SECONDS:.0f}s")
        if result[0] != 0:
            raise SandboxError(f"cannot unpack into {directory} (exit={result[0]}): {result[2][-500:]}")

    async def write_file(self, sandbox_path: str, content: str | bytes | Path, *, user: str = "root") -> None:
        """Write ``content`` to ``sandbox_path`` as ``user``, creating its directory.

        A host ``Path`` is streamed from disk, so a large tarball is never held in
        memory. Nothing is mounted, so this works where the container's host cannot
        see this machine's files (colima's VM, for one).
        """
        data = content.encode("utf-8") if isinstance(content, str) else content
        result = await self._exec(
            ["sh", "-c", _WRITE_SCRIPT, "sh", sandbox_path],
            user=user,
            env=None,
            stdin=data,
            timeout_seconds=_FILE_SECONDS,
        )
        if result is None:
            raise SandboxTimeoutError(f"writing {sandbox_path} did not finish in {_FILE_SECONDS:.0f}s")
        if result[0] != 0:
            raise SandboxError(f"cannot write {sandbox_path} as {user} (exit={result[0]}): {result[2][-500:]}")

    async def read_file(self, sandbox_path: str, *, user: str = "root") -> str:
        """The file's text, or ``""`` if it cannot be read: what slime's E2B sandbox returns."""
        try:
            result = await self._exec(
                ["cat", "--", sandbox_path], user=user, env=None, stdin=None, timeout_seconds=_FILE_SECONDS
            )
        except SandboxError as error:
            _LOGGER.warning("read_file(%s) in sandbox %s returned nothing: %s", sandbox_path, self.sandbox_id, error)
            return ""
        if result is None or result[0] != 0:
            return ""
        return result[1]
