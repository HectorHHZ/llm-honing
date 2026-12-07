"""An unprivileged enroot container on this machine as slime's agent ``Sandbox``.

:class:`~honing.backends.docker.sandbox.LocalContainerSandbox` needs a Docker daemon,
which clusters such as Orchard do not run. Enroot needs neither a daemon nor root: it
starts a container from a squashfs image in user and mount namespaces of its own.
:class:`EnrootSandbox` satisfies the same ``Sandbox`` protocol and the extras the
slime agent worker calls (``extract``), so slime's ``ClaudeCodeHarness`` runs unchanged.

Enroot maps one user only, the caller's own, and adds neither a pid nor a network
namespace: a process in a plain enroot container can signal every process of the same
user on the node (SGLang, the worker, other jobs) and reach the node's network. So the
container's command is ``unshare --pid --fork --net --mount-proc`` around a small init,
and every command after that enters those namespaces with ``nsenter`` from the host
(``enroot exec`` cannot enter a pid namespace of the container's own making). Inside,
the agent sees its own processes only, can signal nothing outside, and has a loopback
interface and nothing else.

Enroot maps one uid, the caller's, to ``root`` (``--root``): the init needs root in its
namespaces to create the pid and network namespaces and bring up their loopback. Commands
run as ``agent`` go one user namespace further down (``unshare --user``), where uid
:data:`AGENT_UID` is the caller again. So the agent reads and writes what root made in the
container, its files are the caller's on the host, and root in the container (the caller)
can still signal it, but it is not root: it has no capability over the container's mounts
(it cannot unmount the ``/dev/null`` bound over ``/dev/log`` or remount the root
read-write) or its network, and Claude Code's refusal to skip permissions as root does not
apply. The image's ``/etc/passwd`` gives ``agent`` uid 0, the only uid root can ``chown``
to (slime's ``chown -R agent:agent`` must succeed), and names :data:`AGENT_UID`
``honing-agent`` with ``agent``'s home, for the agent's own lookups.
The root filesystem is the image, read-only; the writable paths are size- and
file-capped tmpfs mounts (:class:`~honing.backends.docker.sandbox.Tmpfs`). There is no
memory or process cap: enroot does not delegate a cgroup. The caller's own job's limits
(Slurm's cgroup) are the only ones.

The one way out is :class:`UnixEgress`: a unix socket in a directory bound read-only
into the container, which the host side forwards to one TCP address. ``socat`` in the
container listens on ``127.0.0.1:<port>`` and connects to that socket, so the agent
calls ``http://127.0.0.1:<port>``. The image needs bash, coreutils, util-linux
(``unshare``, ``mkfifo``), ``ip`` (iproute2 or busybox) and socat.

Like :mod:`~honing.backends.docker.sandbox`, this module imports only the standard
library and that module.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shlex
import shutil
import signal
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

from honing.backends.docker.sandbox import (
    _KILL_AFTER_SECONDS,
    _TIMED_OUT_CODES,
    _WRAPPER,
    EXEC_GRACE_SECONDS,
    FILE_SECONDS,
    SandboxError,
    SandboxTimeoutError,
    Tmpfs,
    _decode,
    _run,
    _split_started,
    _through_cancellation,
)

_LOGGER = logging.getLogger(__name__)

ExecResult = tuple[int, str, str]

DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# Each user's HOME: slime runs as root or as the agent, and both are the one mapped uid.
HOMES: Mapping[str, str] = {"root": "/root", "agent": "/home/agent"}
# The agent's uid in its own user namespace, where it maps to the container's root (the caller on the host).
AGENT_UID = 1000
# Runs the rest of the command as AGENT_UID, in a user namespace below the container's.
AGENT_PREFIX = ("unshare", "--user", f"--map-user={AGENT_UID}", f"--map-group={AGENT_UID}")
# Where the egress socket's directory is bound in the container.
EGRESS_DIR = "/run/honing-egress"
EGRESS_SOCKET = "adapter.sock"
SHM = Tmpfs("/dev/shm", 64 * 2**20, 0o1777, 1024)
# The container's pid 1: it lives ``$1`` seconds, so a container whose owner was killed outright
# ends by itself. It has no child of its own (stop_agent kills everything else in the container,
# and a child the init restarts would never let it finish): it waits with ``read -t`` on a FIFO
# it holds open and has unlinked, so nothing else can write to it. ``$0`` is the sandbox's id,
# which is how the host finds this process.
INIT = (
    "mkfifo /dev/shm/.honing-init && exec 3<> /dev/shm/.honing-init && rm /dev/shm/.honing-init"
    ' && end=$((SECONDS + $1)) && while [ "$SECONDS" -lt "$end" ]; do read -r -t 5 -u 3 _; done'
)
# sockaddr_un holds 108 bytes on Linux and 104 on macOS, the terminating NUL included.
SOCKET_PATH_BYTES = 100
_READY_SECONDS = 60.0
_READY_POLL_SECONDS = 0.1
_STOP_SECONDS = 30.0
_STOP_AGENT_SECONDS = 30
_FORWARD_READY_SECONDS = 10.0
_WRITE_SCRIPT = 'mkdir -p -- "$(dirname -- "$1")" && cat > "$1"'
_EXTRACT_SCRIPT = 'mkdir -p -- "$1" && exec tar -x -f - -C "$1" --no-same-owner'
# A process's start time (field 22 of /proc/<pid>/stat, in clock ticks since boot) into $start, read with
# builtins. The command name (field 2) may hold spaces and parentheses, so the fields after its last ") " are split.
_START_TIME = """start_of() {
  start=
  read -r line < "/proc/$1/stat" 2>/dev/null || return 1
  rest=${line##*) }
  read -r -a fields <<< "$rest"
  start=${fields[19]}
}
"""
# Starts socat detached and prints its pid and start time: the pair names it even after the pid is reused.
_FORWARD_SCRIPT = _START_TIME + """setsid socat "$1" "$2" < /dev/null > /dev/null 2>&1 &
p=$!
start_of "$p" && echo "$p $start"
"""
# Kills every process in the container but pid 1 and this script's own (timeout, bash, its subshell),
# prints how many it signalled, then waits until only those are left. Zombies are dead already. The egress
# forwarder ($fwd_pid started at $fwd_start, set before this script) is killed too but not counted: the sandbox
# started it, not the agent, so the count means what Docker's ``pkill -u agent`` count means.
_STOP_SCRIPT = _START_TIME + """
keep() { [ "$1" = 1 ] || [ "$1" = "$$" ] || [ "$1" = "$PPID" ] || [ "$1" = "$BASHPID" ]; }
alive() {
  # Builtins only: a forked helper (awk, a subshell) would list itself and never let the list empty.
  for d in /proc/[0-9]*; do
    p=${d#/proc/}
    keep "$p" && continue
    read -r line < "$d/stat" 2>/dev/null || continue
    s=${line##*) }
    s=${s%% *}
    [ -n "$s" ] && [ "$s" != Z ] && echo "$p"
  done
}
n=0
for p in $(alive); do
  counted=1
  [ "$p" = "$fwd_pid" ] && start_of "$p" && [ "$start" = "$fwd_start" ] && counted=0
  kill -KILL "$p" 2>/dev/null && n=$((n + counted))
done
echo "$n"
for _ in $(seq 1 100); do [ -z "$(alive)" ] && exit 0; sleep 0.1; done
echo "left: $(alive | tr '\\n' ' ')" >&2
exit 1
"""


def _tmpfs_line(mount: Tmpfs) -> str:
    inodes = "" if mount.inodes is None else f",nr_inodes={mount.inodes}"
    return (
        f"tmpfs {mount.path} tmpfs "
        f"x-create=dir,rw,nosuid,nodev,size={mount.size_bytes}{inodes},mode={mount.mode:04o} 0 0"
    )


def enroot_config(tmpfs: Sequence[Tmpfs], egress_dir: Path | None) -> str:
    """The ``--conf`` script: one fstab line per tmpfs mount and, with egress, the socket's directory, read-only."""
    # enroot's system mounts bind the host's /dev/shm, which every process of the caller's shares; a private one.
    lines = [_tmpfs_line(mount) for mount in (*tmpfs, SHM)]
    # The minimal /dev still binds the host's syslog socket, which a pathname connect reaches from any
    # network namespace; /dev/null in its place.
    lines.append("/dev/null /dev/log none x-create=file,bind,ro,nosuid,nodev 0 0")
    if egress_dir is not None:
        if any(character.isspace() for character in str(egress_dir)):
            raise ValueError(f"the egress directory's path must not hold whitespace: {egress_dir}")
        lines.append(f"{egress_dir} {EGRESS_DIR} none x-create=dir,bind,ro,nosuid,nodev 0 0")
    body = "".join(f"  echo {_single_quoted(line)}\n" for line in lines)
    return f"mounts() {{\n{body}}}\n"


def _single_quoted(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def init_pid(proc: Path, sandbox_id: str) -> int | None:
    """The host pid of the container's pid 1: the init whose ``$0`` is ``sandbox_id``, first in its own pid namespace.

    ``None`` while it does not exist yet. ``NSpid`` lists the process's pid in each
    namespace from the host's down; the init is 1 in the innermost one. ``None`` too
    where there is no ``proc`` (not Linux).
    """
    if not proc.is_dir():
        return None
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
            status = (entry / "status").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if argv[:4] != [b"bash", b"-c", INIT.encode(), sandbox_id.encode()]:
            continue
        for line in status.splitlines():
            if line.startswith("NSpid:"):
                pids = line.split()[1:]
                if len(pids) >= 2 and pids[-1] == "1":
                    return int(entry.name)
    return None


def new_sandbox_id(name_prefix: str) -> str:
    """A fresh sandbox id: ``name_prefix``, then 33 characters. Its runtime directory is named after it."""
    return f"{name_prefix}-{uuid.uuid4().hex}"


def egress_socket_path(runtime_dir: Path, sandbox_id: str) -> Path:
    """Where the sandbox ``sandbox_id`` under ``runtime_dir`` serves its egress socket on the host."""
    return runtime_dir / sandbox_id / "egress" / EGRESS_SOCKET


def socket_path_problem(runtime_dir: Path, sandbox_id: str) -> str | None:
    """Why that socket cannot be bound (its path is past :data:`SOCKET_PATH_BYTES`), or ``None``."""
    socket = egress_socket_path(runtime_dir, sandbox_id)
    if len(os.fsencode(socket)) > SOCKET_PATH_BYTES:
        return f"the egress socket's path is longer than {SOCKET_PATH_BYTES} bytes: {socket}"
    return None


@dataclass(frozen=True)
class UnixEgress:
    """The sandbox's one way out: ``127.0.0.1:port`` inside forwards to ``target_host:target_port`` on the host.

    The sandbox serves a unix socket in its runtime directory from the worker's event
    loop, binds that directory read-only into the container at :data:`EGRESS_DIR`,
    and starts socat in the container to listen on ``port`` and connect to the socket.
    """

    target_host: str
    target_port: int
    port: int = 8080

    def __post_init__(self) -> None:
        for name, port in (("target_port", self.target_port), ("port", self.port)):
            if not 0 < port < 65536:
                raise ValueError(f"{name} must be a TCP port, not {port}")

    @property
    def url(self) -> str:
        """The adapter's URL from inside the sandbox."""
        return f"http://127.0.0.1:{self.port}"


class _Forwarder:
    """The host side of :class:`UnixEgress`: a unix socket server that pipes each connection to the target."""

    def __init__(self, egress: UnixEgress, socket_path: Path) -> None:
        self.egress = egress
        self.socket_path = socket_path
        self.server: asyncio.AbstractServer | None = None
        self.connections: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        self.socket_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.server = await asyncio.start_unix_server(self._serve, path=str(self.socket_path))

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self.connections.add(task)
        try:
            upstream_reader, upstream_writer = await asyncio.open_connection(
                self.egress.target_host, self.egress.target_port
            )
        except OSError as error:
            _LOGGER.warning(
                "the egress target %s:%s refused: %s", self.egress.target_host, self.egress.target_port, error
            )
            writer.close()
            self.connections.discard(task)
            return
        try:
            await asyncio.gather(_pipe(reader, upstream_writer), _pipe(upstream_reader, writer))
        finally:
            for side in (writer, upstream_writer):
                side.close()
            self.connections.discard(task)

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
        for task in list(self.connections):
            task.cancel()
        await asyncio.gather(*self.connections, return_exceptions=True)
        with contextlib.suppress(FileNotFoundError):
            self.socket_path.unlink()


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()
    except (ConnectionError, OSError):
        pass


class EnrootSandbox:
    """slime's ``Sandbox`` as an enroot container in namespaces of its own, removed on every way out.

    ``async with`` starts the container from ``image`` (a squashfs file) and removes it
    afterwards: on success, on an exception, and on cancellation. Its pid 1 lives
    ``lifetime_seconds``, so a container whose owner was killed outright ends then.
    ``runtime_dir`` holds enroot's per-container files and the egress socket, and goes
    with the container; put it on node-local disk.

    ``exec`` runs ``cmd`` under ``bash -c`` with ``HOME`` set for ``user``, in ``/``,
    inside coreutils ``timeout``. A command past its limit raises
    :class:`~honing.backends.docker.sandbox.SandboxTimeoutError`, as the Docker sandbox
    does; :class:`~honing.backends.docker.sandbox.SandboxError` means the command could
    not be run. ``env`` reaches the command through the environment, never the argv.
    """

    def __init__(
        self,
        image: Path,
        *,
        runtime_dir: Path,
        tmpfs: Sequence[Tmpfs] = (),
        egress: UnixEgress | None = None,
        environment: Mapping[str, str] | None = None,
        lifetime_seconds: int = 3600,
        name_prefix: str = "honing-sandbox",
        enroot: str = "enroot",
        nsenter: str = "nsenter",
        proc: Path = Path("/proc"),
    ) -> None:
        if lifetime_seconds <= 0:
            raise ValueError(f"lifetime_seconds must be positive, not {lifetime_seconds}")
        if len({mount.path for mount in (*tmpfs, SHM)}) != len(tmpfs) + 1:
            raise ValueError(f"two tmpfs mounts share a path: {tmpfs}")
        self.image = image
        self.tmpfs = tuple(tmpfs)
        self.egress = egress
        self.environment = dict(environment or {})
        self.lifetime_seconds = lifetime_seconds
        self.enroot = enroot
        self.nsenter = nsenter
        self.proc = proc
        self.sandbox_id = new_sandbox_id(name_prefix)
        self.directory = runtime_dir / self.sandbox_id
        self.egress_dir = egress_socket_path(runtime_dir, self.sandbox_id).parent
        if egress is not None and (problem := socket_path_problem(runtime_dir, self.sandbox_id)) is not None:
            raise ValueError(problem)
        self.init_pid: int | None = None
        self._holder: asyncio.subprocess.Process | None = None
        self._forwarder: _Forwarder | None = None
        # The egress forwarder's pid and start time in the container, once it runs.
        self._forwarder_process: tuple[str, str] | None = None
        self._entered = False

    def _enroot_env(self) -> dict[str, str]:
        paths = {
            "ENROOT_RUNTIME_PATH": "run",
            "ENROOT_TEMP_PATH": "tmp",
            "ENROOT_CACHE_PATH": "cache",
            "ENROOT_DATA_PATH": "data",
        }
        environment = {**os.environ, **{name: str(self.directory / sub) for name, sub in paths.items()}}
        # A minimal /dev, not the host's (GPUs included), and never the caller's home: its hook binds $HOME
        # whenever ENROOT_MOUNT_HOME is non-empty.
        environment["ENROOT_RESTRICT_DEV"] = "y"
        environment["ENROOT_MOUNT_HOME"] = ""
        return environment

    def start_argv(self) -> list[str]:
        """The ``enroot start`` command whose container holds the sandbox's namespaces."""
        return [
            self.enroot,
            "start",
            "--root",
            "--conf",
            str(self.directory / "enroot.conf"),
            str(self.image),
            "unshare",
            "--pid",
            "--fork",
            "--kill-child",
            "--net",
            "--mount-proc",
            "bash",
            "-c",
            INIT,
            self.sandbox_id,
            str(self.lifetime_seconds),
        ]

    def nsenter_argv(self) -> list[str]:
        """The prefix that runs a command inside the container's namespaces.

        Entering the mount namespace puts the command at the container's root, in ``/``.
        ``--root`` and ``--wd`` are left out: for a container started from a squashfs
        image, opening ``/proc/<pid>/root`` from the host is refused (EACCES, on Orchard).
        """
        if self.init_pid is None:
            raise SandboxError(f"sandbox {self.sandbox_id} is not running")
        return [
            self.nsenter,
            "--target",
            str(self.init_pid),
            "--user",
            "--mount",
            "--net",
            "--pid",
            "--preserve-credentials",
        ]

    async def __aenter__(self) -> EnrootSandbox:
        if self._entered:
            raise SandboxError(f"sandbox {self.sandbox_id} was already entered")
        self._entered = True
        try:
            await self._start()
            if self.egress is not None:
                await self._open_egress(self.egress)
        except BaseException:
            await self._remove(raise_on_failure=False)
            raise
        return self

    async def _start(self) -> None:
        if not self.image.is_file():
            raise SandboxError(f"the enroot image {self.image} is not a file; build it first")
        for sub in ("run", "tmp", "cache", "data"):
            (self.directory / sub).mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.egress is not None:
            # enroot binds it when the container starts, so it must exist; the socket comes after.
            self.egress_dir.mkdir(mode=0o700)
        config = enroot_config(self.tmpfs, None if self.egress is None else self.egress_dir)
        (self.directory / "enroot.conf").write_text(config, encoding="utf-8")
        log = (self.directory / "holder.log").open("wb")
        try:
            self._holder = await asyncio.create_subprocess_exec(
                *self.start_argv(),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                # In the caller's process group, not a session of its own: a worker killed with its group
                # (the runner's SIGKILL) takes enroot, its FUSE mounts and unshare with it, and unshare's
                # --kill-child then ends the container.
                env=self._enroot_env(),
            )
        finally:
            log.close()
        deadline = time.monotonic() + _READY_SECONDS
        while time.monotonic() < deadline:
            if self._holder.returncode is not None:
                raise SandboxError(
                    f"enroot start exited ({self._holder.returncode}) for {self.image}: {self._holder_log()}"
                )
            self.init_pid = init_pid(self.proc, self.sandbox_id)
            if self.init_pid is not None:
                # A new network namespace's loopback starts down, and 127.0.0.1 is then no usable address.
                code, _, err = await self.exec("ip link set lo up", timeout=30)
                if code != 0:
                    raise SandboxError(
                        f"cannot bring up the loopback in {self.sandbox_id} (exit {code}): {err[-500:]}"
                    )
                # Every agent command needs a user namespace of its own; say so here if the host refuses them.
                code, out, err = await self.exec("id -u", user="agent", timeout=30)
                if code != 0 or out.strip() != str(AGENT_UID):
                    raise SandboxError(
                        f"cannot run as uid {AGENT_UID} in a user namespace in {self.sandbox_id}"
                        f" (exit {code}): {(err or out)[-500:]}"
                    )
                return
            await asyncio.sleep(_READY_POLL_SECONDS)
        raise SandboxError(f"sandbox {self.sandbox_id} did not start in {_READY_SECONDS:.0f}s: {self._holder_log()}")

    def _holder_log(self) -> str:
        try:
            return (self.directory / "holder.log").read_text(encoding="utf-8", errors="replace")[-1000:]
        except OSError:
            return ""

    async def _open_egress(self, egress: UnixEgress) -> None:
        """Start the host side, then socat in the container, and wait until socat listens."""
        self._forwarder = _Forwarder(egress, self.egress_dir / EGRESS_SOCKET)
        await self._forwarder.start()
        code, _, err = await self.exec("command -v socat > /dev/null", timeout=30)
        if code != 0:
            raise SandboxError(f"the image {self.image} has no socat, which the sandbox's egress needs: {err[-200:]}")
        listen = f"TCP-LISTEN:{egress.port},bind=127.0.0.1,fork,reuseaddr"
        connect = f"UNIX-CONNECT:{EGRESS_DIR}/{EGRESS_SOCKET}"
        script = f"set -- {shlex.quote(listen)} {shlex.quote(connect)}\n{_FORWARD_SCRIPT}"
        code, out, err = await self.exec(script, timeout=30)
        started = out.split()
        if code != 0 or len(started) != 2 or not all(part.isdigit() for part in started):
            raise SandboxError(f"cannot start the egress forwarder in {self.sandbox_id}: {(err or out)[-500:]}")
        self._forwarder_process = (started[0], started[1])
        needle = f":{egress.port:04X} 00000000:0000 0A"
        deadline = time.monotonic() + _FORWARD_READY_SECONDS
        while time.monotonic() < deadline:
            code, _, _ = await self.exec(f"grep -q '{needle}' /proc/net/tcp", timeout=30)
            if code == 0:
                return
            await asyncio.sleep(_READY_POLL_SECONDS)
        raise SandboxError(
            f"the egress forwarder in {self.sandbox_id} did not listen in {_FORWARD_READY_SECONDS:.0f}s"
        )

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self._remove(raise_on_failure=exc_type is None)

    async def _remove(self, *, raise_on_failure: bool) -> None:
        """Kill the container's pid 1 (the kernel then kills the rest of its pid namespace), wait for enroot to
        unmount and exit, and remove the runtime directory, waiting for all of it even through a cancellation."""
        removal = asyncio.ensure_future(self._teardown())
        cancelled = await _through_cancellation(removal)
        failure: str | None = None
        if removal.cancelled():
            failure = "the removal itself was cancelled"
        elif (error := removal.exception()) is not None:
            failure = f"{type(error).__name__}: {error}"
        elif problem := removal.result():
            failure = problem
        if failure is not None:
            message = f"could not remove sandbox {self.sandbox_id}: {failure}"
            if raise_on_failure and not cancelled:
                raise SandboxError(message)
            _LOGGER.warning("%s", message)
        if cancelled:
            raise asyncio.CancelledError

    async def _teardown(self) -> str | None:
        problems = []
        if self._forwarder is not None:
            await self._forwarder.stop()
        holder = self._holder
        if holder is not None and holder.returncode is None:
            pid = self.init_pid or init_pid(self.proc, self.sandbox_id)
            if pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
            try:
                await asyncio.wait_for(holder.wait(), _STOP_SECONDS)
            except asyncio.TimeoutError:
                problems.append(f"enroot start did not exit in {_STOP_SECONDS:.0f}s; killed it")
                # The holder itself only: it shares the caller's process group, so a group kill would take the caller.
                with contextlib.suppress(ProcessLookupError):
                    holder.kill()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(holder.wait(), _STOP_SECONDS)
        try:
            await asyncio.to_thread(shutil.rmtree, self.directory)
        except FileNotFoundError:
            pass
        except OSError as error:
            problems.append(f"cannot remove {self.directory}: {error}")
        return "; ".join(problems) or None

    def _env(self, user: str, env: Mapping[str, str] | None) -> dict[str, str]:
        if user not in HOMES:
            raise ValueError(f"the sandbox knows only the users {sorted(HOMES)}, not {user!r}")
        return {"PATH": DEFAULT_PATH, "HOME": HOMES[user], **self.environment, **(env or {})}

    async def _exec(
        self,
        argv: Sequence[str],
        *,
        user: str,
        env: Mapping[str, str] | None,
        stdin: bytes | Path | None,
        timeout_seconds: float,
    ) -> tuple[int, str, str] | None:
        """Run ``argv`` in the container. ``None`` means ``nsenter`` ran past ``timeout_seconds``."""
        prefix = AGENT_PREFIX if user == "agent" else ()
        result = await _run(
            [*self.nsenter_argv(), *_WRAPPER, *prefix, *argv],
            stdin=stdin,
            timeout_seconds=timeout_seconds,
            env=self._env(user, env),
        )
        if result is None:
            return None
        code, stdout, stderr = result
        out, err = _decode(stdout), _decode(stderr)
        parts = _split_started(err)
        if parts is None:
            raise SandboxError(f"nsenter failed for {self.sandbox_id} (exit={code}): {(err or out)[-1000:]}")
        return code, out, parts[0] + parts[1]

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
        if timeout <= 0:
            raise ValueError(f"timeout must be positive, not {timeout}")
        argv = ["timeout", "--kill-after", str(_KILL_AFTER_SECONDS), str(timeout), "bash", "-c", cmd]
        started = time.monotonic()
        result = await self._exec(argv, user=user, env=env, stdin=None, timeout_seconds=timeout + EXEC_GRACE_SECONDS)
        if result is None or (result[0] in _TIMED_OUT_CODES and time.monotonic() - started >= timeout):
            raise SandboxTimeoutError(f"exec ran past its {timeout}s limit in {self.sandbox_id}: {cmd[:120]}")
        code, out, err = result
        if check and code != 0:
            raise RuntimeError(f"enroot exec failed (exit={code}): {cmd[:120]}\n{err[:400]}")
        return code, out, err

    async def extract(self, archive: Path, directory: str) -> None:
        """Unpack the tar file ``archive`` from the host into ``directory``, creating it."""
        result = await self._exec(
            ["sh", "-c", _EXTRACT_SCRIPT, "sh", directory],
            user="root",
            env=None,
            stdin=archive,
            timeout_seconds=FILE_SECONDS,
        )
        if result is None:
            raise SandboxTimeoutError(f"unpacking into {directory} did not finish in {FILE_SECONDS:.0f}s")
        if result[0] != 0:
            raise SandboxError(f"cannot unpack into {directory} (exit={result[0]}): {result[2][-500:]}")

    async def write_file(self, sandbox_path: str, content: str | bytes | Path, *, user: str = "root") -> None:
        data = content.encode("utf-8") if isinstance(content, str) else content
        result = await self._exec(
            ["sh", "-c", _WRITE_SCRIPT, "sh", sandbox_path],
            user=user,
            env=None,
            stdin=data,
            timeout_seconds=FILE_SECONDS,
        )
        if result is None:
            raise SandboxTimeoutError(f"writing {sandbox_path} did not finish in {FILE_SECONDS:.0f}s")
        if result[0] != 0:
            raise SandboxError(f"cannot write {sandbox_path} (exit={result[0]}): {result[2][-500:]}")

    async def read_file(self, sandbox_path: str, *, user: str = "root") -> str:
        """The file's text, or ``""`` if it cannot be read: what slime's E2B sandbox returns."""
        try:
            result = await self._exec(
                ["cat", "--", sandbox_path], user=user, env=None, stdin=None, timeout_seconds=FILE_SECONDS
            )
        except SandboxError as error:
            _LOGGER.warning("read_file(%s) in sandbox %s returned nothing: %s", sandbox_path, self.sandbox_id, error)
            return ""
        if result is None or result[0] != 0:
            return ""
        return result[1]

    async def stop_agent(self) -> int:
        """Kill every process in the container but its pid 1, and wait until they are gone.

        Returns how many of the agent's were signalled: the egress forwarder, which the
        sandbox started, is killed too but not counted, as Docker's proxy is in another
        container. The worker calls this instead of ``pkill -u agent``: every process in the
        container is the caller's uid on the host, so that would match the container's pid 1,
        and in a container without a pid namespace, every process of the caller's.
        """
        pid, start = self._forwarder_process or ("", "")
        script = f"fwd_pid={pid} fwd_start={start}\n{_STOP_SCRIPT}"
        code, out, err = await self.exec(script, timeout=_STOP_AGENT_SECONDS)
        if code != 0:
            raise SandboxError(f"the agent's processes outlived kill in {self.sandbox_id}: {err.strip()[-200:]}")
        try:
            return int(out.strip().splitlines()[0])
        except (IndexError, ValueError):
            raise SandboxError(f"stopping the agent in {self.sandbox_id} printed {out[-200:]!r}") from None
