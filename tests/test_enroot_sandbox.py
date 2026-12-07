"""EnrootSandbox: slime's agent ``Sandbox`` as an unprivileged enroot container.

Unit tests cover the pure pieces (the ``--conf`` script, finding the container's pid 1).
Functional tests drive the sandbox against ``tests/fakes/enroot_cli.py``, which stands in for
``enroot`` and ``nsenter`` on any OS. Integration tests start real containers; they need enroot,
``nsenter`` and an image (``HONING_ENROOT_TEST_IMAGE``, a squashfs file with bash, coreutils,
util-linux and socat), and skip without them unless ``HONING_REQUIRE_ENROOT=1``.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from honing.backends.docker.sandbox import SandboxError, SandboxTimeoutError, Tmpfs
from honing.backends.enroot.sandbox import (
    AGENT_PREFIX,
    AGENT_UID,
    EGRESS_DIR,
    SHM,
    EnrootSandbox,
    UnixEgress,
    _Forwarder,
    enroot_config,
    init_pid,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE = REPO_ROOT / "tests" / "fakes" / "enroot_cli.py"
TIMEOUT = REPO_ROOT / "tests" / "fakes" / "timeout_cli.py"


# --- unit ---------------------------------------------------------------------------------------------------------


@pytest.mark.unit
def test_the_config_mounts_each_tmpfs_with_its_caps_and_a_private_dev_shm() -> None:
    config = enroot_config([Tmpfs("/workspace", 2**20, 0o755, 100), Tmpfs("/tmp", 4096, 0o1777)], None)
    assert "tmpfs /workspace tmpfs x-create=dir,rw,nosuid,nodev,size=1048576,nr_inodes=100,mode=0755 0 0" in config
    assert "tmpfs /tmp tmpfs x-create=dir,rw,nosuid,nodev,size=4096,mode=1777 0 0" in config
    assert f"tmpfs {SHM.path} tmpfs" in config
    assert config.startswith("mounts() {\n") and config.endswith("}\n")
    assert "/dev/null /dev/log none x-create=file,bind,ro" in config
    assert config.count("bind") == 1


@pytest.mark.unit
def test_the_config_binds_the_egress_directory_read_only() -> None:
    config = enroot_config([], Path("/tmp/x/egress"))
    assert f"/tmp/x/egress {EGRESS_DIR} none x-create=dir,bind,ro,nosuid,nodev 0 0" in config


@pytest.mark.unit
def test_the_config_refuses_an_egress_path_with_whitespace() -> None:
    with pytest.raises(ValueError, match="whitespace"):
        enroot_config([], Path("/tmp/a b"))


def _proc_entry(proc: Path, pid: int, argv: list[bytes], nspid: str) -> None:
    entry = proc / str(pid)
    entry.mkdir(parents=True)
    (entry / "cmdline").write_bytes(b"\0".join(argv) + b"\0")
    (entry / "status").write_text(f"Name:\tbash\nNSpid:\t{nspid}\n", encoding="utf-8")


@pytest.mark.unit
def test_init_pid_is_the_init_that_is_pid_1_in_its_own_namespace(tmp_path: Path) -> None:
    from honing.backends.enroot.sandbox import INIT

    script = INIT.encode()
    _proc_entry(tmp_path, 10, [b"bash", b"-c", script, b"other-id", b"60"], "10\t1")
    _proc_entry(tmp_path, 11, [b"bash", b"-c", script, b"my-id", b"60"], "11")  # not in a namespace of its own
    _proc_entry(tmp_path, 12, [b"sleep", b"my-id"], "12\t1")
    (tmp_path / "self").mkdir()
    assert init_pid(tmp_path, "my-id") is None
    _proc_entry(tmp_path, 13, [b"bash", b"-c", script, b"my-id", b"60"], "13\t7\t1")
    assert init_pid(tmp_path, "my-id") == 13


@pytest.mark.unit
def test_init_pid_finds_nothing_where_there_is_no_proc(tmp_path: Path) -> None:
    assert init_pid(tmp_path / "absent", "my-id") is None


@pytest.mark.unit
def test_the_sandbox_refuses_bad_settings(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="lifetime"):
        EnrootSandbox(tmp_path / "i.sqsh", runtime_dir=tmp_path, lifetime_seconds=0)
    with pytest.raises(ValueError, match="share a path"):
        EnrootSandbox(tmp_path / "i.sqsh", runtime_dir=tmp_path, tmpfs=[Tmpfs("/dev/shm", 10)])
    with pytest.raises(ValueError, match="TCP port"):
        UnixEgress("127.0.0.1", 0)
    with pytest.raises(ValueError, match="longer than 100 bytes"):
        EnrootSandbox(tmp_path / "i.sqsh", runtime_dir=tmp_path / ("d" * 80), egress=UnixEgress("127.0.0.1", 9))


@pytest.mark.unit
def test_the_egress_url_is_the_sandbox_loopback() -> None:
    assert UnixEgress("127.0.0.1", 9000, port=8123).url == "http://127.0.0.1:8123"


@pytest.mark.unit
def test_the_start_command_puts_the_init_in_new_pid_and_network_namespaces(tmp_path: Path) -> None:
    sandbox = EnrootSandbox(tmp_path / "i.sqsh", runtime_dir=tmp_path, lifetime_seconds=42)
    argv = sandbox.start_argv()
    assert argv[:3] == ["enroot", "start", "--root"]
    assert "--rw" not in argv
    unshare = argv.index("unshare")
    assert argv[unshare - 1] == str(tmp_path / "i.sqsh")
    assert argv[unshare + 1 : unshare + 6] == ["--pid", "--fork", "--kill-child", "--net", "--mount-proc"]
    assert argv[-2:] == [sandbox.sandbox_id, "42"]


@pytest.mark.unit
def test_nsenter_needs_a_running_sandbox(tmp_path: Path) -> None:
    sandbox = EnrootSandbox(tmp_path / "i.sqsh", runtime_dir=tmp_path)
    with pytest.raises(SandboxError, match="not running"):
        sandbox.nsenter_argv()
    sandbox.init_pid = 77
    argv = sandbox.nsenter_argv()
    assert argv[:3] == ["nsenter", "--target", "77"]
    assert {"--user", "--mount", "--net", "--pid", "--preserve-credentials"} <= set(argv)


# --- functional, against the fake CLIs ----------------------------------------------------------------------------


@pytest.fixture
def short_dir() -> Iterator[Path]:
    """A runtime directory with a short path: a unix socket's path is limited to about 100 bytes."""
    path = Path(tempfile.mkdtemp(prefix="hes-", dir="/tmp"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., EnrootSandbox]:
    """A sandbox wired to the fake ``enroot`` and ``nsenter``; keyword arguments go to EnrootSandbox."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    timeout_bin = tmp_path / "timeout-bin"
    timeout_bin.mkdir()
    shim = timeout_bin / "timeout"
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{TIMEOUT}" "$@"\n')
    shim.chmod(0o755)
    proc = tmp_path / "proc"
    proc.mkdir()
    image = tmp_path / "image.sqsh"
    image.write_bytes(b"hsqs")
    settings = {
        "FAKE_ENROOT_LOG": str(tmp_path / "calls.log"),
        "FAKE_ENROOT_FILE": str(tmp_path / "behaviour.json"),
        "FAKE_PROC": str(proc),
        "FAKE_TIMEOUT_BIN": str(timeout_bin),
        "FAKE_ENROOT_ENV_KEYS": "SESSION_TOKEN,GIT_CONFIG_SYSTEM",
    }
    exports = "".join(f"export {name}='{value}'\n" for name, value in settings.items())
    for tool in ("enroot", "nsenter"):
        shim = bin_dir / tool
        shim.write_text(f'#!/bin/sh\n{exports}exec "{sys.executable}" "{FAKE}" {tool} "$@"\n')
        shim.chmod(0o755)
    for name, value in settings.items():
        monkeypatch.setenv(name, value)

    def make(runtime_dir: Path | None = None, **kwargs: object) -> EnrootSandbox:
        return EnrootSandbox(
            image,
            runtime_dir=runtime_dir or tmp_path / "runtime",
            enroot=str(bin_dir / "enroot"),
            nsenter=str(bin_dir / "nsenter"),
            proc=proc,
            lifetime_seconds=60,
            **kwargs,  # type: ignore[arg-type]
        )

    return make


def _behave(behaviour: dict[str, object]) -> None:
    Path(os.environ["FAKE_ENROOT_FILE"]).write_text(json.dumps(behaviour), encoding="utf-8")


def _calls(tool: str) -> list[dict[str, object]]:
    log = Path(os.environ["FAKE_ENROOT_LOG"])
    lines = log.read_text(encoding="utf-8").splitlines() if log.is_file() else []
    return [entry for entry in map(json.loads, lines) if entry["tool"] == tool]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); the sandbox reaped its holder, so a live pid here is a real process.
    return True


@pytest.mark.functional
def test_a_sandbox_runs_commands_in_the_containers_namespaces_and_goes_on_exit(
    fake: Callable[..., EnrootSandbox],
) -> None:
    sandbox = fake(environment={"GIT_CONFIG_SYSTEM": "/run/honing/gitconfig"})

    async def scenario() -> tuple[int, tuple[int, str, str]]:
        async with sandbox:
            assert sandbox.init_pid is not None
            return sandbox.init_pid, await sandbox.exec("echo out; echo err >&2; exit 3", user="agent")

    pid, (code, out, err) = asyncio.run(scenario())
    assert (code, out, err) == (3, "out\n", "err\n")
    (start,) = _calls("enroot")
    env = start["env"]
    assert isinstance(env, dict)
    assert env["ENROOT_RESTRICT_DEV"] == "y" and env["ENROOT_MOUNT_HOME"] == ""
    for name in ("ENROOT_RUNTIME_PATH", "ENROOT_TEMP_PATH", "ENROOT_CACHE_PATH", "ENROOT_DATA_PATH"):
        assert env[name].startswith(str(sandbox.directory))
    entered = _calls("nsenter")[-1]
    assert entered["argv"][:2] == ["--target", str(pid)]  # type: ignore[index]
    assert entered["env"] == {
        "HOME": "/home/agent",
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "GIT_CONFIG_SYSTEM": "/run/honing/gitconfig",
    }
    assert not _alive(pid), "the container's init outlived the sandbox"
    assert not sandbox.directory.exists()


@pytest.mark.functional
def test_a_commands_environment_never_reaches_the_argv(fake: Callable[..., EnrootSandbox]) -> None:
    sandbox = fake()

    async def scenario() -> str:
        async with sandbox:
            _, out, _ = await sandbox.exec('printf %s "$SESSION_TOKEN"', env={"SESSION_TOKEN": "s3cret"})
            return out

    assert asyncio.run(scenario()) == "s3cret"
    for call in _calls("nsenter") + _calls("enroot"):
        assert "s3cret" not in json.dumps(call["argv"])


@pytest.mark.functional
def test_files_go_in_and_come_out(fake: Callable[..., EnrootSandbox], tmp_path: Path) -> None:
    sandbox = fake()
    target = tmp_path / "inside" / "deep" / "file.txt"

    async def scenario() -> tuple[str, str]:
        async with sandbox:
            await sandbox.write_file(str(target), "hello\n")
            return await sandbox.read_file(str(target)), await sandbox.read_file(str(tmp_path / "missing"))

    assert asyncio.run(scenario()) == ("hello\n", "")


@pytest.mark.functional
def test_a_command_past_its_limit_raises_and_the_sandbox_still_goes(fake: Callable[..., EnrootSandbox]) -> None:
    sandbox = fake()

    async def scenario() -> None:
        async with sandbox:
            await sandbox.exec("sleep 30", timeout=1)

    with pytest.raises(SandboxTimeoutError, match="past its 1s limit"):
        asyncio.run(scenario())
    assert not sandbox.directory.exists()


@pytest.mark.functional
def test_an_unknown_user_is_refused(fake: Callable[..., EnrootSandbox]) -> None:
    sandbox = fake()

    async def scenario() -> None:
        async with sandbox:
            await sandbox.exec("true", user="nobody")

    with pytest.raises(ValueError, match="only the users"):
        asyncio.run(scenario())


@pytest.mark.functional
def test_a_missing_image_raises_before_anything_starts(fake: Callable[..., EnrootSandbox], tmp_path: Path) -> None:
    sandbox = fake()
    sandbox.image = tmp_path / "absent.sqsh"
    with pytest.raises(SandboxError, match="not a file"):
        asyncio.run(sandbox.__aenter__())
    assert _calls("enroot") == []
    assert not sandbox.directory.exists()


@pytest.mark.functional
def test_enroot_failing_to_start_raises_with_its_output(
    fake: Callable[..., EnrootSandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    _behave({"start_exit": 1, "start_stderr": "enroot: no such image\n"})
    sandbox = fake()
    with pytest.raises(SandboxError, match=r"enroot start exited \(1\).*no such image"):
        asyncio.run(sandbox.__aenter__())
    assert not sandbox.directory.exists()


@pytest.mark.functional
def test_nsenter_failing_is_a_sandbox_error_not_the_commands_exit(
    fake: Callable[..., EnrootSandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = fake()

    async def scenario() -> None:
        async with sandbox:
            _behave({"nsenter_fail": True})
            await sandbox.exec("true")

    with pytest.raises(SandboxError, match=r"nsenter failed.*cannot open"):
        asyncio.run(scenario())
    assert not sandbox.directory.exists()


@pytest.mark.functional
def test_a_cancelled_sandbox_still_kills_its_init_and_removes_its_files(fake: Callable[..., EnrootSandbox]) -> None:
    sandbox = fake()
    started = asyncio.Event()

    async def body() -> None:
        async with sandbox:
            started.set()
            await asyncio.sleep(60)

    async def scenario() -> int:
        task = asyncio.ensure_future(body())
        # A sandbox that fails to start ends the task before it is ever entered: fail on that, don't wait forever.
        await asyncio.wait({task, asyncio.ensure_future(started.wait())}, return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            task.result()
        assert sandbox.init_pid is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return sandbox.init_pid

    pid = asyncio.run(scenario())
    assert not _alive(pid)
    assert not sandbox.directory.exists()


@pytest.mark.functional
def test_an_enroot_that_outlives_its_container_is_killed_alone(
    fake: Callable[..., EnrootSandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    import honing.backends.enroot.sandbox as module

    monkeypatch.setattr(module, "_STOP_SECONDS", 1.0)
    _behave({"linger": True})
    sandbox = fake()
    holder: list[asyncio.subprocess.Process] = []

    async def scenario() -> None:
        async with sandbox:
            assert sandbox._holder is not None
            holder.append(sandbox._holder)

    # The holder shares this process's group: a group kill would end the test run here.
    with pytest.raises(SandboxError, match="did not exit in 1s; killed it"):
        asyncio.run(scenario())
    assert holder[0].returncode is not None
    assert not sandbox.directory.exists()


@pytest.mark.functional
def test_stop_agent_reports_how_many_it_killed(
    fake: Callable[..., EnrootSandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = fake()

    async def scenario() -> int:
        async with sandbox:
            _behave({"stop_stdout": "4\n"})
            return await sandbox.stop_agent()

    assert asyncio.run(scenario()) == 4


@pytest.mark.functional
@pytest.mark.parametrize(
    ("behaviour", "match"),
    [
        ({"stop_exit": 1, "stop_stderr": "left: 12 13"}, "outlived kill.*left: 12 13"),
        ({"stop_stdout": "oops"}, "printed 'oops'"),
    ],
)
def test_stop_agent_raises_when_processes_survive_or_its_output_is_garbled(
    fake: Callable[..., EnrootSandbox], monkeypatch: pytest.MonkeyPatch, behaviour: dict[str, object], match: str
) -> None:
    sandbox = fake()

    async def scenario() -> None:
        async with sandbox:
            _behave(behaviour)
            await sandbox.stop_agent()

    with pytest.raises(SandboxError, match=match):
        asyncio.run(scenario())


@pytest.mark.functional
def test_agent_commands_run_in_a_user_namespace_of_their_own_and_roots_do_not(
    fake: Callable[..., EnrootSandbox], tmp_path: Path
) -> None:
    sandbox = fake()
    target = str(tmp_path / "agent-file")  # the fake runs commands on this machine

    async def scenario() -> None:
        async with sandbox:
            await sandbox.exec("echo as-agent", user="agent")
            await sandbox.write_file(target, "x", user="agent")
            await sandbox.exec("echo as-root")

    asyncio.run(scenario())

    def after_wrapper(needle: str) -> list[str]:
        (call,) = [entry for entry in _calls("nsenter") if any(needle in item for item in entry["argv"])]
        argv = call["argv"]
        return argv[argv.index("--preserve-credentials") + 5 :]  # type: ignore[union-attr,no-any-return]

    assert after_wrapper("echo as-agent")[: len(AGENT_PREFIX)] == list(AGENT_PREFIX)
    assert after_wrapper(target)[: len(AGENT_PREFIX)] == list(AGENT_PREFIX)
    assert after_wrapper("echo as-root")[0] == "timeout"
    assert AGENT_PREFIX == ("unshare", "--user", "--map-user=1000", "--map-group=1000")


@pytest.mark.functional
@pytest.mark.parametrize(
    "behaviour", [{"agent_uid_exit": 1, "agent_uid": "unshare: unshare failed"}, {"agent_uid": "0"}]
)
def test_a_host_that_cannot_run_the_agent_in_its_own_user_namespace_fails_the_start(
    fake: Callable[..., EnrootSandbox], behaviour: dict[str, object]
) -> None:
    sandbox = fake()
    _behave(behaviour)

    async def scenario() -> None:
        async with sandbox:
            pass

    with pytest.raises(SandboxError, match=f"cannot run as uid {AGENT_UID} in a user namespace"):
        asyncio.run(scenario())
    assert not sandbox.directory.exists()


@pytest.mark.functional
def test_stop_agent_tells_the_script_which_process_is_the_egress_forwarder(
    fake: Callable[..., EnrootSandbox],
) -> None:
    sandbox = fake()

    async def scenario() -> None:
        async with sandbox:
            await sandbox.stop_agent()
            sandbox._forwarder_process = ("12", "345")
            await sandbox.stop_agent()

    asyncio.run(scenario())
    scripts = [
        item for entry in _calls("nsenter") for item in entry["argv"] if "kill -KILL" in item  # type: ignore[union-attr]
    ]
    assert [script.splitlines()[0] for script in scripts] == ["fwd_pid= fwd_start=", "fwd_pid=12 fwd_start=345"]


@pytest.mark.functional
def test_the_host_side_of_the_egress_pipes_both_ways_and_cleans_up(short_dir: Path) -> None:
    async def scenario() -> bytes:
        async def echo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            data = await reader.read(100)
            writer.write(b"echo:" + data)
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(echo, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        socket_path = short_dir / "egress" / "adapter.sock"
        forwarder = _Forwarder(UnixEgress("127.0.0.1", port), socket_path)
        await forwarder.start()
        try:
            reader, writer = await asyncio.open_unix_connection(str(socket_path))
            writer.write(b"ping")
            await writer.drain()
            reply = await reader.read(100)
            writer.close()
        finally:
            await forwarder.stop()
            server.close()
            await server.wait_closed()
        assert not socket_path.exists()
        return reply

    assert asyncio.run(scenario()) == b"echo:ping"


@pytest.mark.functional
def test_the_egress_closes_a_connection_when_its_target_refuses(short_dir: Path) -> None:
    async def scenario() -> bytes:
        probe = await asyncio.start_server(lambda r, w: None, "127.0.0.1", 0)
        port = probe.sockets[0].getsockname()[1]
        probe.close()
        await probe.wait_closed()
        socket_path = short_dir / "adapter.sock"
        forwarder = _Forwarder(UnixEgress("127.0.0.1", port), socket_path)
        await forwarder.start()
        try:
            reader, writer = await asyncio.open_unix_connection(str(socket_path))
            reply = await reader.read(100)
            writer.close()
        finally:
            await forwarder.stop()
        return reply

    assert asyncio.run(scenario()) == b""


# --- integration, against real enroot -----------------------------------------------------------------------------


def _real_enroot() -> Path:
    image = os.environ.get("HONING_ENROOT_TEST_IMAGE", "")
    missing = [tool for tool in ("enroot", "nsenter") if shutil.which(tool) is None]
    if not sys.platform.startswith("linux"):
        missing.append("Linux")
    if not image or not Path(image).is_file():
        missing.append("HONING_ENROOT_TEST_IMAGE")
    if missing:
        if os.environ.get("HONING_REQUIRE_ENROOT") == "1":
            pytest.fail(f"HONING_REQUIRE_ENROOT=1 but missing: {', '.join(missing)}")
        pytest.skip(f"needs {', '.join(missing)}")
    return Path(image)


def _real(short_dir: Path, **kwargs: object) -> EnrootSandbox:
    return EnrootSandbox(_real_enroot(), runtime_dir=short_dir, lifetime_seconds=300, **kwargs)  # type: ignore[arg-type]


@pytest.mark.integration
def test_the_agent_cannot_signal_or_see_host_processes(short_dir: Path) -> None:
    sandbox = _real(short_dir)

    async def scenario() -> str:
        async with sandbox:
            _, out, _ = await sandbox.exec(
                f"kill -0 {os.getpid()} 2>/dev/null && echo SIGNALLED; ls /proc | grep -c '^[0-9]'"
            )
            return out

    out = asyncio.run(scenario())
    assert "SIGNALLED" not in out
    assert int(out.split()[-1]) < 10, f"the sandbox sees the host's processes: {out}"


@pytest.mark.integration
def test_the_agent_has_no_network_but_loopback(short_dir: Path) -> None:
    sandbox = _real(short_dir)

    async def scenario() -> str:
        async with sandbox:
            # /proc/net follows the network namespace; /sys is the host's, bound read-only, so not /sys/class/net.
            _, out, _ = await sandbox.exec("tail -n +3 /proc/net/dev | cut -d: -f1")
            return out

    assert asyncio.run(scenario()).split() == ["lo"]


@pytest.mark.integration
def test_the_root_is_read_only_and_the_tmpfs_mounts_are_capped(short_dir: Path) -> None:
    sandbox = _real(short_dir, tmpfs=[Tmpfs("/workspace", 2**20, 0o755, 50)])

    async def scenario() -> tuple[str, str, str]:
        async with sandbox:
            _, root, _ = await sandbox.exec("touch /etc/x 2>&1 || true")
            _, size, _ = await sandbox.exec(
                "head -c 2097152 /dev/zero > /workspace/big 2>/dev/null; stat -c %s /workspace/big"
            )
            _, files, _ = await sandbox.exec(
                "i=0; while [ $i -lt 100 ]; do touch /workspace/f$i 2>/dev/null || break; i=$((i+1)); done; echo $i"
            )
            return root, size, files

    root, size, files = asyncio.run(scenario())
    assert "Read-only file system" in root
    assert int(size) <= 2**20
    assert int(files) < 50


@pytest.mark.integration
def test_stop_agent_kills_every_process_but_init_and_nothing_outside(short_dir: Path) -> None:
    sandbox = _real(short_dir)
    # Not through asyncio: its loop kills a child it started when the loop closes.
    outside = subprocess.Popen(["sleep", "300"], start_new_session=True)

    async def scenario() -> tuple[int, str]:
        async with sandbox:
            quiet = "< /dev/null > /dev/null 2>&1"
            await sandbox.exec(f"setsid sleep 300 {quiet} & sleep 300 {quiet} &")
            killed = await sandbox.stop_agent()
            # Each process's comm, read with builtins so the listing adds no process of its own.
            _, left, _ = await sandbox.exec(
                'for d in /proc/[0-9]*; do read -r line < "$d/stat" && echo "${d#/proc/} $line"; done'
            )
            return killed, left

    try:
        killed, left = asyncio.run(scenario())
        assert killed == 2
        # The init reaps nothing while it waits, so a killed orphan stays a zombie (Z) until the container goes.
        running = [line for line in left.splitlines() if line.split()[3] != "Z"]
        assert not any("(sleep)" in line for line in running), left
        assert left.startswith("1 1 (bash)"), left
        assert outside.poll() is None, "a process outside the sandbox was killed"
    finally:
        outside.kill()
        outside.wait()


@pytest.mark.integration
def test_stop_agent_counts_the_agents_processes_not_the_egress_forwarder(short_dir: Path) -> None:
    sandbox = _real(short_dir, egress=UnixEgress("127.0.0.1", 9))
    stat = 'for d in /proc/[0-9]*; do read -r line < "$d/stat" && echo "$line"; done'

    async def scenario() -> tuple[int, str, str, tuple[str, str] | None, str]:
        async with sandbox:
            quiet = "< /dev/null > /dev/null 2>&1"
            await sandbox.exec(f"setsid sleep 300 {quiet} & sleep 300 {quiet} &", user="agent")
            _, before, _ = await sandbox.exec(stat)
            recorded = sandbox._forwarder_process
            # socat's comm has no space, so field 22 of its stat line is its start time.
            _, start, _ = await sandbox.exec(f"cut -d' ' -f22 /proc/{recorded[0] if recorded else 0}/stat")
            killed = await sandbox.stop_agent()
            _, after, _ = await sandbox.exec(stat)
            return killed, before, after, recorded, start.strip()

    killed, before, after, recorded, start = asyncio.run(scenario())
    assert "(socat)" in before
    assert recorded is not None and recorded[1] == start and int(start) > 0, (recorded, start)
    assert killed == 2, before
    # The forwarder is killed with the rest; only its zombie (Z) may be left.
    assert not [line for line in after.splitlines() if "(socat)" in line and line.split()[2] != "Z"], after


@pytest.mark.integration
def test_a_process_on_the_forwarders_pid_that_started_later_is_counted(short_dir: Path) -> None:
    # As one would be after the agent killed the forwarder and the pid came round again.
    sandbox = _real(short_dir, egress=UnixEgress("127.0.0.1", 9))

    async def scenario() -> int:
        async with sandbox:
            assert sandbox._forwarder_process is not None
            sandbox._forwarder_process = (sandbox._forwarder_process[0], "1")
            return await sandbox.stop_agent()

    assert asyncio.run(scenario()) == 1


@pytest.mark.integration
def test_the_agent_is_not_root_and_cannot_undo_the_sandboxs_mounts(short_dir: Path) -> None:
    sandbox = _real(short_dir, tmpfs=[Tmpfs("/tmp", 2**20, 0o1777)])
    attempts = (
        "id -u; umount /dev/log && echo UNMOUNTED; mount -o remount,rw / && echo REMOUNTED;"
        " ip link set lo down && echo LO_DOWN; unshare --user --map-root-user umount /dev/log && echo NESTED_UNMOUNT;"
        " echo hi > /tmp/by-agent; sleep 300 < /dev/null > /dev/null 2>&1 &"
    )

    async def scenario() -> tuple[str, str]:
        async with sandbox:
            _, agent, _ = await sandbox.exec(attempts, user="agent")
            _, root, _ = await sandbox.exec(
                "stat -c '%u %F' /tmp/by-agent; stat -c %F /dev/log; ip -o link show lo | grep -c UP; id -u"
            )
            await sandbox.stop_agent()
            return agent, root

    agent, root = asyncio.run(scenario())
    assert agent.split()[0] == str(AGENT_UID)
    assert not {"UNMOUNTED", "REMOUNTED", "LO_DOWN", "NESTED_UNMOUNT"} & set(agent.split()), agent
    # Root in the container (the caller) owns what the agent wrote; /dev/log is still /dev/null; lo is still up.
    assert root.splitlines() == ["0 regular file", "character special file", "1", "0"], root


@pytest.mark.integration
def test_the_egress_reaches_the_target_and_nothing_else(short_dir: Path) -> None:
    async def scenario() -> tuple[str, str]:
        async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await reader.read(100)
            writer.write(b"adapter-ok")
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(answer, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        egress = UnixEgress("127.0.0.1", port)
        try:
            async with _real(short_dir, egress=egress) as sandbox:
                _, through, _ = await sandbox.exec(
                    f"exec 3<>/dev/tcp/127.0.0.1/{egress.port}; echo hi >&3; cat <&3", timeout=20
                )
                _, direct, _ = await sandbox.exec(
                    f"(exec 3<>/dev/tcp/127.0.0.1/{port}) 2>&1 && echo REACHED || echo refused", timeout=20
                )
        finally:
            server.close()
            await server.wait_closed()
        return through, direct

    through, direct = asyncio.run(scenario())
    assert through == "adapter-ok"
    assert "REACHED" not in direct


# What enroot's minimal /dev holds (ENROOT_RESTRICT_DEV), measured on Orchard: the host's has about 200 entries.
MINIMAL_DEV = {
    "console",
    "core",
    "fd",
    "full",
    "hugepages",
    "log",
    "mqueue",
    "null",
    "ptmx",
    "pts",
    "random",
    "shm",
    "stderr",
    "stdin",
    "stdout",
    "tty",
    "urandom",
    "zero",
}


@pytest.mark.integration
def test_the_sandbox_gets_a_minimal_dev_a_private_shm_and_no_syslog(short_dir: Path) -> None:
    sandbox = _real(short_dir)
    marker = Path("/dev/shm") / f"honing-test-{os.getpid()}"
    marker.touch()

    async def scenario() -> tuple[str, str, str]:
        async with sandbox:
            _, dev, _ = await sandbox.exec("ls /dev")
            _, shm, _ = await sandbox.exec("ls -A /dev/shm")
            _, log, _ = await sandbox.exec("[ -S /dev/log ] && echo socket || echo not-a-socket")
            return dev, shm, log

    try:
        dev, shm, log = asyncio.run(scenario())
    finally:
        marker.unlink()
    assert set(dev.split()) <= MINIMAL_DEV, set(dev.split()) - MINIMAL_DEV
    assert marker.name not in shm
    assert log.strip() == "not-a-socket"


@pytest.mark.integration
def test_the_callers_home_is_never_mounted(short_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # enroot's home hook binds $HOME whenever ENROOT_MOUNT_HOME is non-empty: at /root under --root, else at $HOME.
    monkeypatch.setenv("ENROOT_MOUNT_HOME", "y")
    home = os.environ["HOME"]
    sandbox = _real(short_dir)

    async def scenario() -> str:
        async with sandbox:
            mounted = f'awk \'$2 == "/root" || $2 == "{home}"\' /proc/mounts | wc -l'
            _, out, _ = await sandbox.exec(f"cat /root/* {home}/* 2>/dev/null | wc -c; {mounted}")
            return out

    assert asyncio.run(scenario()).split() == ["0", "0"]


@pytest.mark.integration
def test_the_egress_directory_is_read_only_inside(short_dir: Path) -> None:
    sandbox = _real(short_dir, egress=UnixEgress("127.0.0.1", 9))

    async def scenario() -> str:
        async with sandbox:
            _, out, _ = await sandbox.exec(
                f"touch {EGRESS_DIR}/x 2>&1; rm -f {EGRESS_DIR}/adapter.sock 2>&1; ls {EGRESS_DIR}"
            )
            return out

    out = asyncio.run(scenario())
    assert "Read-only file system" in out
    assert out.strip().endswith("adapter.sock")
