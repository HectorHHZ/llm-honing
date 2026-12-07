"""Stands in for the ``enroot`` and ``nsenter`` CLIs in EnrootSandbox's functional tests, on any OS.

Run as ``enroot_cli.py enroot ...`` or ``enroot_cli.py nsenter ...`` (the test's shims pass the name).
Each call appends one JSON line to ``$FAKE_ENROOT_LOG``: the tool, its argv, and the environment
variables a test checks (``ENROOT_*``, ``HOME``, ``PATH`` and the ``FAKE_SECRET``-style names in
``$FAKE_ENROOT_ENV_KEYS``).

``enroot start`` writes a fake ``/proc`` entry for itself under ``$FAKE_PROC`` (``cmdline`` from the
argv after ``unshare``'s options, ``NSpid: <pid> 1``) and then becomes that command, the sandbox's
init, run by the local bash. The JSON file ``$FAKE_ENROOT_FILE`` (the behaviour; a missing file is
``{}``) can make it exit first (``start_exit``,
``start_stderr``), skip the ``/proc`` entry (``no_proc``), or fork the init and stay behind until
killed (``linger``), as an enroot that does not exit when its container ends. The init's ``/dev/shm`` FIFO is put in a
directory next to ``$FAKE_PROC``.

``nsenter`` runs the argv after ``--preserve-credentials`` here, on this machine, with ``timeout``
from ``$FAKE_TIMEOUT_BIN`` first on PATH, unless the behaviour says ``nsenter_fail`` (it then
exits 1 before running anything, as when the target is gone). ``ip link set lo up`` is answered,
not run, exiting ``loopback_exit`` (default 0). An agent command's ``unshare --user ...`` prefix is
dropped, and the sandbox's ``id -u`` check under it is answered with ``agent_uid`` (default 1000),
exiting ``agent_uid_exit`` (default 0). It never runs a command that holds
``kill -KILL``: the sandbox's stop script would kill every process of this user here. Such a
command prints ``stop_stdout`` and ``stop_stderr`` and exits ``stop_exit`` from the behaviour.

The sandbox gives ``nsenter`` a clean environment, so the test's shims set the ``FAKE_*`` variables
themselves.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path


def _log(tool: str, argv: list[str]) -> None:
    keys = {"HOME", "PATH", *os.environ.get("FAKE_ENROOT_ENV_KEYS", "").split(",")}
    env = {name: value for name, value in os.environ.items() if name.startswith("ENROOT_") or name in keys}
    with open(os.environ["FAKE_ENROOT_LOG"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"tool": tool, "argv": argv, "env": env, "pid": os.getpid()}) + "\n")


def _start(argv: list[str], behaviour: dict[str, object]) -> int:
    if "start_exit" in behaviour:
        sys.stderr.write(str(behaviour.get("start_stderr", "")))
        return int(behaviour["start_exit"])  # type: ignore[call-overload]
    command = argv[argv.index("unshare") + 1 :]
    while command and command[0].startswith("--"):
        command = command[1:]
    if behaviour.get("linger") and os.fork() != 0:
        # enroot that does not exit when its container's init dies: it waits until killed itself.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        while True:
            time.sleep(1)
    if not behaviour.get("no_proc"):
        entry = Path(os.environ["FAKE_PROC"]) / str(os.getpid())
        entry.mkdir(parents=True)
        (entry / "cmdline").write_bytes(b"\0".join(item.encode() for item in command) + b"\0")
        (entry / "status").write_text(f"Name:\tbash\nNSpid:\t{os.getpid()}\t1\n", encoding="utf-8")
    # The init's FIFO lives in the container's private /dev/shm, which this machine may not have.
    shm = Path(os.environ["FAKE_PROC"]).parent / "shm"
    shm.mkdir(exist_ok=True)
    command = [item.replace("/dev/shm/", f"{shm}/") for item in command]
    os.execvp(command[0], command)
    return 127  # not reached


def _nsenter(argv: list[str], behaviour: dict[str, object]) -> int:
    if behaviour.get("nsenter_fail"):
        sys.stderr.write("nsenter: cannot open /proc/1/ns/user: No such file or directory\n")
        return 1
    command = argv[argv.index("--preserve-credentials") + 1 :]
    if command[4:5] == ["unshare"]:
        # An agent command: the user namespace is not made here (macOS has no unshare); the command runs as is.
        rest = command[5:]
        while rest and rest[0].startswith("--"):
            rest = rest[1:]
        command = command[:4] + rest
        if rest == ["timeout", "--kill-after", "5", "30", "bash", "-c", "id -u"]:
            sys.stderr.write(command[3] + "\n")
            sys.stdout.write(str(behaviour.get("agent_uid", "1000")) + "\n")
            return int(behaviour.get("agent_uid_exit", 0))  # type: ignore[call-overload]
    if command[4:] == ["timeout", "--kill-after", "5", "30", "bash", "-c", "ip link set lo up"]:
        sys.stderr.write(command[3] + "\n")  # the loopback is the host's here, and up
        return int(behaviour.get("loopback_exit", 0))  # type: ignore[call-overload]
    if any("kill -KILL" in item for item in command):
        sys.stdout.write(str(behaviour.get("stop_stdout", "0\n")))
        sys.stderr.write(command[3] + "\n")  # the sandbox's wrapper line: the command "ran"
        sys.stderr.write(str(behaviour.get("stop_stderr", "")))
        return int(behaviour.get("stop_exit", 0))  # type: ignore[call-overload]
    os.environ["PATH"] = os.environ["FAKE_TIMEOUT_BIN"] + os.pathsep + os.environ.get("PATH", "")
    os.execvp(command[0], command)
    return 127  # not reached


def main() -> int:
    tool, argv = sys.argv[1], sys.argv[2:]
    _log(tool, argv)
    path = Path(os.environ["FAKE_ENROOT_FILE"])
    behaviour = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if tool == "enroot":
        return _start(argv, behaviour)
    return _nsenter(argv, behaviour)


if __name__ == "__main__":
    sys.exit(main())
