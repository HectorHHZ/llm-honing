"""Run a command confined by landlock, seccomp and resource limits, for grading without Docker or root.

``python3 -I -S confine.py --policy POLICY.json [--supervise] [--status-fd N] -- ARGV...``

The script imports only the standard library, so the grading sandbox can copy it
next to the grader and run it with the system's ``python3``. In order, it:

1. reads and checks the policy (and, with ``--check``, other policies the command will use);
2. sets the resource limits (:data:`RLIMITS`);
3. sets ``no_new_privs`` and restricts itself with a landlock ruleset that handles
   every filesystem right the kernel knows, TCP connect and bind, and, from
   ABI 6, signals and abstract unix sockets to processes outside the domain;
4. installs a seccomp filter (:func:`seccomp_program`) for what landlock does not
   cover: it refuses sockets other than TCP, ``io_uring`` and keyrings, and makes
   ``chmod``, ``chown`` and ``utime`` by path, which landlock lets through on any
   file the user owns, report success and change nothing;
5. runs ``ARGV``.

Any failure before ``ARGV`` runs exits 126 without running it. With
``--supervise`` the script stays as ``ARGV``'s parent and a child subreaper:
anything ``ARGV`` leaves running, even after ``setsid`` and a double fork, is
reparented to it and killed when ``ARGV`` exits or when the script gets SIGTERM.
``--status-fd`` gets one JSON line if the setup fails or ``ARGV`` cannot start.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import json
import os
import platform
import resource
import signal
import struct
import sys
from collections.abc import Mapping, Sequence
from typing import NoReturn

# The exit code for a sandbox that could not be set up; nothing was run.
SETUP_FAILED = 126
# The exit code for a command that could not start, as a shell reports it.
NOT_RUNNABLE = 127

# landlock(7). The syscall numbers are the same on x86_64 and aarch64.
_LANDLOCK_CREATE_RULESET, _LANDLOCK_ADD_RULE, _LANDLOCK_RESTRICT_SELF = 444, 445, 446
_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH, _RULE_NET_PORT = 1, 2
FS_EXECUTE = 1 << 0
FS_WRITE_FILE = 1 << 1
FS_READ_FILE = 1 << 2
FS_READ_DIR = 1 << 3
FS_REFER = 1 << 13
FS_TRUNCATE = 1 << 14
FS_IOCTL_DEV = 1 << 15
NET_BIND_TCP = 1 << 0
NET_CONNECT_TCP = 1 << 1
SCOPE_ABSTRACT_UNIX_SOCKET = 1 << 0
SCOPE_SIGNAL = 1 << 1
# The first ABI that scopes signals and abstract unix sockets: below it, agent code can signal the grader.
SCOPED_ABI = 6
# ABI 9 (FS_RESOLVE_UNIX) and 10 (UDP) would let landlock replace the AF_UNIX and UDP rules in seccomp_program.
# Rights a rule on a regular file may hold; the kernel refuses directory rights there.
_FILE_RIGHTS = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE | FS_IOCTL_DEV
READ = FS_EXECUTE | FS_READ_FILE | FS_READ_DIR

_PR_SET_NO_NEW_PRIVS = 38
# Linux only; os.O_PATH is missing where mypy checks for another system.
_O_PATH = getattr(os, "O_PATH", 0o10000000)
_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2
_PR_SET_CHILD_SUBREAPER = 36

RLIMITS = {
    "core_bytes": resource.RLIMIT_CORE,
    "file_bytes": resource.RLIMIT_FSIZE,
    "open_files": resource.RLIMIT_NOFILE,
    "address_space_bytes": resource.RLIMIT_AS,
}


class SetupError(Exception):
    """The sandbox could not be set up as the policy asks; the command must not run."""


# ---------------------------------------------------------------- landlock


def fs_rights(abi: int) -> int:
    """Every filesystem right ABI ``abi`` knows. A ruleset must handle them all, or the unhandled ones stay allowed."""
    rights = (1 << 13) - 1
    if abi >= 2:
        rights |= FS_REFER
    if abi >= 3:
        rights |= FS_TRUNCATE
    if abi >= 5:
        rights |= FS_IOCTL_DEV
    return rights


def ruleset_attr(abi: int) -> bytes:
    """``struct landlock_ruleset_attr`` for ABI ``abi``: its size grew with ABI 4 (network) and 6 (scopes)."""
    network = NET_BIND_TCP | NET_CONNECT_TCP if abi >= 4 else 0
    scoped = SCOPE_ABSTRACT_UNIX_SOCKET | SCOPE_SIGNAL if abi >= SCOPED_ABI else 0
    attr = struct.pack("=QQQ", fs_rights(abi), network, scoped)
    return attr[: 24 if abi >= SCOPED_ABI else 16 if abi >= 4 else 8]


def rule_rights(access: str, is_directory: bool, abi: int) -> int:
    """The rights a rule grants: ``read`` (read and run) or ``write`` (everything), cut to a file's rights."""
    rights = READ if access == "read" else fs_rights(abi)
    return rights & fs_rights(abi) if is_directory else rights & _FILE_RIGHTS & fs_rights(abi)


def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc


def _prctl(option: int, *arguments: int) -> int:
    # prctl's arguments are unsigned longs, and options such as PR_SET_NO_NEW_PRIVS refuse nonzero
    # unused ones, so all four are passed at full width.
    padded = (*arguments, 0, 0, 0, 0)[:4]
    return int(_libc().prctl(ctypes.c_int(option), *(ctypes.c_ulong(argument) for argument in padded)))


def _syscall(number: int, *arguments: int) -> int:
    return int(_libc().syscall(ctypes.c_long(number), *(ctypes.c_long(argument) for argument in arguments)))


def landlock_abi() -> int:
    """The kernel's landlock ABI version, or 0 where there is none (not Linux, too old, or disabled)."""
    if not sys.platform.startswith("linux"):
        return 0
    return max(_syscall(_LANDLOCK_CREATE_RULESET, 0, 0, _CREATE_RULESET_VERSION), 0)


def _check(result: int, what: str) -> int:
    if result < 0:
        code = ctypes.get_errno()
        raise SetupError(f"{what} failed: {os.strerror(code)} (errno {code})")
    return result


def restrict(abi: int, rules: Sequence[tuple[str, str]], tcp_connect_ports: Sequence[int]) -> None:
    """Restrict this process and its future children to ``rules`` (path, ``read``/``write``) and those TCP ports."""
    attr = ctypes.create_string_buffer(ruleset_attr(abi), len(ruleset_attr(abi)))
    ruleset = _check(
        _syscall(_LANDLOCK_CREATE_RULESET, ctypes.addressof(attr), len(attr), 0), "landlock_create_ruleset"
    )
    try:
        for path, access in rules:
            descriptor = os.open(path, _O_PATH | os.O_CLOEXEC)
            try:
                directory = os.path.isdir(f"/proc/self/fd/{descriptor}")
                # struct landlock_path_beneath_attr is packed: a u64 then an s32.
                rule = ctypes.create_string_buffer(
                    struct.pack("=Qi", rule_rights(access, directory, abi), descriptor), 12
                )
                _check(
                    _syscall(_LANDLOCK_ADD_RULE, ruleset, _RULE_PATH_BENEATH, ctypes.addressof(rule), 0),
                    f"a rule on {path!r}",
                )
            finally:
                os.close(descriptor)
        for port in tcp_connect_ports:
            if abi < 4:
                raise SetupError(f"TCP port rules need landlock ABI 4, the kernel has {abi}")
            port_rule = ctypes.create_string_buffer(struct.pack("=QQ", NET_CONNECT_TCP, port), 16)
            _check(
                _syscall(_LANDLOCK_ADD_RULE, ruleset, _RULE_NET_PORT, ctypes.addressof(port_rule), 0),
                f"a rule on TCP port {port}",
            )
        _check(_prctl(_PR_SET_NO_NEW_PRIVS, 1), "prctl(PR_SET_NO_NEW_PRIVS)")
        _check(_syscall(_LANDLOCK_RESTRICT_SELF, ruleset, 0), "landlock_restrict_self")
    finally:
        os.close(ruleset)


# ---------------------------------------------------------------- seccomp

_AUDIT_ARCH = {"x86_64": 0xC000003E, "aarch64": 0xC00000B7}
# x32 system calls on x86_64 carry this bit; they would skip every check below.
_X32_SYSCALL_BIT = 0x40000000
_AF_INET, _AF_INET6 = 2, 10
_SOCK_STREAM, _SOCK_TYPE_MASK = 1, 0xF
# socket(2) and utimensat(2), which the filter looks into.
_SOCKET = {"x86_64": 41, "aarch64": 198}
_UTIMENSAT = {"x86_64": 280, "aarch64": 88}
# Stopped whatever their arguments: the chmod, chown and utime calls with PRETEND, the others with EPERM.
REFUSED: dict[str, dict[str, int]] = {
    "x86_64": {
        # chmod, chown and utime by path: landlock does not cover them, so agent code could change any
        # file its user owns. fchmodat, fchmodat2 and fchownat go whatever their flags: with
        # AT_EMPTY_PATH they act on an O_PATH descriptor, which landlock does not check when it is opened.
        "chmod": 90,
        "chown": 92,
        "lchown": 94,
        "utime": 132,
        "utimes": 235,
        "fchownat": 260,
        "futimesat": 261,
        "fchmodat": 268,
        "fchmodat2": 452,
        "add_key": 248,
        "request_key": 249,
        "keyctl": 250,
        # io_uring can open sockets without socket(2), past the check below.
        "io_uring_setup": 425,
        "io_uring_enter": 426,
        "io_uring_register": 427,
    },
    "aarch64": {
        "fchmodat": 53,
        "fchownat": 54,
        "fchmodat2": 452,
        "add_key": 217,
        "request_key": 218,
        "keyctl": 219,
        "io_uring_setup": 425,
        "io_uring_enter": 426,
        "io_uring_register": 427,
    },
}

# Classic BPF opcodes (linux/filter.h) and seccomp return values (linux/seccomp.h).
_LD_ABS_W = 0x20
_JEQ_K = 0x15
_JGE_K = 0x35
_AND_K = 0x54
_RET_K = 0x06
RET_ALLOW = 0x7FFF0000
RET_KILL_PROCESS = 0x80000000
_RET_ERRNO = 0x00050000
# struct seccomp_data: nr, arch, instruction pointer, then six u64 arguments (little-endian on both arches).
_NR, _ARCH = 0, 4


def _arg_low(index: int) -> int:
    return 16 + 8 * index


def _arg_high(index: int) -> int:
    return 20 + 8 * index


def ret_errno(code: int) -> int:
    return _RET_ERRNO | code


# chmod, chown and utime by path report success and change nothing: shutil.copy and copy2 set the copy's mode
# and times by path, and an error there would fail agent code that only copies a file.
PRETEND = ret_errno(0)
_METADATA = frozenset(
    {"chmod", "chown", "lchown", "utime", "utimes", "fchownat", "futimesat", "fchmodat", "fchmodat2"}
)


def seccomp_program(machine: str) -> list[tuple[int, int, int, int]]:
    """The filter, as ``(code, jt, jf, k)`` instructions.

    Kills a call from another architecture (32-bit, x32); answers the
    ``chmod``/``chown``/``utime`` calls in :data:`REFUSED`, and ``utimensat`` with a
    path, with :data:`PRETEND` (success, nothing done); refuses the rest of
    :data:`REFUSED` with EPERM; refuses ``socket`` with
    EAFNOSUPPORT unless it is a TCP socket (``AF_INET``/``AF_INET6``,
    ``SOCK_STREAM``), which landlock then rules on. ``socketpair`` stays: it
    reaches nothing outside the process. Allows everything else.
    """
    if machine not in REFUSED:
        raise SetupError(f"no seccomp table for {machine!r}")
    eperm, eafnosupport = ret_errno(errno.EPERM), ret_errno(errno.EAFNOSUPPORT)
    program: list[tuple[int, int, int, int]] = [
        (_LD_ABS_W, 0, 0, _ARCH),
        (_JEQ_K, 1, 0, _AUDIT_ARCH[machine]),
        (_RET_K, 0, 0, RET_KILL_PROCESS),
        (_LD_ABS_W, 0, 0, _NR),
    ]
    if machine == "x86_64":
        program += [(_JGE_K, 0, 1, _X32_SYSCALL_BIT), (_RET_K, 0, 0, RET_KILL_PROCESS)]
    for name, number in sorted(REFUSED[machine].items(), key=lambda item: item[1]):
        program += [(_JEQ_K, 0, 1, number), (_RET_K, 0, 0, PRETEND if name in _METADATA else eperm)]
    # utimensat with a NULL path is futimens on a descriptor, which needs a real open (O_PATH gets EBADF).
    program += [
        (_JEQ_K, 0, 6, _UTIMENSAT[machine]),
        (_LD_ABS_W, 0, 0, _arg_low(1)),
        (_JEQ_K, 0, 2, 0),
        (_LD_ABS_W, 0, 0, _arg_high(1)),
        (_JEQ_K, 1, 0, 0),
        (_RET_K, 0, 0, PRETEND),
        (_RET_K, 0, 0, RET_ALLOW),
    ]
    # The NULL-path branch above ends in its own allow; what follows is reached only by other calls.
    program += [
        (_LD_ABS_W, 0, 0, _NR),
        (_JEQ_K, 1, 0, _SOCKET[machine]),
        (_RET_K, 0, 0, RET_ALLOW),
        (_LD_ABS_W, 0, 0, _arg_low(0)),
        (_JEQ_K, 1, 0, _AF_INET),
        (_JEQ_K, 0, 4, _AF_INET6),
        (_LD_ABS_W, 0, 0, _arg_low(1)),
        (_AND_K, 0, 0, _SOCK_TYPE_MASK),
        (_JEQ_K, 0, 1, _SOCK_STREAM),
        (_RET_K, 0, 0, RET_ALLOW),
        (_RET_K, 0, 0, eafnosupport),
    ]
    return program


def install_seccomp(program: Sequence[tuple[int, int, int, int]]) -> None:
    """Install ``program`` for this process and its children. Needs ``no_new_privs``, which :func:`restrict` sets."""
    packed = b"".join(struct.pack("=HBBI", *instruction) for instruction in program)
    filters = ctypes.create_string_buffer(packed, len(packed))
    # struct sock_fprog: an unsigned short count, then a pointer to the instructions.
    fprog = ctypes.create_string_buffer(struct.pack("@HP", len(program), ctypes.addressof(filters)))
    _check(_prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.addressof(fprog)), "prctl(PR_SET_SECCOMP)")


# ---------------------------------------------------------------- policy


def load_policy(path: str) -> dict[str, object]:
    """Read a policy and check its shape and paths, so a bad one fails before anything runs."""
    try:
        with open(path, encoding="utf-8") as handle:
            policy = json.load(handle)
    except (OSError, ValueError) as error:
        raise SetupError(f"cannot read the policy {path!r}: {error}") from None
    if not isinstance(policy, dict):
        raise SetupError(f"the policy {path!r} is not a JSON object")
    known = {"min_abi", "rules", "tcp_connect_ports", "rlimits", "processes", "environment"}
    if set(policy) - known:
        raise SetupError(f"unknown policy keys: {sorted(set(policy) - known)}")
    if not isinstance(policy.get("min_abi"), int):
        raise SetupError("the policy needs an integer min_abi")
    for rule in policy.get("rules", []):
        if not (
            isinstance(rule, dict)
            and set(rule) <= {"path", "access", "optional"}
            and rule.get("access") in ("read", "write")
        ):
            raise SetupError(f"a rule must be {{path, access: read|write[, optional]}}, got {rule!r}")
        if not os.path.isabs(rule["path"]):
            raise SetupError(f"a rule's path must be absolute, got {rule['path']!r}")
        if not rule.get("optional", False) and not os.path.exists(rule["path"]):
            raise SetupError(f"a rule's path does not exist: {rule['path']!r}")
    for name in policy.get("rlimits", {}):
        if name not in RLIMITS:
            raise SetupError(f"unknown resource limit {name!r}")
    return policy


def _user_processes() -> int:
    """How many processes this real uid has: RLIMIT_NPROC counts all of them, not only this sandbox's."""
    uid, count = os.getuid(), 0
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                if os.stat(f"/proc/{entry}").st_uid == uid:
                    count += 1
            except OSError:
                pass
    return count


def _set_limit(which: int, value: int) -> None:
    _, hard = resource.getrlimit(which)
    value = value if hard == resource.RLIM_INFINITY else min(value, hard)
    resource.setrlimit(which, (value, value))


def apply(policy: Mapping[str, object]) -> None:
    """Set the policy's limits, then landlock, then seccomp, in this process."""
    abi = landlock_abi()
    if abi < int(policy["min_abi"]):  # type: ignore[call-overload]
        raise SetupError(f"landlock ABI {abi} is below the policy's minimum, {policy['min_abi']}")
    for name, value in dict(policy.get("rlimits", {})).items():  # type: ignore[call-overload]
        _set_limit(RLIMITS[name], int(value))
    if "processes" in policy:
        _set_limit(resource.RLIMIT_NPROC, _user_processes() + int(policy["processes"]))  # type: ignore[call-overload]
    rules = [
        (rule["path"], rule["access"])
        for rule in policy.get("rules", [])  # type: ignore[attr-defined]
        if os.path.exists(rule["path"])
    ]
    restrict(abi, rules, [int(port) for port in policy.get("tcp_connect_ports", [])])  # type: ignore[attr-defined]
    install_seccomp(seccomp_program(platform.machine()))


# ---------------------------------------------------------------- running the command


def _report(status_fd: int | None, **event: object) -> None:
    if status_fd is not None:
        with contextlib.suppress(OSError):
            os.write(status_fd, (json.dumps(event) + "\n").encode())


def _exec(argv: Sequence[str], environment: Mapping[str, str], status_fd: int | None) -> NoReturn:
    try:
        os.execvpe(argv[0], list(argv), dict(environment))
    except OSError as error:
        _report(status_fd, event="exec_failed", errno=error.errno, reason=str(error))
        print(f"honing-confine: cannot run {argv[0]!r}: {error}", file=sys.stderr, flush=True)
    os._exit(NOT_RUNNABLE)


def _children(parent: int) -> list[int]:
    """Live processes whose parent is ``parent``, from ``/proc/<pid>/stat``."""
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as handle:
                fields = handle.read().rsplit(b")", 1)[1].split()
        except (OSError, IndexError):
            continue
        # After the command name: state, then ppid.
        if int(fields[1]) == parent and fields[0] != b"Z":
            found.append(int(entry))
    return found


def sweep() -> None:
    """Kill every descendant. As a subreaper this process inherits each orphan, so it ends with none left."""
    me = os.getpid()
    while True:
        for pid in _children(me):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        try:
            os.waitpid(-1, 0)
        except ChildProcessError:
            return


class _TerminatedError(Exception):
    pass


def _on_sigterm(signum: int, frame: object) -> None:
    raise _TerminatedError


def supervise(argv: Sequence[str], environment: Mapping[str, str], status_fd: int | None) -> NoReturn:
    """Run ``argv`` as a child, kill everything it leaves behind, and exit as it did."""
    signal.signal(signal.SIGTERM, _on_sigterm)
    status = None
    try:
        child = os.fork()
        if child == 0:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            _exec(argv, environment, status_fd)
        if status_fd is not None:
            os.close(status_fd)
        _, status = os.waitpid(child, 0)
    except _TerminatedError:
        pass
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    sweep()
    if status is None:
        os._exit(128 + signal.SIGTERM)
    if os.WIFSIGNALED(status):
        # Die of the same signal, so the caller sees what it would have seen without this process.
        signal.signal(os.WTERMSIG(status), signal.SIG_DFL)
        os.kill(os.getpid(), os.WTERMSIG(status))
    os._exit(os.waitstatus_to_exitcode(status))


def main(arguments: Sequence[str]) -> NoReturn:
    if "--" not in arguments:
        print("usage: confine.py --policy P [--check P]... [--supervise] [--status-fd N] -- ARGV...", file=sys.stderr)
        os._exit(2)
    split = list(arguments).index("--")
    options, argv = list(arguments[:split]), list(arguments[split + 1 :])
    status_fd = None
    try:
        policies: list[str] = []
        checks: list[str] = []
        supervised = False
        while options:
            option = options.pop(0)
            if option == "--supervise":
                supervised = True
            elif option in ("--policy", "--check", "--status-fd") and options:
                value = options.pop(0)
                if option == "--status-fd":
                    status_fd = int(value)
                    os.set_inheritable(status_fd, False)
                else:
                    (policies if option == "--policy" else checks).append(value)
            else:
                raise SetupError(f"unknown option {option!r}")
        if len(policies) != 1 or not argv:
            raise SetupError("needs exactly one --policy and a command after --")
        policy = load_policy(policies[0])
        for path in checks:
            load_policy(path)
        environment = {**os.environ, **dict(policy.get("environment", {}))}  # type: ignore[call-overload]
        apply(policy)
        if supervised:
            _check(_prctl(_PR_SET_CHILD_SUBREAPER, 1), "prctl(PR_SET_CHILD_SUBREAPER)")
    except (SetupError, OSError, ValueError) as error:
        _report(status_fd, event="setup_failed", reason=str(error))
        print(f"honing-confine: the sandbox could not be set up, so nothing ran: {error}", file=sys.stderr, flush=True)
        os._exit(SETUP_FAILED)
    if supervised:
        supervise(argv, environment, status_fd)
    _exec(argv, environment, status_fd)


if __name__ == "__main__":
    main(sys.argv[1:])
