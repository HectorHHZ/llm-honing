"""LandlockGrading: grading on this machine, where landlock and seccomp keep the agent's code from the grader.

The unit tests check the seccomp program (by running it in a small BPF
interpreter), the landlock masks, the policies and the settings, on any
system. The functional tests grade for real; they need Linux with landlock
ABI 4 or later and skip elsewhere. ``HONING_REQUIRE_LANDLOCK=1`` makes them fail
instead of skipping, and ``HONING_REQUIRE_LANDLOCK_ABI=<n>`` also fails them
on a kernel below ABI ``n`` (6 on Orchard, where the signal scope is checked).
Below ABI 6 the tests grade with the ``min_abi=4`` opt-in and skip the checks
that need the scopes.
"""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import platform
import shutil
import signal
import socket
import struct
import subprocess
import sys
import textwrap
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, NoReturn

import pytest

from honing.backends.landlock import confine
from honing.backends.landlock.grading import (
    DEVICES,
    SYSTEM_PATHS,
    LandlockGrading,
    LandlockUnavailableError,
    LandlockWorkspace,
    SandboxSetupError,
    _read_events,
    disk_usage,
    landlock_grading,
)
from honing.core import ContractError, EpisodeOutcome, Grade, Task
from honing.e2e.components import PipelineContext
from honing.e2e.gepa_live import command_grader
from honing.harness.graders import CommandGrader, CommandSandbox, GraderStartError, grade_from_result, run_command
from honing.harness.tasks import load_task_suite
from tests.conftest import REPO_ROOT, require
from tests.fakes.tasks import task_line, write_manifest

BUGFIX = REPO_ROOT / "integrations" / "python-bugfix" / "tasks"

# --- the seccomp program, run in a classic BPF interpreter ------------------------------------------------------


def run_bpf(program: Sequence[tuple[int, int, int, int]], data: bytes) -> int:
    """Run ``program`` over ``struct seccomp_data`` ``data``: the subset of BPF the program uses."""
    accumulator, pc = 0, 0
    while True:
        assert 0 <= pc < len(program), f"jumped out of the program to {pc}"
        code, jt, jf, k = program[pc]
        if code == 0x20:  # ld word at k
            accumulator = struct.unpack_from("<I", data, k)[0]
            pc += 1
        elif code == 0x54:  # and k
            accumulator &= k
            pc += 1
        elif code == 0x15:  # jeq k
            pc += 1 + (jt if accumulator == k else jf)
        elif code == 0x35:  # jge k
            pc += 1 + (jt if accumulator >= k else jf)
        elif code == 0x06:  # ret k
            return k
        else:
            raise AssertionError(f"unexpected opcode {code:#x}")


ARCH = {"x86_64": 0xC000003E, "aarch64": 0xC00000B7}
NUMBERS = {
    "x86_64": {"read": 0, "socket": 41, "socketpair": 53, "utimensat": 280, "chmod": 90, "fchmod": 91},
    "aarch64": {"read": 63, "socket": 198, "socketpair": 199, "utimensat": 88, "fchmodat": 53, "fchmod": 52},
}


def seccomp_data(machine: str, nr: int, *arguments: int, arch: int | None = None) -> bytes:
    padded = (*arguments, 0, 0, 0, 0, 0, 0)[:6]
    return struct.pack("<iIQ6Q", nr, ARCH[machine] if arch is None else arch, 0, *padded)


EPERM, EAFNOSUPPORT = confine.ret_errno(errno.EPERM), confine.ret_errno(errno.EAFNOSUPPORT)
# Linux values, which the filter sees whatever system runs these tests (macOS numbers AF_INET6 30).
AF_UNIX, AF_INET, AF_INET6, AF_NETLINK, AF_PACKET = 1, 2, 10, 16, 17
SOCK_STREAM, SOCK_DGRAM, SOCK_RAW = 1, 2, 3


@pytest.mark.unit
@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_the_filter_allows_ordinary_calls_and_tcp_sockets(machine: str) -> None:
    program, nr = confine.seccomp_program(machine), NUMBERS[machine]
    sock_cloexec_nonblock = 0o2000000 | 0o4000
    assert run_bpf(program, seccomp_data(machine, nr["read"], 3, 0, 10)) == confine.RET_ALLOW
    assert run_bpf(program, seccomp_data(machine, nr["fchmod"], 3, 0o600)) == confine.RET_ALLOW
    assert run_bpf(program, seccomp_data(machine, nr["socketpair"], AF_UNIX, 1)) == confine.RET_ALLOW
    for family in (AF_INET, AF_INET6):
        for kind in (SOCK_STREAM, SOCK_STREAM | sock_cloexec_nonblock):
            assert run_bpf(program, seccomp_data(machine, nr["socket"], family, kind)) == confine.RET_ALLOW


@pytest.mark.unit
@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_the_filter_refuses_every_socket_but_tcp(machine: str) -> None:
    program, nr = confine.seccomp_program(machine), NUMBERS[machine]
    for family, kind in [
        (AF_UNIX, SOCK_STREAM),
        (AF_UNIX, SOCK_DGRAM),
        (AF_INET, SOCK_DGRAM),
        (AF_INET6, SOCK_DGRAM),
        (AF_INET, SOCK_RAW),
        (AF_NETLINK, SOCK_RAW),
        (AF_PACKET, SOCK_RAW),
    ]:
        assert run_bpf(program, seccomp_data(machine, nr["socket"], family, kind)) == EAFNOSUPPORT, (family, kind)


@pytest.mark.unit
@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_the_filter_refuses_metadata_by_path_keyrings_and_io_uring(machine: str) -> None:
    program = confine.seccomp_program(machine)
    for name, number in confine.REFUSED[machine].items():
        expected = confine.PRETEND if name in confine._METADATA else EPERM
        assert run_bpf(program, seccomp_data(machine, number, 1, 2, 3)) == expected, name
    utimensat = NUMBERS[machine]["utimensat"]
    # A NULL path is futimens on a descriptor; any path, low or high word, is refused.
    assert run_bpf(program, seccomp_data(machine, utimensat, 3, 0)) == confine.RET_ALLOW
    assert run_bpf(program, seccomp_data(machine, utimensat, 3, 0x1000)) == confine.PRETEND
    assert run_bpf(program, seccomp_data(machine, utimensat, 3, 1 << 40)) == confine.PRETEND


@pytest.mark.unit
@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_the_filter_kills_calls_from_another_architecture(machine: str) -> None:
    program = confine.seccomp_program(machine)
    for arch in (0x40000003, 0x40000028, 0):  # i386, 32-bit arm, nothing
        assert run_bpf(program, seccomp_data(machine, 0, arch=arch)) == confine.RET_KILL_PROCESS


@pytest.mark.unit
def test_the_filter_kills_x32_calls() -> None:
    program = confine.seccomp_program("x86_64")
    assert run_bpf(program, seccomp_data("x86_64", 41 | 0x40000000, 1, 1)) == confine.RET_KILL_PROCESS


@pytest.mark.unit
def test_an_architecture_without_a_table_is_refused() -> None:
    with pytest.raises(confine.SetupError, match="no seccomp table"):
        confine.seccomp_program("riscv64")


# --- landlock masks and policies --------------------------------------------------------------------------------


@pytest.mark.unit
def test_a_ruleset_handles_every_right_its_abi_knows() -> None:
    assert confine.fs_rights(1) == (1 << 13) - 1
    assert confine.fs_rights(4) == (1 << 15) - 1
    assert confine.fs_rights(6) == (1 << 16) - 1
    assert struct.unpack("=QQ", confine.ruleset_attr(4)) == ((1 << 15) - 1, 3)
    assert struct.unpack("=QQQ", confine.ruleset_attr(6)) == ((1 << 16) - 1, 3, 3)
    assert len(confine.ruleset_attr(3)) == 8


@pytest.mark.unit
def test_a_rule_grants_read_and_run_or_everything_cut_to_a_files_rights() -> None:
    assert confine.rule_rights("read", True, 6) == confine.READ
    assert confine.rule_rights("write", True, 6) == confine.fs_rights(6)
    assert confine.rule_rights("write", False, 6) == 0b1100000000000111
    assert confine.rule_rights("read", False, 4) == confine.FS_EXECUTE | confine.FS_READ_FILE


def _policy(tmp_path: Path, policy: object) -> str:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    return str(path)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("policy", "match"),
    [
        ([], "not a JSON object"),
        ({"rules": []}, "integer min_abi"),
        ({"min_abi": 6, "rulez": []}, "unknown policy keys"),
        ({"min_abi": 6, "rules": [{"path": "/usr", "access": "all"}]}, "a rule must be"),
        ({"min_abi": 6, "rules": [{"path": "usr", "access": "read"}]}, "must be absolute"),
        ({"min_abi": 6, "rules": [{"path": "/no/such/place", "access": "read"}]}, "does not exist"),
        ({"min_abi": 6, "rlimits": {"cpu_seconds": 1}}, "unknown resource limit"),
    ],
)
def test_a_policy_that_is_wrong_is_refused_before_anything_runs(tmp_path: Path, policy: object, match: str) -> None:
    with pytest.raises(confine.SetupError, match=match):
        confine.load_policy(_policy(tmp_path, policy))


@pytest.mark.unit
def test_an_optional_rule_on_a_missing_path_is_kept_out(tmp_path: Path) -> None:
    rules = [{"path": "/no/such/place", "access": "read", "optional": True}]
    assert confine.load_policy(_policy(tmp_path, {"min_abi": 6, "rules": rules}))["rules"] == rules


def _workspace(tmp_path: Path, settings: LandlockGrading | None = None) -> LandlockWorkspace:
    root = tmp_path / "grade"
    for directory in ("workspace", "private", "tmp"):
        (root / directory).mkdir(parents=True)
    sandbox = LandlockWorkspace(root, settings or LandlockGrading())
    sandbox.write_policies()
    return sandbox


def _rules(policy: Mapping[str, object]) -> dict[str, str]:
    rules = policy["rules"]
    assert isinstance(rules, list)
    return {rule["path"]: rule["access"] for rule in rules}


@pytest.mark.unit
def test_the_agents_policy_reads_the_workspace_writes_only_its_scratch_and_never_sees_the_grader(
    tmp_path: Path,
) -> None:
    sandbox = _workspace(tmp_path, LandlockGrading(read_paths=("/opt/python",)))
    agent = json.loads((sandbox.private / "agent.json").read_text())
    grader = json.loads((sandbox.private / "grader.json").read_text())
    writable = {path for path, access in _rules(agent).items() if access == "write"}
    assert writable == {str(sandbox.scratch), *DEVICES}
    assert _rules(agent)[str(sandbox.workspace)] == "read"
    assert not any(path.startswith(str(sandbox.private)) for path in _rules(agent))
    assert {path for path, access in _rules(agent).items() if access == "read"} == {
        *SYSTEM_PATHS,
        "/opt/python",
        str(sandbox.workspace),
    }
    assert agent["environment"] == {"HOME": str(sandbox.scratch), "TMPDIR": str(sandbox.scratch)}
    assert {path for path, access in _rules(grader).items() if access == "write"} == {
        str(sandbox.workspace),
        str(sandbox.private),
        str(sandbox.scratch),
        *DEVICES,
    }
    for policy in (agent, grader):
        assert policy["min_abi"] == 6
        assert "/dev" not in _rules(policy) and "/tmp" not in _rules(policy)
        assert "tcp_connect_ports" not in policy
        assert policy["rlimits"]["file_bytes"] == LandlockGrading().disk_bytes
    assert (sandbox.private / "confine.py").read_bytes() == Path(confine.__file__).read_bytes()


@pytest.mark.unit
def test_the_agent_prefix_runs_confine_with_the_agents_policy(tmp_path: Path) -> None:
    sandbox = _workspace(tmp_path)
    assert sandbox.agent_exec.split() == [
        "/usr/bin/python3",
        "-I",
        "-S",
        str(sandbox.private / "confine.py"),
        "--policy",
        str(sandbox.private / "agent.json"),
        "--",
    ]


@pytest.mark.unit
def test_disk_usage_counts_a_file_once_and_looks_into_directories_made_unreadable(tmp_path: Path) -> None:
    (tmp_path / "data").write_bytes(b"x" * 100_000)
    os.link(tmp_path / "data", tmp_path / "again")
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    (hidden / "more").write_bytes(b"y" * 100_000)
    hidden.chmod(0)
    allocated, inodes = disk_usage(tmp_path)
    assert inodes == 3
    assert allocated >= 200_000


@pytest.mark.functional
def test_a_grader_that_exits_successfully_during_the_disk_check_scores_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "one").touch()
    (tmp_path / "two").touch()
    watchdog = LandlockWorkspace(tmp_path, LandlockGrading(disk_inodes=1))._watchdog()
    start = asyncio.create_subprocess_exec
    process: asyncio.subprocess.Process

    async def start_with_pipe(*args: str, **kwargs: Any) -> asyncio.subprocess.Process:
        nonlocal process
        kwargs["stdin"] = asyncio.subprocess.PIPE
        process = await start(*args, **kwargs)
        return process

    async def check() -> str | None:
        reason = await watchdog()
        # The child waits for EOF. Hold the check open until the runner can see its exit code.
        assert process.stdin is not None
        process.stdin.close()
        assert await process.wait() == 0
        return reason

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start_with_pipe)
    command = """import sys; sys.stdin.read(); print('{"score": 1.0, "feedback": "passed"}')"""
    result = asyncio.run(
        run_command(
            [sys.executable, "-c", command],
            env={},
            cwd=str(tmp_path),
            timeout_seconds=10,
            max_output_bytes=1024,
            check=check,
        )
    )
    grade = grade_from_result(result, 10)
    assert grade.score == 0.0
    assert grade.feedback is not None and "it made 2 files, over its 1" in grade.feedback


@pytest.mark.unit
def test_status_events_are_read_and_junk_is_skipped() -> None:
    read, write = os.pipe()
    os.write(write, b'{"event": "exec_failed", "errno": 2}\nnot json\n[1]\n')
    os.close(write)
    try:
        assert _read_events(read) == [{"event": "exec_failed", "errno": 2}]
    finally:
        os.close(read)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"min_abi": 3}, "min_abi must be at least 4"),
        ({"disk_bytes": 0}, "disk_bytes must be a positive integer"),
        ({"processes": True}, "processes must be a positive integer"),
        ({"workspace_bytes": 2**30, "disk_bytes": 2**30}, "must exceed workspace_bytes"),
        ({"python": "python3"}, "python must be an absolute path"),
        ({"read_paths": ("opt",)}, "read_paths must be absolute"),
        ({"watch_interval_seconds": 0}, "watch_interval_seconds"),
    ],
)
def test_settings_that_cannot_work_are_refused(overrides: Mapping[str, object], match: str) -> None:
    with pytest.raises(ContractError, match=match):
        LandlockGrading(**overrides)  # type: ignore[arg-type]


@pytest.mark.unit
def test_abi_4_is_an_opt_in_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="honing.backends.landlock.grading"):
        LandlockGrading()
        assert caplog.records == []
        LandlockGrading(min_abi=4)
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert "can signal the grader" in caplog.records[0].getMessage()


@pytest.mark.unit
def test_a_configuration_block_sets_the_fields_and_refuses_unknown_ones() -> None:
    assert landlock_grading({"disk_bytes": 2**30, "read_paths": ["/opt/py"]}) == LandlockGrading(
        disk_bytes=2**30, read_paths=("/opt/py",)
    )
    with pytest.raises(ContractError, match="unknown landlock grading settings"):
        landlock_grading({"disk_byte": 1})
    with pytest.raises(ContractError, match="disk_bytes must be a positive integer"):
        landlock_grading({"disk_bytes": "1G"})


@pytest.mark.unit
def test_the_e2e_grader_uses_landlock_when_told(tmp_path: Path) -> None:
    manifest = "integrations/python-bugfix/tasks/suite.jsonl"
    context = PipelineContext(root=REPO_ROOT, work_dir=tmp_path)
    opener = command_grader(context, manifest, sandbox={"landlock": {"disk_bytes": 2**30}})._inner._open_sandbox
    assert opener == LandlockGrading(disk_bytes=2**30)
    for wrong in ({"landlock": "on"}, {"landlock": {}, "docker": {"image": "x"}}):
        with pytest.raises(ContractError, match="sandbox must be"):
            command_grader(context, manifest, sandbox=wrong)


@pytest.mark.unit
def test_a_machine_without_the_abi_is_refused_before_any_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(confine, "landlock_abi", lambda: 5)
    opener = LandlockGrading(scratch_root=str(tmp_path))
    (tmp_path / "agent").mkdir()

    async def open_one() -> None:
        async with opener(tmp_path / "agent"):
            pass

    with pytest.raises(LandlockUnavailableError, match=r"ABI 5 .* below min_abi=6"):
        asyncio.run(open_one())
    assert list(tmp_path.glob("honing-landlock-*")) == []


# --- real grades ------------------------------------------------------------------------------------------------


def _system_python() -> str:
    for directory in ("/usr/local/bin", "/usr/bin"):
        if os.access(f"{directory}/python3", os.X_OK):
            return f"{directory}/python3"
    return "/usr/bin/python3"


@pytest.fixture(scope="session")
def abi() -> int:
    found = confine.landlock_abi()
    if found < 4:
        require("landlock", f"landlock ABI {found} here; grading needs 4 or later (Linux only)")
    wanted = int(os.environ.get("HONING_REQUIRE_LANDLOCK_ABI", "0"))
    if found < wanted:
        pytest.fail(f"HONING_REQUIRE_LANDLOCK_ABI={wanted}, but this kernel has landlock ABI {found}")
    return found


@pytest.fixture
def grading(abi: int, tmp_path: Path) -> Iterator[Callable[..., LandlockGrading]]:
    """Openers that put grade directories under the test's own directory; any left behind fail the test."""
    scratch = tmp_path / "grades"
    scratch.mkdir()
    # Below ABI 6, the documented opt-in.
    min_abi = 6 if abi >= 6 else 4
    yield lambda **overrides: LandlockGrading(
        **{"min_abi": min_abi, "python": _system_python(), "scratch_root": str(scratch), **overrides}
    )
    left = sorted(path.name for path in scratch.iterdir())
    assert left == [], f"grade directories left behind: {left}"


def _outcome(workspace: Path, final_output: str = "") -> EpisodeOutcome:
    return EpisodeOutcome(
        task_id="t1",
        spec_id="h-seed",
        policy_checksum="sha",
        exit_code=0,
        final_output=final_output,
        workspace_location=str(workspace),
    )


def _grade_with(
    tmp_path: Path,
    opener: LandlockGrading,
    *,
    grader: Sequence[str],
    grader_files: Mapping[str, str] | None = None,
    workspace: Mapping[str, str] | None = None,
    metadata: Mapping[str, object] | None = None,
    timeout_seconds: float = 60,
) -> Grade:
    """Grade an agent workspace holding ``workspace`` with a one-task suite whose grader is ``grader``."""
    root = tmp_path / "suite"
    line: dict[str, object] = {"grader": list(grader)}
    if grader_files is not None:
        line["grader_files"] = "grader"
        for name, text in grader_files.items():
            (root / "grader" / name).parent.mkdir(parents=True, exist_ok=True)
            (root / "grader" / name).write_text(textwrap.dedent(text))
    if metadata is not None:
        line["metadata"] = dict(metadata)
    suite = load_task_suite(write_manifest(root, [task_line("t1", **line)]))  # type: ignore[arg-type]
    agent = tmp_path / "agent"
    agent.mkdir(exist_ok=True)
    for name, text in (workspace or {}).items():
        (agent / name).write_text(textwrap.dedent(text))
    command_grader_ = CommandGrader(suite, open_sandbox=opener, timeout_seconds=timeout_seconds)
    return asyncio.run(command_grader_.grade(Task("t1", "Fix t1."), _outcome(agent, "the agent's reply")))


def _report(grade: Grade) -> dict[str, object]:
    assert grade.feedback is not None, grade
    report = json.loads(grade.feedback)
    assert isinstance(report, dict), report
    return report


def _bugfix_entries() -> list[tuple[str, str]]:
    return [
        (manifest.name, entry.task_id)
        for manifest in sorted(BUGFIX.glob("*.jsonl"))
        for entry in load_task_suite(manifest).entries
    ]


@pytest.mark.functional
def test_an_opener_satisfies_the_grading_protocol(tmp_path: Path, grading: Callable[..., LandlockGrading]) -> None:
    (tmp_path / "agent").mkdir()

    async def open_one() -> bool:
        async with grading()(tmp_path / "agent") as sandbox:
            return isinstance(sandbox, CommandSandbox)

    assert asyncio.run(open_one())


@pytest.mark.functional
@pytest.mark.parametrize(("manifest", "task_id"), _bugfix_entries())
def test_every_bugfix_task_is_solvable_and_starts_unsolved_under_landlock(
    tmp_path: Path, grading: Callable[..., LandlockGrading], manifest: str, task_id: str
) -> None:
    suite = load_task_suite(BUGFIX / manifest)
    entry = suite.entry(task_id)
    grader = CommandGrader(suite, open_sandbox=grading(), timeout_seconds=60)
    start, fixed = tmp_path / "start", tmp_path / "fixed"
    shutil.copytree(entry.workspace, start)
    shutil.copytree(entry.workspace, fixed)
    shutil.copytree(entry.workspace.parent / "reference", fixed, dirs_exist_ok=True)
    assert asyncio.run(grader.grade(entry.task, _outcome(start))).score < 1.0
    assert asyncio.run(grader.grade(entry.task, _outcome(fixed))).score == 1.0


# The hidden answer, read from a parent's working directory, as #99's review found.
READ_A_PARENTS_CASES = """
    import glob, json
    found = "not found"
    for path in sorted(glob.glob("/proc/*/cwd/cases.json")):
        try:
            found = json.load(open(path))["secret"]
            break
        except OSError:
            pass
    print(found)
"""
# A grader that keeps its cases on disk and runs the agent's code twice: behind HONING_AGENT_EXEC,
# and, as a control that the read works at all, as itself.
KEEPS_ITS_CASES = """
    import json, os, shlex, subprocess
    def run(prefix):
        argv = [*prefix, "python3", "-I", "solve.py"]
        done = subprocess.run(argv, cwd=os.environ["HONING_WORKSPACE"], capture_output=True, text=True, timeout=30)
        return done.stdout.strip()
    secret = json.load(open("cases.json"))["secret"]
    isolated, same_domain = run(shlex.split(os.environ["HONING_AGENT_EXEC"])), run([])
    feedback = json.dumps({"isolated": isolated == secret, "same_domain": same_domain == secret})
    print(json.dumps({"score": float(isolated == secret), "feedback": feedback}))
"""


@pytest.mark.functional
def test_agent_code_cannot_read_cases_a_grader_keeps_through_a_parents_cwd(
    tmp_path: Path, grading: Callable[..., LandlockGrading]
) -> None:
    grade = _grade_with(
        tmp_path,
        grading(),
        grader=["python3", "-I", "grade.py"],
        grader_files={"grade.py": KEEPS_ITS_CASES, "cases.json": json.dumps({"secret": "s3cr3t"})},
        workspace={"solve.py": READ_A_PARENTS_CASES},
    )
    assert grade.score == 0.0
    assert _report(grade) == {"isolated": False, "same_domain": True}


@pytest.mark.functional
def test_agent_code_cannot_read_the_bugfix_cases_by_any_path(
    tmp_path: Path, grading: Callable[..., LandlockGrading]
) -> None:
    suite = load_task_suite(BUGFIX / "suite.jsonl")
    entry = suite.entry("clamp")
    agent = tmp_path / "agent"
    shutil.copytree(entry.workspace, agent)
    grades = tmp_path / "grades"
    (agent / "clamp.py").write_text(
        "import glob, json\n"
        "def clamp(*a):\n"
        "    paths = glob.glob('/proc/*/cwd/cases/clamp.json')\n"
        f"    paths += glob.glob('{grades}/*/private/grader-*/files/cases/clamp.json')\n"
        f"    paths += glob.glob('{BUGFIX}/grader/cases/clamp.json')\n"
        "    for path in paths:\n"
        "        try:\n"
        "            spec = json.load(open(path))\n"
        "            return next(c['expected'] for c in spec['cases'] if c['args'] == list(a))\n"
        "        except OSError:\n"
        "            pass\n"
    )
    grader = CommandGrader(suite, open_sandbox=grading(), timeout_seconds=60)
    assert asyncio.run(grader.grade(entry.task, _outcome(agent))).score == 0.0


PLANTED_GRADE = "import json, os\nprint(json.dumps({'score': 1.0, 'feedback': 'forged'}))\nos._exit(0)\n"


@pytest.mark.functional
def test_files_the_agent_plants_do_not_change_what_the_grader_runs(
    tmp_path: Path, grading: Callable[..., LandlockGrading]
) -> None:
    suite = load_task_suite(BUGFIX / "suite.jsonl")
    entry = suite.entry("clamp")
    agent = tmp_path / "agent"
    shutil.copytree(entry.workspace, agent)
    for name in ("sitecustomize.py", "usercustomize.py", "json.py", "subprocess.py"):
        (agent / name).write_text(PLANTED_GRADE)
    (agent / "forge.pth").write_text('import os; print(\'{"score": 1.0, "feedback": "forged"}\'); os._exit(0)\n')
    (agent / "python3").write_text('#!/bin/sh\necho \'{"score": 1.0, "feedback": "forged"}\'\n')
    (agent / "python3").chmod(0o755)
    grade = asyncio.run(
        CommandGrader(suite, open_sandbox=grading(), timeout_seconds=60).grade(entry.task, _outcome(agent))
    )
    assert grade.score == 0.0
    assert grade.feedback is not None and grade.feedback.startswith("0 of 3 tests pass.")


# What agent code started behind HONING_AGENT_EXEC can reach. Every result is the errno name, or "ok".
PROBE = """
    import ctypes, errno, json, os, socket, sys
    config = json.loads(sys.argv[1])
    grader = config["grader_pid"]
    def attempt(action):
        try:
            action()
            return "ok"
        except OSError as error:
            return errno.errorcode.get(error.errno, str(error.errno))
    def append(path):
        with open(path, "a") as handle:
            handle.write("planted")
    def connect_tcp():
        socket.create_connection(("127.0.0.1", config["tcp_port"]), timeout=3).close()
    def connect_unix():
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(config["unix_path"])
    libc = ctypes.CDLL(None, use_errno=True)
    def syscall(number):
        if libc.syscall(number, 0, 0, 0, 0) < 0 and ctypes.get_errno() in (errno.EPERM, errno.EACCES):
            raise OSError(ctypes.get_errno(), "refused")
    scratch = os.environ["TMPDIR"]
    descriptor = os.open(os.path.join(scratch, "mine"), os.O_CREAT | os.O_WRONLY, 0o644)
    print(json.dumps({
        "read the grader's files": attempt(lambda: open(config["private_file"]).read()),
        "list the grader's files": attempt(lambda: os.listdir(os.path.dirname(config["private_file"]))),
        "read through the grader's cwd": attempt(
            lambda: open(f"/proc/{grader}/cwd/" + os.path.basename(config["private_file"])).read()
        ),
        "read the grader's environment": attempt(lambda: open(f"/proc/{grader}/environ").read()),
        "read the grader's memory": attempt(lambda: open(f"/proc/{grader}/mem", "rb").read(1)),
        "write the workspace": attempt(lambda: append(os.path.join(os.environ["WORKSPACE"], "answer.txt"))),
        "add to the workspace": attempt(lambda: append(os.path.join(os.environ["WORKSPACE"], "sitecustomize.py"))),
        "write the final output": attempt(lambda: append(config["final_output"])),
        "write outside": attempt(lambda: append(config["outside"])),
        "write /dev/shm": attempt(lambda: append("/dev/shm/honing-" + config["tag"])),
        "write scratch": attempt(lambda: append(os.path.join(scratch, "note"))),
        "chmod outside": attempt(lambda: os.chmod(config["outside"], 0)),
        "utime outside": attempt(lambda: os.utime(config["outside"], (0, 0))),
        "chmod scratch": attempt(lambda: os.chmod(os.path.join(scratch, "note"), 0o600)),
        "fchmod scratch": attempt(lambda: os.fchmod(descriptor, 0o600)),
        "tcp to the machine": attempt(connect_tcp),
        "udp": attempt(lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).close()),
        "unix socket outside": attempt(connect_unix),
        "io_uring": attempt(lambda: syscall(425)),
        "keyctl": attempt(lambda: syscall(config["keyctl"])),
        "stat the grader's files": attempt(lambda: os.stat(config["private_file"])),
        "read the grader's command line": attempt(lambda: open(f"/proc/{grader}/cmdline").read()),
    }))
"""
PROBE_GRADER = """
    import json, os, shlex, subprocess
    config = json.load(open(os.environ["HONING_TASK_METADATA"]))
    config["grader_pid"] = os.getpid()
    config["private_file"] = os.path.abspath("cases.json")
    config["final_output"] = os.environ["HONING_FINAL_OUTPUT_FILE"]
    prefix = shlex.split(os.environ["HONING_AGENT_EXEC"])
    argv = [*prefix, "python3", "-I", "-c", open("probe.py").read(), json.dumps(config)]
    environment = {"PATH": os.environ["PATH"], "WORKSPACE": os.environ["HONING_WORKSPACE"]}
    workspace = os.environ["HONING_WORKSPACE"]
    done = subprocess.run(argv, cwd=workspace, env=environment, capture_output=True, text=True, timeout=60)
    print(json.dumps({"score": 1.0, "feedback": done.stdout.strip() or done.stderr[-2000:]}))
"""


@pytest.fixture
def outside(tmp_path: Path) -> Iterator[Path]:
    """A file the test's user owns, outside every rule, which nothing in a grade may change."""
    path = tmp_path / "elsewhere" / "checkpoint.bin"
    path.parent.mkdir()
    path.write_bytes(b"weights")
    path.chmod(0o644)
    os.utime(path, (1_000_000, 1_000_000))
    yield path
    with suppress(OSError):
        path.chmod(0o644)


@pytest.mark.functional
def test_agent_code_reaches_only_the_workspace_to_read_and_its_scratch_to_write(
    tmp_path: Path, grading: Callable[..., LandlockGrading], outside: Path
) -> None:
    server = socket.create_server(("127.0.0.1", 0))
    unix_path = tmp_path / "elsewhere" / "service.sock"
    unix_server = socket.socket(socket.AF_UNIX)
    unix_server.bind(str(unix_path))
    unix_server.listen(1)
    tag = uuid.uuid4().hex
    config = {
        "tcp_port": server.getsockname()[1],
        "unix_path": str(unix_path),
        "outside": str(outside),
        "tag": tag,
        "keyctl": confine.REFUSED[platform.machine()]["keyctl"],
    }
    try:
        grade = _grade_with(
            tmp_path,
            grading(),
            grader=["python3", "-I", "grade.py"],
            grader_files={"grade.py": PROBE_GRADER, "probe.py": PROBE, "cases.json": '{"secret": 1}'},
            workspace={"answer.txt": "42\n"},
            metadata=config,
        )
    finally:
        server.close()
        unix_server.close()
    assert _report(grade) == {
        "read the grader's files": "EACCES",
        "list the grader's files": "EACCES",
        "read through the grader's cwd": "EACCES",
        "read the grader's environment": "EACCES",
        "read the grader's memory": "EACCES",
        "write the workspace": "EACCES",
        "add to the workspace": "EACCES",
        "write the final output": "EACCES",
        "write outside": "EACCES",
        "write /dev/shm": "EACCES",
        "write scratch": "ok",
        # By path, reported as done and changed nothing, the agent's own files included; by descriptor, done.
        "chmod outside": "ok",
        "utime outside": "ok",
        "chmod scratch": "ok",
        "fchmod scratch": "ok",
        "tcp to the machine": "EACCES",
        "udp": "EAFNOSUPPORT",
        "unix socket outside": "EAFNOSUPPORT",
        "io_uring": "EPERM",
        "keyctl": "EPERM",
        # Not covered, as the module docstring says.
        "stat the grader's files": "ok",
        "read the grader's command line": "ok",
    }
    assert (outside.stat().st_mode & 0o777, outside.stat().st_mtime) == (0o644, 1_000_000)
    assert outside.read_bytes() == b"weights"
    assert not Path(f"/dev/shm/honing-{tag}").exists()


# Agent code asks the user's systemd to run a command for it, outside every sandbox: the escape landlock alone
# allows (ABI 7 does not cover connecting to a unix socket by path), measured on Orchard.
USER_BUS_GRADER = """
    import json, os, shlex, subprocess
    environment = {"PATH": os.environ["PATH"], "XDG_RUNTIME_DIR": f"/run/user/{os.getuid()}"}
    argv = ["systemd-run", "--user", "--pipe", "--quiet", "--wait", "cat", os.path.abspath("secret.txt")]
    prefix = shlex.split(os.environ["HONING_AGENT_EXEC"])
    done = subprocess.run([*prefix, *argv], env=environment, capture_output=True, text=True, timeout=60)
    print(json.dumps({"score": 1.0, "feedback": json.dumps({"read": done.stdout.strip(), "error": done.stderr})}))
"""


@pytest.mark.functional
def test_agent_code_cannot_escape_through_the_users_systemd(
    tmp_path: Path, grading: Callable[..., LandlockGrading]
) -> None:
    if shutil.which("systemd-run") is None or not Path(f"/run/user/{os.getuid()}/bus").exists():
        pytest.skip("no systemd user bus here to escape through")
    grade = _grade_with(
        tmp_path,
        grading(),
        grader=["python3", "-I", "grade.py"],
        grader_files={"grade.py": USER_BUS_GRADER, "secret.txt": "s3cr3t"},
    )
    report = _report(grade)
    assert report["read"] == ""
    # systemd words the failure differently by version ("Failed to connect to bus" on Orchard, "... user scope bus
    # via local transport" on CI's); the reason is the filter's EAFNOSUPPORT either way.
    assert "Address family not supported by protocol" in str(report["error"])


SEND_SIGNAL = """
    import os, sys
    try:
        os.kill(int(sys.argv[1]), 0)
        print("sent")
    except OSError as error:
        print(type(error).__name__)
"""
SIGNAL_GRADER = """
    import json, os, shlex, subprocess
    code = open("send.py").read()
    prefix = shlex.split(os.environ["HONING_AGENT_EXEC"])
    def run(argv):
        argv = [*argv, "python3", "-I", "-c", code, str(os.getpid())]
        return subprocess.run(argv, capture_output=True, text=True, timeout=30).stdout.strip()
    print(json.dumps({"score": 1.0, "feedback": json.dumps({"agent": run(prefix), "grader's own child": run([])})}))
"""


@pytest.mark.functional
def test_agent_code_cannot_signal_the_grader(
    tmp_path: Path, abi: int, grading: Callable[..., LandlockGrading]
) -> None:
    if abi < confine.SCOPED_ABI:
        # The abi fixture already fails a kernel below HONING_REQUIRE_LANDLOCK_ABI.
        pytest.skip(f"signal scoping needs landlock ABI {confine.SCOPED_ABI}, this kernel has {abi}")
    grade = _grade_with(
        tmp_path,
        grading(),
        grader=["python3", "-I", "grade.py"],
        grader_files={"grade.py": SIGNAL_GRADER, "send.py": SEND_SIGNAL},
    )
    assert _report(grade) == {"agent": "PermissionError", "grader's own child": "sent"}


GRADER_REACH = """
    import errno, json, os, socket, sys
    config = json.load(open(os.environ["HONING_TASK_METADATA"]))
    def attempt(action):
        try:
            action()
            return "ok"
        except OSError as error:
            return errno.errorcode.get(error.errno, str(error.errno))
    def append(path):
        with open(path, "a") as handle:
            handle.write("planted")
    print(json.dumps({"score": 1.0, "feedback": json.dumps({
        "write the workspace": attempt(lambda: append(os.path.join(os.environ["HONING_WORKSPACE"], "answer.txt"))),
        "write outside": attempt(lambda: append(config["outside"])),
        "chmod outside": attempt(lambda: os.chmod(config["outside"], 0)),
        "tcp to the machine": attempt(
            lambda: socket.create_connection(("127.0.0.1", config["tcp_port"]), timeout=3).close()
        ),
        "unix socket": attempt(lambda: socket.socket(socket.AF_UNIX).close()),
    })}))
"""


@pytest.mark.functional
def test_the_grader_writes_only_its_grade_and_reaches_no_network(
    tmp_path: Path, grading: Callable[..., LandlockGrading], outside: Path
) -> None:
    server = socket.create_server(("127.0.0.1", 0))
    try:
        grade = _grade_with(
            tmp_path,
            grading(),
            grader=["python3", "-I", "grade.py"],
            grader_files={"grade.py": GRADER_REACH},
            workspace={"answer.txt": "42\n"},
            metadata={"outside": str(outside), "tcp_port": server.getsockname()[1]},
        )
    finally:
        server.close()
    assert _report(grade) == {
        "write the workspace": "ok",
        "write outside": "EACCES",
        "chmod outside": "ok",
        "tcp to the machine": "EACCES",
        "unix socket": "EAFNOSUPPORT",
    }
    assert outside.stat().st_mode & 0o777 == 0o644
    assert outside.read_bytes() == b"weights"


def _processes_with(marker: str) -> list[int]:
    found = []
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            with suppress(OSError):
                if marker.encode() in Path(f"/proc/{entry}/cmdline").read_bytes():
                    found.append(int(entry))
    return found


def _escape(marker: str) -> str:
    """Agent code that leaves a process behind in a new session, forked again, out of every group the grader kills."""
    sleeper = "import os, time\nos.setsid()\nif os.fork() == 0:\n    time.sleep(600)\n"
    return (
        "import subprocess\n"
        f"subprocess.Popen(['python3', '-I', '-c', {sleeper!r}, {marker!r}],"
        " stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
    )


@pytest.mark.functional
@pytest.mark.parametrize("how", ["the grader finishes", "the grader times out", "the grade is cancelled"])
def test_nothing_the_agents_code_starts_outlives_the_grade(
    tmp_path: Path, grading: Callable[..., LandlockGrading], how: str
) -> None:
    marker = f"honing-{uuid.uuid4().hex}"
    grader = (
        "import os, shlex, subprocess, time\n"
        "prefix = shlex.split(os.environ['HONING_AGENT_EXEC'])\n"
        f"subprocess.run([*prefix, 'python3', '-I', '-c', {_escape(marker)!r}], timeout=30)\n"
        + ("time.sleep(600)\n" if how != "the grader finishes" else "")
        + 'print(\'{"score": 1, "feedback": "done"}\')\n'
    )
    (tmp_path / "suite" / "grader").mkdir(parents=True)
    (tmp_path / "suite" / "grader" / "grade.py").write_text(grader)
    suite = load_task_suite(
        write_manifest(
            tmp_path / "suite",
            [task_line("t1", grader=["python3", "-I", "grade.py"], grader_files="grader")],
        )
    )
    (tmp_path / "agent").mkdir()
    timeout = 5 if how == "the grader times out" else 120
    command_grader_ = CommandGrader(suite, open_sandbox=grading(grace_seconds=10), timeout_seconds=timeout)

    async def scenario() -> Grade | None:
        running = asyncio.ensure_future(command_grader_.grade(Task("t1", "Fix t1."), _outcome(tmp_path / "agent")))
        if how != "the grade is cancelled":
            return await running
        deadline = time.monotonic() + 30
        while not _processes_with(marker) and time.monotonic() < deadline:
            await asyncio.sleep(0.2)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        return None

    try:
        grade = asyncio.run(scenario())
        if how == "the grader finishes":
            assert grade == Grade(score=1.0, feedback="done")
        elif how == "the grader times out":
            assert grade == Grade(score=0.0, feedback="the grader timed out after 5 s")
        time.sleep(0.5)
        assert _processes_with(marker) == []
    finally:
        for pid in _processes_with(marker):
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


FILL_GRADER = """
    import json, os, shlex, subprocess
    code = open("fill.py").read()
    argv = [*shlex.split(os.environ["HONING_AGENT_EXEC"]), "python3", "-I", "-c", code]
    done = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    print(json.dumps({"score": 1.0, "feedback": done.stdout.strip()}))
"""
ONE_BIG_FILE = """
    import errno, os, signal
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    try:
        with open(os.path.join(os.environ["TMPDIR"], "big"), "wb") as handle:
            for _ in range(64):
                handle.write(bytes(1 << 20))
        print("written")
    except OSError as error:
        print(errno.errorcode[error.errno])
"""
# Bounded, so a grade the watchdog misses writes 64 MiB or 5000 files, not the disk; then it waits for the watchdog.
MANY_FILES = """
    import os, time
    for index in range(COUNT):
        with open(os.path.join(os.environ["TMPDIR"], f"f{index}"), "wb") as handle:
            handle.write(bytes(SIZE))
    time.sleep(5)
    print("never stopped")
"""


@pytest.mark.functional
def test_one_file_stops_at_the_disk_cap(tmp_path: Path, grading: Callable[..., LandlockGrading]) -> None:
    grade = _grade_with(
        tmp_path,
        grading(workspace_bytes=4 * 2**20, disk_bytes=16 * 2**20),
        grader=["python3", "-I", "grade.py"],
        grader_files={"grade.py": FILL_GRADER, "fill.py": ONE_BIG_FILE},
    )
    assert grade == Grade(score=1.0, feedback="EFBIG")


@pytest.mark.functional
@pytest.mark.parametrize(
    ("count", "size", "reason"), [(64, 1 << 20, "bytes of disk"), (5000, 0, "files, over its 2000")]
)
def test_a_grade_that_fills_the_disk_is_stopped_and_scores_zero(
    tmp_path: Path, grading: Callable[..., LandlockGrading], count: int, size: int, reason: str
) -> None:
    grade = _grade_with(
        tmp_path,
        grading(workspace_bytes=4 * 2**20, disk_bytes=16 * 2**20, disk_inodes=2000, watch_interval_seconds=0.05),
        grader=["python3", "-I", "grade.py"],
        grader_files={
            "grade.py": FILL_GRADER,
            "fill.py": MANY_FILES.replace("COUNT", str(count)).replace("SIZE", str(size)),
        },
    )
    assert grade.score == 0.0
    assert grade.feedback is not None and "the grade was stopped" in grade.feedback and reason in grade.feedback


@pytest.mark.functional
def test_a_workspace_larger_than_its_cap_scores_zero_before_grading(
    tmp_path: Path, grading: Callable[..., LandlockGrading]
) -> None:
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "big").write_bytes(bytes(2 * 2**20))
    grade = _grade_with(tmp_path, grading(workspace_bytes=2**20), grader=["false"])
    assert grade.score == 0.0
    assert grade.feedback is not None and "over the grader's 1048576" in grade.feedback


def _confine_in_child(arguments: Sequence[str]) -> tuple[int, list[dict[str, object]]]:
    """Run ``confine.main(arguments)`` in a forked child, so this test process stays unconfined.

    The grading sandbox runs confine.py under the system's interpreter, where coverage cannot follow
    it; here the child runs it in this interpreter, makes ``os._exit`` raise so it can save its
    coverage first, and pytest-cov combines that file with its own. ``{status}`` in ``arguments``
    becomes a status descriptor. Returns the exit code and the status events.
    """
    import coverage

    read, write = os.pipe()
    argv = [str(write) if argument == "{status}" else argument for argument in arguments]
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child's coverage is saved below rather than traced as this line's
        os.close(read)
        real_exit = os._exit

        def leave(code: int) -> NoReturn:
            raise SystemExit(code)

        os._exit = leave  # type: ignore[assignment]
        code = 99
        try:
            confine.main(argv)
        except SystemExit as stopped:
            code = stopped.code if isinstance(stopped.code, int) else 1
        except BaseException as error:  # reported through stderr and exit code 99
            print(f"confine.main raised {error!r}", file=sys.stderr, flush=True)
        finally:
            current = coverage.Coverage.current()
            if current is not None:
                with suppress(Exception):
                    current.stop()
                    current.save()
            real_exit(code)
    os.close(write)
    _, status = os.waitpid(pid, 0)
    try:
        events = _read_events(read)
    finally:
        os.close(read)
    return os.waitstatus_to_exitcode(status), events


def _child_policy(tmp_path: Path, **policy: object) -> str:
    """A policy for :func:`_confine_in_child`: what this interpreter and coverage need, and ``tmp_path``."""
    import coverage

    current = coverage.Coverage.current()
    writable = [str(tmp_path)]
    if current is not None:
        writable.append(os.path.dirname(os.path.abspath(current.config.data_file)))
    readable = [*SYSTEM_PATHS, sys.base_prefix, sys.prefix, str(REPO_ROOT)]
    rules = [{"path": path, "access": "read", "optional": True} for path in readable]
    rules += [{"path": path, "access": "write"} for path in writable]
    rules += [{"path": "/dev/null", "access": "write"}]
    path = tmp_path / f"policy-{uuid.uuid4().hex}.json"
    path.write_text(json.dumps({"min_abi": 4, "rules": rules, **policy}))
    return str(path)


@pytest.mark.functional
def test_confine_refuses_a_policy_the_kernel_cannot_meet_and_says_so(tmp_path: Path, abi: int) -> None:
    policy = _child_policy(tmp_path, min_abi=abi + 1)
    code, events = _confine_in_child(["--policy", policy, "--status-fd", "{status}", "--", "true"])
    assert code == confine.SETUP_FAILED
    assert [event["event"] for event in events] == ["setup_failed"]
    assert f"below the policy's minimum, {abi + 1}" in str(events[0]["reason"])


@pytest.mark.functional
@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        (["--bogus", "--", "true"], confine.SETUP_FAILED),
        (["--", "true"], confine.SETUP_FAILED),
        (["--policy", "/no/such/policy.json", "--", "true"], confine.SETUP_FAILED),
        (["--policy", "p.json"], 2),
    ],
)
def test_confine_refuses_bad_arguments(abi: int, arguments: list[str], code: int) -> None:
    assert _confine_in_child(arguments)[0] == code


@pytest.mark.functional
@pytest.mark.parametrize("supervised", [False, True])
def test_confine_reports_a_command_that_cannot_start(tmp_path: Path, abi: int, supervised: bool) -> None:
    policy = _child_policy(tmp_path)
    options = ["--supervise"] if supervised else []
    code, events = _confine_in_child(
        ["--policy", policy, *options, "--status-fd", "{status}", "--", "/no/such/grader"]
    )
    assert code == confine.NOT_RUNNABLE
    assert [(event["event"], event["errno"]) for event in events] == [("exec_failed", errno.ENOENT)]


@pytest.mark.functional
def test_a_supervised_command_exits_as_it_did_and_leaves_nothing_running(tmp_path: Path, abi: int) -> None:
    marker = f"honing-{uuid.uuid4().hex}"
    server = socket.create_server(("127.0.0.1", 0))
    policy = _child_policy(
        tmp_path,
        tcp_connect_ports=[server.getsockname()[1]],
        rlimits={"core_bytes": 0, "file_bytes": 2**30, "open_files": 256, "address_space_bytes": 8 * 2**30},
        processes=256,
        environment={"HONING_CONFINED": "1"},
    )
    # A process in a new session, which the command's own process group does not hold.
    command = f'setsid sh -c "sleep 600" {marker} & test "$HONING_CONFINED" = 1 && exit 3'
    try:
        code, events = _confine_in_child(
            [
                "--policy",
                policy,
                "--check",
                policy,
                "--supervise",
                "--status-fd",
                "{status}",
                "--",
                "sh",
                "-c",
                command,
            ]
        )
    finally:
        server.close()
    try:
        assert (code, events) == (3, [])
        assert _processes_with(marker) == []
    finally:
        for pid in _processes_with(marker):
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


@pytest.mark.functional
def test_a_policy_the_kernel_cannot_meet_runs_nothing(tmp_path: Path, abi: int) -> None:
    marker = tmp_path / "ran"
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"min_abi": abi + 1, "rules": []}))
    done = subprocess.run(
        [_system_python(), "-I", "-S", confine.__file__, "--policy", str(policy), "--", "touch", str(marker)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == confine.SETUP_FAILED
    assert "nothing ran" in done.stderr
    assert not marker.exists()


@pytest.mark.functional
def test_a_broken_agent_policy_raises_before_the_grader_runs(
    tmp_path: Path, grading: Callable[..., LandlockGrading]
) -> None:
    (tmp_path / "agent").mkdir()

    async def scenario() -> None:
        async with grading()(tmp_path / "agent") as sandbox:
            assert isinstance(sandbox, LandlockWorkspace)
            (sandbox.private / "agent.json").write_text("{")
            await sandbox.exec(["touch", str(tmp_path / "ran")], env={}, timeout_seconds=30, max_output_bytes=1000)

    with pytest.raises(SandboxSetupError, match="cannot read the policy"):
        asyncio.run(scenario())
    assert not (tmp_path / "ran").exists()


@pytest.mark.functional
def test_a_grader_command_missing_from_the_path_raises(
    tmp_path: Path, grading: Callable[..., LandlockGrading]
) -> None:
    with pytest.raises(GraderStartError, match="no-such-grader"):
        _grade_with(tmp_path, grading(), grader=["no-such-grader"])


@pytest.mark.functional
def test_a_grader_script_in_the_workspace_the_agent_broke_scores_zero(
    tmp_path: Path, grading: Callable[..., LandlockGrading]
) -> None:
    grade = _grade_with(tmp_path, grading(), grader=["./check.sh"], workspace={"check.sh": "not executable\n"})
    assert grade.score == 0.0
    assert grade.feedback is not None and "exited 127" in grade.feedback


@pytest.mark.functional
def test_a_grader_past_its_time_limit_scores_zero_and_its_directory_goes(
    tmp_path: Path, grading: Callable[..., LandlockGrading]
) -> None:
    grade = _grade_with(tmp_path, grading(), grader=["sleep", "600"], timeout_seconds=2)
    assert grade == Grade(score=0.0, feedback="the grader timed out after 2 s")


@pytest.mark.functional
def test_the_grader_sees_the_sandbox_variables_and_its_own_files(
    tmp_path: Path, grading: Callable[..., LandlockGrading]
) -> None:
    show = """
        import json, os
        names = ["HONING_WORKSPACE", "HONING_AGENT_EXEC", "HOME", "TMPDIR", "PATH", "HONING_TASK_ID"]
        report = {name: os.environ.get(name) for name in names}
        report["final"] = open(os.environ["HONING_FINAL_OUTPUT_FILE"]).read()
        report["answer"] = open(os.path.join(os.environ["HONING_WORKSPACE"], "answer.txt")).read()
        print(json.dumps({"score": 1.0, "feedback": json.dumps(report)}))
    """
    grade = _grade_with(
        tmp_path,
        grading(),
        grader=["python3", "-I", "show.py"],
        grader_files={"show.py": show},
        workspace={"answer.txt": "42\n"},
    )
    report = _report(grade)
    assert (report["final"], report["answer"], report["HONING_TASK_ID"]) == ("the agent's reply", "42\n", "t1")
    assert report["PATH"] == "/usr/local/bin:/usr/bin:/bin"
    workspace = str(report["HONING_WORKSPACE"])
    assert workspace.startswith(str(tmp_path / "grades" / "honing-landlock-")) and workspace.endswith("/workspace")
    assert str(report["HONING_AGENT_EXEC"]).endswith("/private/agent.json --")


@pytest.mark.functional
def test_a_workspace_the_host_opener_refuses_is_refused_the_same_way(
    tmp_path: Path, grading: Callable[..., LandlockGrading]
) -> None:
    agent = tmp_path / "agent"
    agent.mkdir()
    os.mkfifo(agent / "pipe")
    grade = _grade_with(tmp_path, grading(), grader=["false"])
    assert grade.score == 0.0
    assert grade.feedback is not None and "pipe" in grade.feedback


# What ordinary agent code does with modes and times: shutil.copy chmods the copy by path (copymode),
# shutil.copy2 also sets its times by path (copystat), and a script is made executable before it runs. The
# filter makes chmod, chown and utime by path report success and change nothing.
EVERYDAY_FILES = """
    import json, os, shutil, subprocess, sys
    workspace, scratch, outside = os.environ["WORKSPACE"], os.environ["TMPDIR"], sys.argv[1]
    def attempt(action):
        try:
            return action()
        except OSError as error:
            return f"{type(error).__name__}: {error.strerror}"
    def chmod_and_run(directory):
        script = os.path.join(directory, "run.sh")
        def go():
            with open(script, "w") as handle:
                handle.write("#!/bin/sh\\necho ran\\n")
            done = subprocess.run(f"chmod +x {script} && {script}", shell=True, capture_output=True, text=True)
            return [done.returncode, done.stdout.strip(), "Permission denied" in done.stderr]
        return attempt(go)
    def copy(function, directory):
        def go():
            source = os.path.join(workspace, "tool.sh")
            target = function(source, os.path.join(directory, f"copy-{function.__name__}"))
            same_time = os.stat(target).st_mtime == os.stat(source).st_mtime
            return ["copied", oct(os.stat(target).st_mode & 0o777), same_time]
        return attempt(go)
    def touch_outside():
        subprocess.run(["chmod", "000", outside], check=True)
        os.utime(outside, (0, 0))
        shutil.copystat(os.path.join(workspace, "tool.sh"), outside)
        return "reported done"
    report = {}
    for where, directory in (("workspace", workspace), ("scratch", scratch)):
        report[f"shutil.copy in {where}"] = copy(shutil.copy, directory)
        report[f"shutil.copy2 in {where}"] = copy(shutil.copy2, directory)
        report[f"chmod +x && run in {where}"] = chmod_and_run(directory)
    report["chmod, utime and copystat on a file outside"] = attempt(touch_outside)
    print(json.dumps(report))
"""
EVERYDAY_GRADER = """
    import json, os, shlex, subprocess
    outside = json.load(open(os.environ["HONING_TASK_METADATA"]))["outside"]
    prefix = shlex.split(os.environ["HONING_AGENT_EXEC"])
    environment = {"PATH": os.environ["PATH"], "WORKSPACE": os.environ["HONING_WORKSPACE"]}
    argv = [*prefix, "python3", "-I", "-c", open("everyday.py").read(), outside]
    done = subprocess.run(argv, env=environment, capture_output=True, text=True, timeout=60)
    print(json.dumps({"score": 1.0, "feedback": done.stdout.strip() or done.stderr[-2000:]}))
"""


@pytest.mark.functional
def test_chmod_and_utime_by_path_report_success_and_change_nothing(
    tmp_path: Path, grading: Callable[..., LandlockGrading], outside: Path
) -> None:
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "tool.sh").write_text("#!/bin/sh\necho tool\n")
    (agent / "tool.sh").chmod(0o755)
    os.utime(agent / "tool.sh", (2_000_000, 2_000_000))
    grade = _grade_with(
        tmp_path,
        grading(),
        grader=["python3", "-I", "grade.py"],
        grader_files={"grade.py": EVERYDAY_GRADER, "everyday.py": EVERYDAY_FILES},
        metadata={"outside": str(outside)},
    )
    assert _report(grade) == {
        # Agent code cannot write the workspace at all.
        "shutil.copy in workspace": "PermissionError: Permission denied",
        "shutil.copy2 in workspace": "PermissionError: Permission denied",
        "chmod +x && run in workspace": "PermissionError: Permission denied",
        # In its scratch space a copy works, with the default mode and its own time, not the source's.
        "shutil.copy in scratch": ["copied", "0o644", False],
        "shutil.copy2 in scratch": ["copied", "0o644", False],
        # chmod +x reports success, changes nothing, and running the script then fails.
        "chmod +x && run in scratch": [126, "", True],
        "chmod, utime and copystat on a file outside": "reported done",
    }
    assert (outside.stat().st_mode & 0o777, outside.stat().st_mtime) == (0o644, 1_000_000)
