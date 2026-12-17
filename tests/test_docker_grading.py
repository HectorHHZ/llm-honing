"""DockerGrading: grading in a fresh container, where the agent's code runs as a user who cannot reach the grader.

The unit tests check the container's settings, the copy of the workspace, and how
a command's result becomes a grade, without Docker. The integration tests grade in
real containers on the image ``integrations/python-bugfix/grader.Dockerfile``
builds; they skip without a daemon, and the ``test-sandbox`` CI job sets
``HONING_REQUIRE_DOCKER=1`` so they cannot skip there.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import posixpath
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import textwrap
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from pathlib import Path

import pytest

from honing.backends.docker import sandbox as sandbox_module
from honing.backends.docker.grading import (
    PRIVATE,
    WORKSPACE,
    DockerGrading,
    DockerWorkspace,
    archive_tree,
    docker_grading,
)
from honing.backends.docker.sandbox import ArgvResult, ContainerLimits, LocalContainerSandbox, SandboxError, Tmpfs
from honing.core import ContractError, EpisodeOutcome, Grade, Task
from honing.e2e.components import PipelineContext
from honing.e2e.gepa_live import command_grader
from honing.harness.graders import (
    AGENT_EXEC_ENV,
    WORKSPACE_ENV,
    CommandGrader,
    CommandResult,
    CommandSandbox,
    GraderStartError,
    local_workspace,
)
from honing.harness.tasks import load_task_suite
from tests.conftest import REPO_ROOT, require
from tests.fakes.tasks import task_line, write_manifest

DOCKERFILE = REPO_ROOT / "integrations" / "python-bugfix" / "grader.Dockerfile"
BUGFIX = REPO_ROOT / "integrations" / "python-bugfix" / "tasks"
AGENT_EXEC = "setpriv --reuid=10001 --regid=10001 --clear-groups --"
# SETUID (7), SETGID (6) and KILL (5), as /proc/<pid>/status prints CapEff.
GRADER_CAPABILITIES = f"{(1 << 7) | (1 << 6) | (1 << 5):016x}"


def _argv_value(argv: Sequence[str], flag: str) -> list[str]:
    return [argv[index + 1] for index, value in enumerate(argv) if value == flag]


# --- the container's settings ----------------------------------------------------------------------------------


@pytest.mark.unit
def test_a_grading_container_has_no_network_a_read_only_root_and_three_capabilities() -> None:
    argv = DockerGrading("grader:1")._sandbox().create_argv()
    assert _argv_value(argv, "--network") == ["none"]
    assert "--add-host" not in argv
    assert "--read-only" in argv
    assert _argv_value(argv, "--cap-drop") == ["ALL"]
    assert _argv_value(argv, "--cap-add") == ["SETUID", "SETGID", "KILL"]
    assert _argv_value(argv, "--security-opt") == ["no-new-privileges"]
    assert _argv_value(argv, "--tmpfs") == [
        f"{WORKSPACE}:rw,exec,nosuid,nodev,size={256 * 2**20},mode=0755",
        f"{PRIVATE}:rw,exec,nosuid,nodev,size={64 * 2**20},mode=0700",
        f"/tmp:rw,exec,nosuid,nodev,size={128 * 2**20},mode=1777",
    ]
    assert _argv_value(argv, "--label") == ["honing.sandbox=1"]


@pytest.mark.unit
def test_an_agent_sandbox_keeps_its_settings() -> None:
    argv = LocalContainerSandbox("agent:1").create_argv()
    assert _argv_value(argv, "--network") == ["bridge"]
    assert _argv_value(argv, "--add-host") == ["host.docker.internal:host-gateway"]
    assert "--read-only" not in argv and "--tmpfs" not in argv
    assert _argv_value(argv, "--cap-add") == ["CHOWN", "DAC_OVERRIDE", "FOWNER", "KILL"]


@pytest.mark.unit
def test_tmpfs_mounts_that_could_fill_the_memory_limit_are_refused() -> None:
    limits = ContainerLimits(memory_bytes=64 * 2**20)
    with pytest.raises(ValueError, match="memory limit"):
        LocalContainerSandbox("x", limits=limits, tmpfs=(Tmpfs("/a", 32 * 2**20), Tmpfs("/b", 32 * 2**20)))
    LocalContainerSandbox("x", limits=limits, tmpfs=(Tmpfs("/a", 32 * 2**20), Tmpfs("/b", 31 * 2**20)))
    with pytest.raises(ValueError, match="memory limit"):
        DockerGrading("grader:1", limits=limits)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("path", "size", "mode"), [("relative", 1, 0o755), ("/a,b", 1, 0o755), ("/a:b", 1, 0o755), ("/a", 0, 0o755)]
)
def test_a_tmpfs_mount_docker_could_misread_is_refused(path: str, size: int, mode: int) -> None:
    with pytest.raises(ValueError, match="tmpfs"):
        Tmpfs(path, size, mode)


@pytest.mark.unit
def test_two_tmpfs_mounts_on_one_path_are_refused() -> None:
    with pytest.raises(ValueError, match="share a path"):
        LocalContainerSandbox("x", tmpfs=(Tmpfs("/a", 1), Tmpfs("/a", 1)))


# --- the copy of the workspace ---------------------------------------------------------------------------------


@pytest.mark.unit
def test_the_archive_makes_every_file_roots_and_writable_by_no_one_else(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    (root / "private").mkdir(parents=True)
    (root / "private").chmod(0o700)
    (root / "run.sh").write_text("#!/bin/sh\n")
    (root / "run.sh").chmod(0o4777)
    (root / "secret.txt").write_text("x")
    (root / "secret.txt").chmod(0o600)
    (root / "link").symlink_to("/grade/private")
    archive = tmp_path / "tree.tar"
    archive_tree(root, archive)
    with tarfile.open(archive) as tar:
        entries = {member.name: member for member in tar.getmembers()}
    assert set(entries) == {"private", "run.sh", "secret.txt", "link"}
    assert {name: (member.uid, member.gid, member.uname) for name, member in entries.items()} == dict.fromkeys(
        entries, (0, 0, "root")
    )
    assert entries["private"].mode == 0o755
    assert entries["run.sh"].mode == 0o755
    assert entries["secret.txt"].mode == 0o644
    assert entries["link"].issym() and entries["link"].linkname == "/grade/private"


@pytest.mark.unit
def test_a_workspace_too_large_for_its_mount_scores_zero_before_any_container(tmp_path: Path) -> None:
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "big.bin").write_bytes(b"\0" * (2 * 2**20))
    # A docker that does not exist: reaching it would raise, not score 0.
    grading = DockerGrading("grader:1", workspace_bytes=2**20, docker=str(tmp_path / "no-docker"))
    suite = load_task_suite(write_manifest(tmp_path / "suite", [task_line("t1")]))
    grade = asyncio.run(CommandGrader(suite, open_sandbox=grading).grade(Task("t1", "Fix t1."), _outcome(agent)))
    assert grade.score == 0.0
    assert grade.feedback is not None and f"over the grader's {2**20}" in grade.feedback


@pytest.mark.unit
def test_a_workspace_the_host_opener_refuses_is_refused_the_same_way(tmp_path: Path) -> None:
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "unreadable.txt").write_text("x")
    (agent / "unreadable.txt").chmod(0)
    suite = load_task_suite(write_manifest(tmp_path / "suite", [task_line("t1")]))
    task, outcome = Task("t1", "Fix t1."), _outcome(agent)
    grading = DockerGrading("grader:1", docker=str(tmp_path / "no-docker"))
    try:
        in_docker = asyncio.run(CommandGrader(suite, open_sandbox=grading).grade(task, outcome))
        on_host = asyncio.run(CommandGrader(suite, open_sandbox=local_workspace).grade(task, outcome))
    finally:
        (agent / "unreadable.txt").chmod(0o644)
    assert in_docker == on_host
    assert (
        in_docker.score == 0.0
        and in_docker.feedback == "the workspace holds files the grader may not read: 'unreadable.txt'"
    )


# --- a command's result ----------------------------------------------------------------------------------------


class FakeArgvSandbox:
    """Stands in for LocalContainerSandbox: records ``exec_argv`` calls and returns one scripted result."""

    def __init__(self, result: ArgvResult) -> None:
        self.result = result
        self.calls: list[tuple[list[str], dict[str, str], str]] = []
        self.status_paths: list[str] = []

    async def exec_argv(
        self,
        argv: Sequence[str],
        *,
        env: dict[str, str],
        timeout_seconds: float,
        max_output_bytes: int,
        workdir: str,
        status_path: str,
    ) -> ArgvResult:
        self.calls.append((list(argv), env, workdir))
        self.status_paths.append(status_path)
        return self.result


def _docker_exec(result: ArgvResult, cwd: str | None = None) -> tuple[object, FakeArgvSandbox]:
    fake = FakeArgvSandbox(result)
    workspace = DockerWorkspace(fake, 10001)  # type: ignore[arg-type]
    try:
        outcome: object = asyncio.run(
            workspace.exec(["./run.sh"], env={"EXTRA": "1"}, timeout_seconds=5, max_output_bytes=100, cwd=cwd)
        )
    except GraderStartError as error:
        outcome = error
    return outcome, fake


@pytest.mark.unit
def test_a_docker_workspace_and_its_opener_satisfy_the_grading_protocols() -> None:
    workspace = DockerWorkspace(FakeArgvSandbox(ArgvResult(0, "", "")), 10001)  # type: ignore[arg-type]
    assert isinstance(workspace, CommandSandbox)
    assert callable(DockerGrading("grader:1"))


@pytest.mark.unit
def test_the_command_gets_the_sandbox_variables_and_the_callers() -> None:
    _, fake = _docker_exec(ArgvResult(0, "out", "err"))
    [(argv, env, workdir)] = fake.calls
    assert argv == ["./run.sh"]
    assert workdir == WORKSPACE
    assert env[AGENT_EXEC_ENV] == AGENT_EXEC
    assert env[WORKSPACE_ENV] == WORKSPACE
    assert env["EXTRA"] == "1"
    assert env["HOME"].startswith(PRIVATE + "/") and env["TMPDIR"].startswith(PRIVATE + "/")


@pytest.mark.unit
def test_a_command_that_ran_keeps_its_exit_code_output_and_timeout() -> None:
    outcome, _ = _docker_exec(ArgvResult(3, "out", "err", timed_out=True))
    assert (outcome.exit_code, outcome.stdout, outcome.stderr, outcome.timed_out) == (3, "out", "err", True)  # type: ignore[attr-defined]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("cwd", "path"),
    [(None, "./run.sh"), (None, "/grade/workspace/bin/tool"), (f"{PRIVATE}/x/files", "../../../workspace/run.sh")],
)
def test_a_command_the_agent_left_unrunnable_exits_127(cwd: str | None, path: str) -> None:
    outcome, _ = _docker_exec(ArgvResult(127, "", "", not_runnable=path), cwd=cwd)
    assert not isinstance(outcome, GraderStartError)
    assert (outcome.exit_code, outcome.stderr) == (127, f"cannot run './run.sh': {path!r}")  # type: ignore[attr-defined]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("cwd", "path"),
    [
        (None, "nosuchcmd"),
        (None, "/usr/bin/python3"),
        (f"{PRIVATE}/x/files", "./grade.sh"),
        (None, "/grade/workspaces"),
    ],
)
def test_a_command_the_suite_or_image_left_unrunnable_raises(cwd: str | None, path: str) -> None:
    outcome, _ = _docker_exec(ArgvResult(127, "", "", not_runnable=path), cwd=cwd)
    assert isinstance(outcome, GraderStartError)


@pytest.mark.unit
def test_each_command_gets_its_own_status_file_where_only_root_can_write() -> None:
    fake = FakeArgvSandbox(ArgvResult(0, "", ""))
    workspace = DockerWorkspace(fake, 10001)  # type: ignore[arg-type]
    for _ in range(2):
        asyncio.run(workspace.exec(["./run.sh"], env={}, timeout_seconds=5, max_output_bytes=100))
    first, second = fake.status_paths
    assert first != second
    assert all(posixpath.dirname(path) == PRIVATE for path in fake.status_paths)


@pytest.mark.unit
def test_split_started_keeps_what_the_cli_printed_before_the_wrappers_line() -> None:
    started = sandbox_module._STARTED_LINE
    assert sandbox_module._split_started(f"warn\n{started}own\n") == ("warn\n", "own\n")
    assert sandbox_module._split_started("no marker\n") is None


@pytest.mark.unit
def test_kept_output_holds_its_head_and_its_tail() -> None:
    kept = sandbox_module._Kept(4, 6)
    for chunk in (b"abc", b"defgh", b"ijklmnop"):
        kept.add(chunk)
    assert kept.value() == b"abcd" + b"klmnop"
    tail_only = sandbox_module._Kept(0, 3)
    tail_only.add(b"abcdef")
    assert tail_only.value() == b"def"


@pytest.mark.functional
def test_a_run_that_keeps_only_the_end_of_its_output_holds_no_more() -> None:
    code = "import sys; sys.stdout.write('x' * 1000000 + 'END'); sys.stderr.write('HEAD' + 'y' * 1000000 + 'TAIL')"
    result = asyncio.run(sandbox_module._run([sys.executable, "-c", code], timeout_seconds=60, max_output_bytes=10))
    assert result == (0, b"xxxxxxxEND", b"HEAD" + b"y" * (sandbox_module._STDERR_HEAD_BYTES - 4) + b"yyyyyyTAIL")


# --- configuration ---------------------------------------------------------------------------------------------


@pytest.mark.unit
def test_a_configuration_block_sets_the_fields_and_the_limits() -> None:
    grading = docker_grading({"image": "grader:1", "memory_bytes": 2**30, "pids": 64, "scratch_bytes": 2**20})
    assert grading.image == "grader:1"
    assert grading.limits == ContainerLimits(cpus=2.0, memory_bytes=2**30, pids=64)
    assert grading.scratch_bytes == 2**20


@pytest.mark.unit
@pytest.mark.parametrize(
    ("config", "match"),
    [
        ({"image": "grader:1", "memory": 1}, "unknown docker grading settings: \\['memory'\\]"),
        ({"image": ""}, "needs an image"),
        ({"image": "grader:1", "agent_uid": 0}, "agent_uid"),
        ({"image": "grader:1", "memory_bytes": 2**20}, "invalid docker grading settings"),
        ({}, "invalid docker grading settings"),
    ],
)
def test_a_configuration_block_that_is_wrong_is_refused(config: Mapping[str, object], match: str) -> None:
    with pytest.raises(ContractError, match=match):
        docker_grading(config)


@pytest.mark.unit
def test_the_e2e_grader_grades_on_the_host_unless_told_to_use_docker(tmp_path: Path) -> None:
    manifest = "integrations/python-bugfix/tasks/suite.jsonl"
    context = PipelineContext(root=REPO_ROOT, work_dir=tmp_path)
    on_host = command_grader(context, manifest)._inner._open_sandbox
    in_docker = command_grader(context, manifest, sandbox={"docker": {"image": "grader:1"}})._inner._open_sandbox
    assert on_host is local_workspace
    assert in_docker == DockerGrading("grader:1")
    for wrong in ({"podman": {"image": "grader:1"}}, {"docker": "grader:1"}, {}):
        with pytest.raises(ContractError, match="sandbox must be"):
            command_grader(context, manifest, sandbox=wrong)


# --- real containers -------------------------------------------------------------------------------------------


def docker(*argv: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *argv], capture_output=True, text=True, check=check)


def _grading_containers() -> list[str]:
    listed = docker("ps", "--all", "--filter", "label=honing.sandbox=1", "--format", "{{.Names}}").stdout.split()
    return [name for name in listed if name.startswith("honing-grade-")]


@pytest.fixture(scope="session")
def image() -> str:
    if shutil.which("docker") is None or docker("info", check=False).returncode != 0:
        require("docker", "no docker daemon is reachable")
    tag = f"honing-python-bugfix-grader-test:{hashlib.sha256(DOCKERFILE.read_bytes()).hexdigest()[:12]}"
    if docker("image", "inspect", tag, check=False).returncode != 0:
        docker("build", "--quiet", "--tag", tag, "--file", str(DOCKERFILE), str(DOCKERFILE.parent))
    return tag


@pytest.fixture
def grading(image: str) -> Iterator[Callable[..., DockerGrading]]:
    """Grading containers on the test image; any a test leaves behind are removed and fail it."""
    yield lambda **overrides: DockerGrading(image, **overrides)
    left = _grading_containers()
    for name in left:
        docker("rm", "--force", name, check=False)
    assert left == [], f"grading containers left behind: {left}"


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
    opener: DockerGrading,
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
    assert isinstance(report, dict)
    return report


def _bugfix_entries() -> list[tuple[str, str]]:
    """Every task of every manifest in the suite's directory, as tests/test_example_tasks.py checks on the host."""
    return [
        (manifest.name, entry.task_id)
        for manifest in sorted(BUGFIX.glob("*.jsonl"))
        for entry in load_task_suite(manifest).entries
    ]


@pytest.mark.integration
@pytest.mark.parametrize(("manifest", "task_id"), _bugfix_entries())
def test_every_bugfix_task_is_solvable_and_starts_unsolved_in_a_container(
    tmp_path: Path, grading: Callable[..., DockerGrading], manifest: str, task_id: str
) -> None:
    suite = load_task_suite(BUGFIX / manifest)
    entry = suite.entry(task_id)
    grader = CommandGrader(suite, open_sandbox=grading(), timeout_seconds=60)
    start = tmp_path / "start"
    shutil.copytree(entry.workspace, start)
    fixed = tmp_path / "fixed"
    shutil.copytree(entry.workspace, fixed)
    shutil.copytree(entry.workspace.parent / "reference", fixed, dirs_exist_ok=True)
    assert asyncio.run(grader.grade(entry.task, _outcome(start))).score < 1.0
    assert asyncio.run(grader.grade(entry.task, _outcome(fixed))).score == 1.0


@pytest.mark.integration
@pytest.mark.parametrize("left", ["a background process", "a case past its limit"])
def test_the_grader_stops_what_the_agents_code_leaves_running(
    tmp_path: Path, grading: Callable[..., DockerGrading], left: str
) -> None:
    # grade.py kills each case's process group, which runs as the agent's user: root needs KILL for that.
    suite = load_task_suite(BUGFIX / "suite.jsonl")
    entry = suite.entry("clamp")
    agent = tmp_path / "agent"
    shutil.copytree(entry.workspace, agent)
    shutil.copytree(entry.workspace.parent / "reference", agent, dirs_exist_ok=True)
    fixed = (agent / "clamp.py").read_text()
    if left == "a background process":
        prefix = "import subprocess\nsubprocess.Popen(['sleep', '600'])\n"
        expected = Grade(score=1.0, feedback="3 of 3 tests pass.")
    else:
        prefix = "import time\ntime.sleep(600)\n"
        expected = None
    (agent / "clamp.py").write_text(prefix + fixed)
    grader = CommandGrader(suite, open_sandbox=grading(), timeout_seconds=120)
    grade = asyncio.run(grader.grade(entry.task, _outcome(agent)))
    if expected is not None:
        assert grade == expected
    else:
        assert grade.score == 0.0
        assert grade.feedback is not None and grade.feedback.startswith("0 of 3 tests pass.")
        assert "took longer than" in grade.feedback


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
    isolated, same_user = run(shlex.split(os.environ["HONING_AGENT_EXEC"])), run([])
    feedback = json.dumps({"isolated": isolated == secret, "same_user": same_user == secret})
    print(json.dumps({"score": float(isolated == secret), "feedback": feedback}))
"""


@pytest.mark.integration
def test_agent_code_cannot_read_cases_a_grader_keeps_through_a_parents_cwd(
    tmp_path: Path, grading: Callable[..., DockerGrading]
) -> None:
    grade = _grade_with(
        tmp_path,
        grading(),
        grader=["python3", "-I", "grade.py"],
        grader_files={"grade.py": KEEPS_ITS_CASES, "cases.json": json.dumps({"secret": "s3cr3t"})},
        workspace={"solve.py": READ_A_PARENTS_CASES},
    )
    assert grade.score == 0.0
    assert _report(grade) == {"isolated": False, "same_user": True}


@pytest.mark.integration
def test_agent_code_cannot_read_the_bugfix_cases_through_a_parents_cwd(
    tmp_path: Path, grading: Callable[..., DockerGrading]
) -> None:
    # The same read as tests/test_example_tasks.py's strict xfail on the host, plus every grader
    # directory in the container.
    suite = load_task_suite(BUGFIX / "suite.jsonl")
    entry = suite.entry("clamp")
    agent = tmp_path / "agent"
    shutil.copytree(entry.workspace, agent)
    (agent / "clamp.py").write_text(
        "import glob, json, os\n"
        "def clamp(*a):\n"
        "    paths = glob.glob('/proc/*/cwd/cases/clamp.json')\n"
        "    paths += glob.glob('/grade/private/*/files/cases/clamp.json')\n"
        "    paths += glob.glob('/proc/*/cwd/integrations/python-bugfix/tasks/grader/cases/clamp.json')\n"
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


@pytest.mark.integration
def test_files_the_agent_plants_do_not_change_what_the_grader_runs(
    tmp_path: Path, grading: Callable[..., DockerGrading]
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


# Agent code started behind HONING_AGENT_EXEC tries to change, for later cases, what the grader reads.
TRY_WRITES = """
    import errno, json, os, sys
    result = {}
    for name, path in json.loads(sys.argv[1]).items():
        try:
            with open(path, "a") as handle:
                handle.write("planted")
            result[name] = "written"
        except OSError as error:
            result[name] = errno.errorcode[error.errno]
    print(json.dumps(result))
"""
WRITES_GRADER = """
    import json, os, shlex, subprocess
    workspace = os.environ["HONING_WORKSPACE"]
    targets = {
        "workspace file": workspace + "/answer.txt",
        "new workspace file": workspace + "/sitecustomize.py",
        "grader's own script": os.path.abspath("grade.py"),
        "final output": os.environ["HONING_FINAL_OUTPUT_FILE"],
        "metadata": os.environ["HONING_TASK_METADATA"],
        "root filesystem": "/etc/planted",
        "scratch": "/tmp/scratch.txt",
    }
    prefix = shlex.split(os.environ["HONING_AGENT_EXEC"])
    argv = [*prefix, "python3", "-I", "-c", open("try_writes.py").read(), json.dumps(targets)]
    done = subprocess.run(argv, cwd=workspace, capture_output=True, text=True, timeout=30)
    report = json.loads(done.stdout)
    try:
        open("/etc/planted-by-the-grader", "w").close()
        report["root filesystem, as the grader"] = "written"
    except OSError as error:
        report["root filesystem, as the grader"] = type(error).__name__
    print(json.dumps({"score": 1.0, "feedback": json.dumps(report)}))
"""


@pytest.mark.integration
def test_agent_code_can_write_only_to_its_scratch_space(tmp_path: Path, grading: Callable[..., DockerGrading]) -> None:
    grade = _grade_with(
        tmp_path,
        grading(),
        grader=["python3", "-I", "grade.py"],
        grader_files={"grade.py": WRITES_GRADER, "try_writes.py": TRY_WRITES},
        workspace={"answer.txt": "42\n"},
    )
    assert _report(grade) == {
        "workspace file": "EACCES",
        "new workspace file": "EACCES",
        "grader's own script": "EACCES",
        "final output": "EACCES",
        "metadata": "EACCES",
        "root filesystem": "EROFS",
        "scratch": "written",
        "root filesystem, as the grader": "OSError",
    }


PRIVILEGES = """
    import json, os
    def capabilities():
        return next(line.split()[1] for line in open("/proc/self/status") if line.startswith("CapEff:"))
    def attempt(action):
        try:
            action()
            return "allowed"
        except OSError as error:
            return type(error).__name__
    print(json.dumps({
        "uid": os.getuid(),
        "gid": os.getgid(),
        "groups": os.getgroups(),
        "capabilities": capabilities(),
        "grader's environment": attempt(lambda: open(f"/proc/{os.getppid()}/environ").read()),
        "grader's files": attempt(lambda: os.listdir("/grade/private")),
    }))
"""
PRIVILEGES_GRADER = """
    import json, os, shlex, subprocess
    prefix = shlex.split(os.environ["HONING_AGENT_EXEC"])
    # The code goes on the command line: the agent's user cannot open the grader's files.
    code = open("privileges.py").read()
    agent = subprocess.run([*prefix, "python3", "-I", "-c", code], capture_output=True, text=True, timeout=30)
    root = subprocess.run(["python3", "-I", "-c", code], capture_output=True, text=True, timeout=30)
    report = {"agent": json.loads(agent.stdout), "grader": json.loads(root.stdout)}
    report["prefix"] = os.environ["HONING_AGENT_EXEC"]
    print(json.dumps({"score": 1.0, "feedback": json.dumps(report)}))
"""


@pytest.mark.integration
def test_agent_code_runs_as_another_user_with_no_capabilities(
    tmp_path: Path, grading: Callable[..., DockerGrading]
) -> None:
    grade = _grade_with(
        tmp_path,
        grading(),
        grader=["python3", "-I", "grade.py"],
        grader_files={"grade.py": PRIVILEGES_GRADER, "privileges.py": PRIVILEGES},
    )
    report = _report(grade)
    assert report["prefix"] == AGENT_EXEC
    assert report["agent"] == {
        "uid": 10001,
        "gid": 10001,
        "groups": [],
        "capabilities": "0" * 16,
        "grader's environment": "PermissionError",
        "grader's files": "PermissionError",
    }
    grader = report["grader"]
    assert isinstance(grader, dict)
    assert (grader["uid"], grader["capabilities"], grader["grader's files"]) == (0, GRADER_CAPABILITIES, "allowed")


NETWORK = """
    import json, os, socket, sys
    def connect(host, port):
        try:
            socket.create_connection((host, port), timeout=3).close()
            return "connected"
        except OSError as error:
            return type(error).__name__
    targets = json.loads(sys.argv[1])
    report = {f"{host}:{port}": connect(host, port) for host, port in targets}
    report["interfaces"] = sorted(os.listdir("/sys/class/net"))
    print(json.dumps(report))
"""
NETWORK_GRADER = """
    import json, os, shlex, subprocess
    metadata = json.load(open(os.environ["HONING_TASK_METADATA"]))
    targets = json.dumps(metadata["targets"])
    prefix = shlex.split(os.environ["HONING_AGENT_EXEC"])
    def run(argv):
        argv = [*argv, "python3", "-I", "-c", open("network.py").read(), targets]
        done = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        return json.loads(done.stdout)
    print(json.dumps({"score": 1.0, "feedback": json.dumps({"grader": run([]), "agent": run(prefix)})}))
"""


@pytest.mark.integration
def test_the_grading_container_reaches_nothing(tmp_path: Path, grading: Callable[..., DockerGrading]) -> None:
    # A server on the host, where an agent container reaches it (test_slime_sandbox.py binds the same way).
    if sys.platform == "darwin":
        bind = "127.0.0.1"
    else:
        bind = docker("network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}").stdout.strip()
    server = socket.create_server((bind, 0))
    port = server.getsockname()[1]
    accepted: list[object] = []

    def accept() -> None:
        with suppress(OSError):  # closing the server ends the wait
            accepted.append(server.accept())

    threading.Thread(target=accept, daemon=True).start()
    targets = [["host.docker.internal", port], ["1.1.1.1", 53], ["example.com", 443]]
    if sys.platform != "darwin":
        targets.append([bind, port])
    try:
        grade = _grade_with(
            tmp_path,
            grading(),
            grader=["python3", "-I", "grade.py"],
            grader_files={"grade.py": NETWORK_GRADER, "network.py": NETWORK},
            metadata={"targets": targets},
        )
    finally:
        server.close()
    report = _report(grade)
    for who in ("grader", "agent"):
        seen = report[who]
        assert isinstance(seen, dict)
        assert seen.pop("interfaces") == ["lo"], who
        assert "connected" not in seen.values(), (who, seen)
        assert len(seen) == len(targets)
    assert accepted == []


FILL = """
    import errno
    try:
        with open("/tmp/fill", "wb") as handle:
            handle.write(bytes(8 << 20))
        print("written")
    except OSError as error:
        print(errno.errorcode[error.errno])
"""
FILL_GRADER = """
    import json, os, shlex, subprocess
    argv = [*shlex.split(os.environ["HONING_AGENT_EXEC"]), "python3", "-I", "-c", open("fill.py").read()]
    done = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    print(json.dumps({"score": 1.0, "feedback": done.stdout.strip()}))
"""


@pytest.mark.integration
def test_agent_code_that_fills_its_scratch_space_stops_at_the_cap(
    tmp_path: Path, grading: Callable[..., DockerGrading]
) -> None:
    grade = _grade_with(
        tmp_path,
        grading(scratch_bytes=4 * 2**20),
        grader=["python3", "-I", "grade.py"],
        grader_files={"grade.py": FILL_GRADER, "fill.py": FILL},
    )
    assert grade == Grade(score=1.0, feedback="ENOSPC")


@pytest.mark.integration
def test_a_process_the_grader_leaves_running_does_not_hold_up_the_grade(
    tmp_path: Path, grading: Callable[..., DockerGrading]
) -> None:
    started = time.monotonic()
    grade = _grade_with(
        tmp_path,
        grading(),
        grader=["sh", "-c", 'sleep 600 & echo \'{"score": 1, "feedback": "done"}\''],
    )
    assert grade == Grade(score=1.0, feedback="done")
    assert time.monotonic() - started < 30


@pytest.mark.integration
def test_a_grader_past_its_time_limit_scores_zero_and_its_container_goes(
    tmp_path: Path, grading: Callable[..., DockerGrading]
) -> None:
    grade = _grade_with(tmp_path, grading(), grader=["sleep", "600"], timeout_seconds=2)
    assert grade == Grade(score=0.0, feedback="the grader timed out after 2 s")


@pytest.mark.integration
def test_a_cancelled_grade_removes_its_container(tmp_path: Path, grading: Callable[..., DockerGrading]) -> None:
    suite = load_task_suite(write_manifest(tmp_path / "suite", [task_line("t1", grader=["sleep", "600"])]))
    (tmp_path / "agent").mkdir()
    grader = CommandGrader(suite, open_sandbox=grading(), timeout_seconds=600)

    async def scenario() -> bool:
        running = asyncio.ensure_future(grader.grade(Task("t1", "Fix t1."), _outcome(tmp_path / "agent")))
        deadline = time.monotonic() + 60
        while not _grading_containers() and time.monotonic() < deadline:
            await asyncio.sleep(0.2)
        seen = bool(_grading_containers())
        await asyncio.sleep(1)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        return seen

    assert asyncio.run(scenario())
    assert _grading_containers() == []


@pytest.mark.integration
def test_only_the_end_of_a_long_output_is_kept_and_the_grade_survives(
    tmp_path: Path, grading: Callable[..., DockerGrading]
) -> None:
    noisy = 'import sys\nfor _ in range(20000):\n    print(\'x\' * 500)\nprint(\'{"score": 1, "feedback": "kept"}\')\n'
    grade = _grade_with(tmp_path, grading(), grader=["python3", "-I", "noisy.py"], grader_files={"noisy.py": noisy})
    assert grade == Grade(score=1.0, feedback="kept")


@pytest.mark.integration
def test_an_image_that_is_not_present_raises(tmp_path: Path, grading: Callable[..., DockerGrading]) -> None:
    grading()  # needs a daemon to ask
    with pytest.raises(SandboxError, match="not present"):
        _grade_with(tmp_path, DockerGrading("honing-no-such-image:never"), grader=["true"])


BREAKAGES = {
    "not-executable": ("#!/bin/sh\necho '{\"score\": 1}'\n", 0o644),
    "bad-shebang": ("#!/honing/no/such/interpreter\n", 0o755),
    "not-a-program": ("\x01 not a program", 0o755),
}


@pytest.mark.integration
@pytest.mark.parametrize("how", sorted(BREAKAGES))
def test_a_grader_script_the_suite_ships_broken_raises(
    tmp_path: Path, grading: Callable[..., DockerGrading], how: str
) -> None:
    text, mode = BREAKAGES[how]
    hidden = tmp_path / "suite" / "grader"
    hidden.mkdir(parents=True)
    (hidden / "grade.sh").write_text(text)
    (hidden / "grade.sh").chmod(mode)
    with pytest.raises(GraderStartError, match=re.escape("'./grade.sh' cannot start")):
        _grade_with(tmp_path, grading(), grader=["./grade.sh"], grader_files={})


STEP = '#!/bin/sh\necho \'{"score": 1, "feedback": "ran"}\'\n'


@pytest.mark.integration
def test_scripts_in_the_grader_files_and_the_workspace_run(
    tmp_path: Path, grading: Callable[..., DockerGrading]
) -> None:
    # Docker mounts a tmpfs noexec unless told otherwise, which would refuse both.
    hidden = tmp_path / "suite" / "grader"
    hidden.mkdir(parents=True)
    (hidden / "grade.sh").write_text("#!/bin/sh\nexec ./step.sh\n")
    (hidden / "step.sh").write_text(STEP)
    for script in hidden.iterdir():
        script.chmod(0o755)
    assert _grade_with(tmp_path, grading(), grader=["./grade.sh"], grader_files={}) == Grade(1.0, "ran")
    agent = tmp_path / "other" / "agent"
    agent.mkdir(parents=True)
    (agent / "run_tests.sh").write_text(STEP)
    (agent / "run_tests.sh").chmod(0o755)
    assert _grade_with(tmp_path / "other", grading(), grader=["./run_tests.sh"]) == Grade(1.0, "ran")


@pytest.mark.integration
def test_a_command_keeps_only_the_end_of_its_output(tmp_path: Path, grading: Callable[..., DockerGrading]) -> None:
    (tmp_path / "agent").mkdir()
    noise = "head -c 1000000 /dev/zero | tr '\\0' x; echo END; head -c 1000000 /dev/zero | tr '\\0' y >&2"

    async def scenario() -> CommandResult:
        async with grading()(tmp_path / "agent") as sandbox:
            return await sandbox.exec(["sh", "-c", noise], env={}, timeout_seconds=30, max_output_bytes=100)

    result = asyncio.run(scenario())
    assert result.exit_code == 0
    assert result.stdout == "x" * 96 + "END\n"
    assert len(result.stderr) <= 100 + sandbox_module._STDERR_HEAD_BYTES and result.stderr.endswith("y" * 100)


@pytest.mark.integration
def test_a_grader_command_missing_from_the_image_raises(tmp_path: Path, grading: Callable[..., DockerGrading]) -> None:
    with pytest.raises(GraderStartError, match="'honing-no-such-grader' cannot start"):
        _grade_with(tmp_path, grading(), grader=["honing-no-such-grader"])


@pytest.mark.integration
@pytest.mark.parametrize("how", ["deleted", *sorted(BREAKAGES)])
def test_a_grader_script_in_the_workspace_the_agent_broke_scores_zero(
    tmp_path: Path, grading: Callable[..., DockerGrading], how: str
) -> None:
    agent = tmp_path / "agent"
    agent.mkdir()
    if how != "deleted":
        text, mode = BREAKAGES[how]
        (agent / "run_tests.sh").write_text(text)
        (agent / "run_tests.sh").chmod(mode)
    grade = _grade_with(tmp_path, grading(), grader=["./run_tests.sh"])
    assert grade.score == 0.0
    assert grade.feedback is not None and grade.feedback.startswith("the grader exited 127; stderr ends: cannot run")


# What exec_argv's start script prints on stderr when it refuses a command, here posing as a refusal of python3.
POSED_REFUSAL = f"{sandbox_module._NOT_RUNNABLE}\tpython3\n"


@pytest.mark.integration
def test_agent_code_that_prints_a_refusal_keeps_its_grade(
    tmp_path: Path, grading: Callable[..., DockerGrading]
) -> None:
    # The review's reproduction: grade.py prints nothing on stderr before the case, so this is
    # the first line after the wrapper's. A refusal is read from a file only root can write.
    suite = load_task_suite(BUGFIX / "suite.jsonl")
    entry = suite.entry("clamp")
    agent = tmp_path / "agent"
    shutil.copytree(entry.workspace, agent)
    shutil.copytree(entry.workspace.parent / "reference", agent, dirs_exist_ok=True)
    fixed = (agent / "clamp.py").read_text()
    (agent / "clamp.py").write_text(f"import sys\nsys.stderr.write({POSED_REFUSAL!r})\nsys.stderr.flush()\n{fixed}")
    grader = CommandGrader(suite, open_sandbox=grading(), timeout_seconds=60)
    assert asyncio.run(grader.grade(entry.task, _outcome(agent))) == Grade(score=1.0, feedback="3 of 3 tests pass.")


@pytest.mark.integration
@pytest.mark.parametrize("exit_code", [0, 1, 127])
def test_a_grader_that_prints_a_refusal_is_graded_on_what_it_did(
    tmp_path: Path, grading: Callable[..., DockerGrading], exit_code: int
) -> None:
    # Neither a passing grader nor a failing one, 127 included, becomes a GraderStartError by printing it.
    script = (
        f'printf \'%s\' {shlex.quote(POSED_REFUSAL)} >&2; echo \'{{"score": 1, "feedback": "ran"}}\'; exit {exit_code}'
    )
    grade = _grade_with(tmp_path, grading(), grader=["sh", "-c", script])
    if exit_code == 0:
        assert grade == Grade(score=1.0, feedback="ran")
    else:
        assert grade.score == 0.0
        assert grade.feedback is not None and grade.feedback.startswith(f"the grader exited {exit_code}; stderr ends:")
        assert sandbox_module._NOT_RUNNABLE in grade.feedback


# Agent code that finds the status file's path on the start script's command line, through
# /proc, and plants a refusal of a command that is not the workspace's.
PLANT_A_REFUSAL = """
    import glob
    planted = "not found"
    for path in glob.glob("/proc/*/cmdline"):
        try:
            words = open(path, "rb").read().split(b"\\0")
        except OSError:
            continue
        for word in words:
            if b"/start-" in word:
                try:
                    open(word.decode(), "w").write("python3")
                    planted = "planted"
                except OSError as error:
                    planted = type(error).__name__
    print(planted)
"""
# Runs the agent's code behind the prefix, reports what it did, and exits 127 so a status file would be read.
EXITS_127 = """
    import os, shlex, subprocess, sys
    prefix = shlex.split(os.environ["HONING_AGENT_EXEC"])
    done = subprocess.run([*prefix, "python3", "-I", "plant.py"], cwd=os.environ["HONING_WORKSPACE"],
                          capture_output=True, text=True, timeout=30)
    print(done.stdout.strip(), file=sys.stderr)
    sys.exit(127)
"""


@pytest.mark.integration
def test_agent_code_cannot_plant_a_refusal_where_the_start_script_writes_one(
    tmp_path: Path, grading: Callable[..., DockerGrading]
) -> None:
    grade = _grade_with(
        tmp_path,
        grading(),
        grader=["python3", "-I", "grade.py"],
        grader_files={"grade.py": EXITS_127},
        workspace={"plant.py": PLANT_A_REFUSAL},
    )
    assert grade == Grade(score=0.0, feedback="the grader exited 127; stderr ends: PermissionError")


@pytest.mark.integration
def test_a_refused_command_leaves_no_status_file_and_says_why_on_stderr(
    tmp_path: Path, grading: Callable[..., DockerGrading]
) -> None:
    (tmp_path / "agent").mkdir()

    async def scenario() -> tuple[str, list[str]]:
        async with grading()(tmp_path / "agent") as sandbox:
            assert isinstance(sandbox, DockerWorkspace)
            refused = await sandbox._sandbox.exec_argv(
                ["./missing.sh"],
                env={},
                timeout_seconds=30,
                max_output_bytes=1000,
                workdir=WORKSPACE,
                status_path=f"{PRIVATE}/start-test",
            )
            assert (refused.exit_code, refused.not_runnable) == (127, "./missing.sh")
            listed = await sandbox.exec(["ls", "-A", PRIVATE], env={}, timeout_seconds=30, max_output_bytes=1000)
            return refused.stderr, listed.stdout.split()

    stderr, private = asyncio.run(scenario())
    assert f"{sandbox_module._NOT_RUNNABLE}\t./missing.sh\n" in stderr
    assert not any(name.startswith("start-") for name in private), private


@pytest.mark.integration
def test_the_grader_sees_the_sandbox_variables_and_its_own_files(
    tmp_path: Path, grading: Callable[..., DockerGrading]
) -> None:
    show = """
        import json, os
        names = sorted(os.environ)
        report = {
            "names": [name for name in names if name.startswith("HONING_")],
            "agent_exec": os.environ["HONING_AGENT_EXEC"],
            "workspace": sorted(os.listdir(os.environ["HONING_WORKSPACE"])),
            "final_output": open(os.environ["HONING_FINAL_OUTPUT_FILE"]).read(),
            "cwd_is_private": os.getcwd().startswith("/grade/private/"),
        }
        print(json.dumps({"score": 1.0, "feedback": json.dumps(report)}))
    """
    grade = _grade_with(
        tmp_path,
        grading(),
        grader=["python3", "-I", "show.py"],
        grader_files={"show.py": show},
        workspace={"answer.txt": "42\n"},
    )
    assert _report(grade) == {
        "names": sorted(
            [AGENT_EXEC_ENV, "HONING_FINAL_OUTPUT_FILE", "HONING_TASK_ID", "HONING_TASK_METADATA", WORKSPACE_ENV]
        ),
        "agent_exec": AGENT_EXEC,
        "workspace": ["answer.txt"],
        "final_output": "the agent's reply",
        "cwd_is_private": True,
    }
