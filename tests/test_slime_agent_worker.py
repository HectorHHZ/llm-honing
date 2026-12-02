"""The slime agent worker end to end: slime's real adapter and harness, a real container, a fake model and CLI.

Each test runs :class:`~honing.backends.slime.SlimeEpisodeRunner` with the real worker
in the slime agent environment (``scripts/setup-slime-agent-env.sh``, found through
``HONING_SLIME_AGENT_ENV``), on Docker. The policy is ``tests/fakes/sglang_generate.py``,
the tokenizer ``tests/fakes/byte_tokenizer``, and the CLI ``tests/fakes/claude_code/claude``,
baked into the test image as the real CLI is into ``integrations/claude-code/Dockerfile``.
The sandbox is on its restricted network, behind the egress proxy
(``honing/backends/docker/egress.Dockerfile``), with a read-only root and small tmpfs
mounts, as every episode's is.

They skip without Docker or the environment; ``HONING_REQUIRE_DOCKER=1`` and
``HONING_REQUIRE_SLIME_AGENT=1`` turn the skips into failures.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import pytest

from honing.backends.slime import (
    AgentEpisodeSettings,
    AgentWorkerError,
    ContainerLimits,
    SlimeAgentDeliveryProbe,
    SlimeEnvironment,
    SlimeEpisodeRunner,
)
from honing.backends.slime import agent_episode as files
from honing.backends.slime import agent_worker as worker
from honing.core import EpisodeOutcome, HarnessFile, HarnessSpec, PolicyEndpoint, PolicyRef, Task, run_graded
from honing.harness.graders import CommandGrader
from honing.harness.tasks import load_task_suite
from tests.conftest import REPO_ROOT, require
from tests.fakes import docker_images
from tests.fakes.harness import StaticPolicyEndpoints
from tests.fakes.model import FakeModelSource, FakeWorld
from tests.fakes.sglang_generate import FakeSGLang, agent_script, write_call

TOKENIZER = REPO_ROOT / "tests" / "fakes" / "byte_tokenizer"
SUITE = load_task_suite(REPO_ROOT / "integrations" / "python-bugfix" / "tasks" / "suite.jsonl")
FIX = (REPO_ROOT / "integrations" / "python-bugfix" / "tasks" / "clamp" / "reference" / "clamp.py").read_text()
SNAPSHOT = FakeModelSource(FakeWorld()).materialize(Path("unused"))
POLICY = PolicyRef(SNAPSHOT.checkpoint, SNAPSHOT.architecture, "master")
TASK = Task("clamp", SUITE.entry("clamp").prompt)
HARNESS = HarnessSpec(
    "claude_code",
    (
        ("CLAUDE.md", HarnessFile("instructions", "MARKER-INSTRUCTIONS: fix the bug and say so.\n")),
        ("skills/review/SKILL.md", HarnessFile("skill", "---\nname: review\n---\nReview.\n")),
        ("skills/lint.md", HarnessFile("skill", "---\nname: lint\n---\nLint.\n")),
        ("commands/fix.md", HarnessFile("command", "Fix it.\n")),
        ("settings.json", HarnessFile("settings", '{"markerSetting": true}\n')),
    ),
)
SOLVES = agent_script(write_call("/workspace/clamp.py", FIX), "Fixed clamp.")


def docker(*argv: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *argv], capture_output=True, text=True, check=check)


@pytest.fixture(scope="module")
def agent_env() -> Path:
    location = os.environ.get("HONING_SLIME_AGENT_ENV")
    if not location or not (Path(location) / "env" / "bin" / "python").is_file():
        require(
            "slime_agent",
            "HONING_SLIME_AGENT_ENV is not a slime agent environment; run scripts/setup-slime-agent-env.sh",
        )
    return Path(str(location))


@pytest.fixture(scope="module")
def base_image() -> str:
    return docker_images.sandbox_image()


@pytest.fixture(scope="module")
def image() -> str:
    return docker_images.agent_image()


@pytest.fixture(scope="module")
def proxy_image() -> str:
    return docker_images.proxy_image()


@pytest.fixture
def no_containers_left(tmp_path: Path) -> Iterator[None]:
    yield
    # Collect this test's containers and networks by episode prefix. Other tests run in parallel
    # under pytest-xdist. CI checks for leftovers once the whole file has run.
    records = tmp_path.glob(f"episodes/*/{files.EPISODE_FILE}")
    prefixes = [json.loads(record.read_text())["sandbox"]["name_prefix"] for record in records]
    left = [
        name
        for prefix in prefixes
        for name in docker("ps", "--all", "--filter", f"name={prefix}", "--format", "{{.Names}}").stdout.split()
    ]
    for name in left:
        docker("rm", "--force", name, check=False)
    networks = [
        name
        for prefix in prefixes
        for name in docker("network", "ls", "--filter", f"name={prefix}", "--format", "{{.Name}}").stdout.split()
    ]
    for name in networks:
        docker("network", "rm", "--force", name, check=False)
    assert (left, networks) == ([], []), f"left behind: {left} {networks}"


Make = Callable[..., SlimeEpisodeRunner]


@pytest.fixture
def make_runner(agent_env: Path, image: str, proxy_image: str, tmp_path: Path, no_containers_left: None) -> Make:
    def make(
        base_url: str, *, environ: Mapping[str, str | None] | None = None, **overrides: object
    ) -> SlimeEpisodeRunner:
        settings: dict[str, object] = {
            "image": image,
            "limits": ContainerLimits(cpus=1.0, memory_bytes=512 * 2**20, pids=256),
            "proxy_image": proxy_image,
            "workspace_bytes": 64 * 2**20,
            "tmp_bytes": 32 * 2**20,
            "home_bytes": 32 * 2**20,
            "process_headroom_bytes": 256 * 2**20,
            "time_budget_seconds": 120,
            "setup_timeout_seconds": 300,
            "worker_margin_seconds": 120,
            **overrides,
        }
        endpoint = PolicyEndpoint(base_url=base_url, tokenizer_location=str(TOKENIZER), served_model="fake")
        return SlimeEpisodeRunner(
            suite=SUITE,
            endpoints=StaticPolicyEndpoints({POLICY.checkpoint.checksum: endpoint}),
            environment=SlimeEnvironment(
                honing_root=REPO_ROOT,
                python=str(agent_env / "env" / "bin" / "python"),
                python_path=(str(agent_env / "slime"),),
            ),
            settings=AgentEpisodeSettings(**settings),  # type: ignore[arg-type]
            episodes=tmp_path / "episodes",
            environ={
                name: value
                for name, value in {**os.environ, "HF_HUB_OFFLINE": "1", **(environ or {})}.items()
                if value is not None
            },
        )

    return make


def run(runner: SlimeEpisodeRunner) -> EpisodeOutcome:
    return asyncio.run(runner.run(HARNESS, TASK, POLICY))


def result_of(outcome: EpisodeOutcome) -> dict[str, object]:
    assert outcome.workspace_location is not None
    return json.loads((Path(outcome.workspace_location).parent / files.RESULT_FILE).read_text())


def log_of(tmp_path: Path) -> str:
    (directory,) = (tmp_path / "episodes").iterdir()
    return (directory / files.LOG_FILE).read_text()


@pytest.mark.integration
@pytest.mark.slow
def test_an_episode_runs_through_slime_and_its_workspace_grades(make_runner: Make, tmp_path: Path) -> None:
    with FakeSGLang(SOLVES) as model:
        runner = make_runner(f"{model.url}/v1", max_new_tokens=1234, cli_extra_args="--fake-flag 'two words'")
        outcome = run(runner)
    assert (outcome.exit_code, outcome.final_output) == (0, "Fixed clamp.")
    out = Path(str(outcome.workspace_location))
    assert (out / "clamp.py").read_text() == FIX.strip()
    # Neither slime's directory nor the placed harness files come back with the workspace.
    assert sorted(path.name for path in out.iterdir()) == sorted(
        path.name for path in SUITE.entry("clamp").workspace.iterdir()
    )
    assert asyncio.run(CommandGrader(SUITE).grade(TASK, outcome)).score == 1.0

    # What the model saw: the instructions, the skills, the command, the settings, on every call.
    assert len(model.requests) == 2
    for request in model.requests:
        assert "MARKER-INSTRUCTIONS" in request.prompt
        assert "[skills] lint review" in request.prompt
        assert "[commands] fix.md" in request.prompt
        assert "[settings] markerSetting" in request.prompt
        assert request.sampling_params["max_new_tokens"] == 1234
    assert SlimeAgentDeliveryProbe().delivered(outcome, HARNESS) == {path: True for path, _ in HARNESS.files}

    result = result_of(outcome)
    assert (result["status"], result["agent_stopped_at_deadline"]) == ("completed", False)
    assert result["agent_processes_stopped"] == 0
    assert (result["turns"], result["upstream_errors"]) == (2, 0)
    # Token ids are bytes here, so the counts are the prompts' and the replies' byte lengths.
    assert result["input_tokens"] == sum(len(request.prompt.encode()) for request in model.requests)
    assert result["output_tokens"] == len(write_call("/workspace/clamp.py", FIX).encode()) + len(b"Fixed clamp.")
    assert result["cli_version"] == "0.0.1-fake (Claude Code)"
    assert result["model_info"] == {"model_path": "fake-byte-model", "tokenizer_path": "fake-byte-model"}
    assert "cost" not in json.dumps(result)

    transcript = Path(str(outcome.transcript_location)).read_text().splitlines()
    assert any(line.startswith("[fake-claude:unrecognized_model]") for line in transcript)
    init = json.loads(transcript[0])
    assert init["argv"][-2:] == ["--fake-flag", "two words"]
    log = log_of(tmp_path)
    assert "Task was destroyed" not in log and "Traceback" not in log, log
    # Successful requests are not logged, and the worker module runs once (no runpy double import).
    assert "aiohttp.access" not in log and "RuntimeWarning" not in log, log


@pytest.mark.integration
@pytest.mark.slow
def test_an_agent_past_its_time_budget_is_stopped_and_graded_on_what_it_left(
    make_runner: Make, tmp_path: Path
) -> None:
    with FakeSGLang(SOLVES, delay_seconds=40) as model:
        outcome = run(make_runner(model.url, time_budget_seconds=8))
    assert outcome.exit_code == -1
    result = result_of(outcome)
    assert (result["status"], result["agent_stopped_at_deadline"]) == ("time_budget_exceeded", True)
    assert asyncio.run(CommandGrader(SUITE).grade(TASK, outcome)).score < 1.0
    log = log_of(tmp_path)
    assert "Task was destroyed" not in log and "Traceback" not in log, log


@pytest.mark.integration
@pytest.mark.slow
def test_the_clis_own_exit_code_is_the_outcome(make_runner: Make) -> None:
    with FakeSGLang(agent_script(write_call("/workspace/clamp.py", FIX), "EXIT 3")) as model:
        outcome = run(make_runner(model.url))
    assert (outcome.exit_code, outcome.final_output) == (3, "EXIT 3")


@pytest.mark.integration
@pytest.mark.slow
def test_a_policy_server_that_fails_a_call_makes_the_episode_raise(make_runner: Make) -> None:
    with (
        FakeSGLang(SOLVES, status=500) as model,
        pytest.raises(AgentWorkerError, match="the policy server failed 1 of"),
    ):
        run(make_runner(model.url))


@pytest.mark.integration
def test_an_unreachable_policy_server_raises_before_any_sandbox(make_runner: Make) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.raises(AgentWorkerError, match="did not answer /get_model_info"):
        run(make_runner(f"http://127.0.0.1:{port}"))


@pytest.mark.integration
@pytest.mark.slow
def test_an_image_without_the_cli_raises(make_runner: Make, base_image: str) -> None:
    with FakeSGLang(SOLVES) as model, pytest.raises(AgentWorkerError, match="/usr/local/bin/claude does not run"):
        run(make_runner(model.url, image=base_image))


@pytest.mark.integration
@pytest.mark.slow
def test_a_cancelled_episode_stops_the_worker_which_removes_its_sandbox(make_runner: Make, tmp_path: Path) -> None:
    # The runner sends SIGTERM; the worker cancels its episode, so the sandbox goes on the way out and the
    # worker still writes result.json. The runner's own `docker rm` afterwards is only a backstop.
    with FakeSGLang(SOLVES, delay_seconds=60) as model:
        runner = make_runner(model.url)

        async def scenario() -> None:
            task = asyncio.ensure_future(runner.run(HARNESS, TASK, POLICY))
            for _ in range(600):
                if model.requests:
                    break
                await asyncio.sleep(0.1)
            assert model.requests, "the agent never called the model"
            task.cancel()
            await task

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(scenario())
    (directory,) = (tmp_path / "episodes").iterdir()
    result = json.loads((directory / files.RESULT_FILE).read_text())
    assert (result["status"], result["error"]) == ("infra_error", "the worker was terminated")
    assert "could not remove sandbox" not in (directory / files.LOG_FILE).read_text()


def docker_wrapper(directory: Path, cases: str) -> dict[str, str]:
    """A ``docker`` first on the worker's ``PATH`` that runs the bash ``cases`` on ``$1``, then the real docker."""
    real = shutil.which("docker")
    assert real is not None
    bin_dir = directory / "bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "docker"
    wrapper.write_text(f'#!/bin/bash\ncase "$1" in\n{cases}\nesac\nexec "{real}" "$@"\n')
    wrapper.chmod(0o755)
    return {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}


@pytest.mark.integration
def test_the_worker_never_pulls_a_missing_image(make_runner: Make, tmp_path: Path) -> None:
    # The runner's checks find the agent's image and the proxy's; the agent's is gone by the time the worker's
    # sandbox looks, the third inspection.
    pulls, seen = tmp_path / "pulls", tmp_path / "inspected"
    cases = (
        f'  pull) echo "$*" >> "{pulls}"; exit 1 ;;\n'
        f'  image) echo x >> "{seen}";'
        f' if [ "$(wc -l < "{seen}")" -gt 2 ]; then echo "No such image" >&2; exit 1; fi ;;'
    )
    with FakeSGLang(SOLVES) as model, pytest.raises(AgentWorkerError, match="is not present; build or pull it first"):
        run(make_runner(model.url, environ=docker_wrapper(tmp_path, cases)))
    assert not pulls.exists()


@pytest.mark.integration
@pytest.mark.slow
def test_creating_the_sandbox_counts_against_the_setup_timeout(make_runner: Make, tmp_path: Path) -> None:
    # A slow `docker create` stands in for a slow daemon, for the proxy and the sandbox alike. The rest of
    # the setup takes seconds, so only a timeout that covers creating them reports running past it.
    slow = docker_wrapper(tmp_path, "  create) sleep 30 ;;")
    with FakeSGLang(SOLVES) as model, pytest.raises(AgentWorkerError, match="setting up the sandbox ran past 10s"):
        run(make_runner(model.url, setup_timeout_seconds=10, environ=slow))
    assert model.requests == []


@pytest.mark.integration
@pytest.mark.slow
def test_an_agent_over_its_turn_cap_is_an_outcome_not_an_infrastructure_fault(make_runner: Make) -> None:
    # The adapter answers the call past max_turns_per_sid with a 429, which the fake CLI, like the
    # real one once it stops retrying, reports as an error and exits nonzero. That is the agent
    # running out of turns: the episode is graded, and nothing counts it as the policy server failing.
    with FakeSGLang(SOLVES) as model:
        outcome = run(make_runner(model.url, max_turns_per_sid=1))
    assert (outcome.exit_code, outcome.final_output) == (1, "API 429")
    assert len(model.requests) == 1
    result = result_of(outcome)
    assert (result["status"], result["turns"], result["upstream_errors"]) == ("completed", 1, 0)
    assert asyncio.run(CommandGrader(SUITE).grade(TASK, outcome)).score == 1.0


@pytest.mark.integration
@pytest.mark.slow
def test_processes_the_agent_left_running_are_stopped_before_the_copy_out(make_runner: Make, tmp_path: Path) -> None:
    # The CLI exits 0 but leaves a process that keeps rewriting a file. Were it still running, tar would
    # see the file change while reading it and fail, which the worker must report as its own fault.
    with FakeSGLang(agent_script(write_call("/workspace/clamp.py", FIX), "BACKGROUND")) as model:
        outcome = run(make_runner(model.url))
    assert (outcome.exit_code, outcome.final_output, outcome.failure) == (0, "BACKGROUND", None)
    assert (Path(str(outcome.workspace_location)) / "background.bin").is_file()
    result = result_of(outcome)
    assert (result["status"], result["agent_stopped_at_deadline"]) == ("completed", False)
    # The leftover writer: its shell, and the head it may be running at that moment.
    assert result["agent_processes_stopped"] >= 1
    assert asyncio.run(CommandGrader(SUITE).grade(TASK, outcome)).score == 1.0


@pytest.mark.integration
@pytest.mark.slow
def test_a_prompt_past_the_models_context_is_an_outcome_not_an_infrastructure_fault(make_runner: Make) -> None:
    # The server does not report its longest input, so slime sends the prompt and SGLang answers with its 400.
    # The worker hands the CLI an empty reply cut off at the length limit, as slime does when it stops first.
    with FakeSGLang(SOLVES, context_len=64, server_info=False) as model:
        outcome = run(make_runner(model.url))
    assert len(model.requests) == 1
    result = result_of(outcome)
    assert (result["status"], result["upstream_errors"], result["context_overflows"]) == ("completed", 0, 1)
    assert (result["turns"], result["max_context_tokens"]) == (0, 0)
    assert (outcome.exit_code, outcome.failure) == (0, None)
    assert asyncio.run(CommandGrader(SUITE).grade(TASK, outcome)).score < 1.0


@pytest.mark.integration
@pytest.mark.slow
def test_the_servers_longest_input_stops_the_agent_before_sglang_refuses(make_runner: Make) -> None:
    with FakeSGLang(SOLVES, context_len=64) as model:
        outcome = run(make_runner(model.url))
    assert model.requests == []
    result = result_of(outcome)
    assert (result["status"], result["context_overflows"], result["max_context_tokens"]) == ("completed", 0, 63)
    assert outcome.exit_code == 0


@pytest.mark.integration
@pytest.mark.slow
def test_the_context_limit_also_caps_the_reply_so_the_request_fits(make_runner: Make) -> None:
    # A limit well past the prompts: slime lowers max_new_tokens to what is left, so SGLang never refuses.
    with FakeSGLang(SOLVES, context_len=20_000) as model:
        outcome = run(make_runner(model.url, max_new_tokens=19_000))
    assert asyncio.run(CommandGrader(SUITE).grade(TASK, outcome)).score == 1.0
    for request in model.requests:
        assert len(request.prompt.encode()) + request.sampling_params["max_new_tokens"] <= 19_999
    assert result_of(outcome)["context_overflows"] == 0


@pytest.mark.integration
@pytest.mark.slow
def test_a_workspace_over_the_cap_grades_zero_with_the_reason(make_runner: Make, tmp_path: Path) -> None:
    with FakeSGLang(SOLVES) as model:
        record = asyncio.run(
            run_graded(make_runner(model.url, copy_out_max_bytes=2048), CommandGrader(SUITE), HARNESS, TASK, POLICY)
        )
    outcome = record.outcome
    assert (outcome.exit_code, outcome.workspace_location) == (0, None)
    assert outcome.failure == "the agent left a workspace larger than 2048 bytes as a tar; it was not copied back"
    assert (record.score, record.feedback) == (0.0, outcome.failure)
    (directory,) = (tmp_path / "episodes").iterdir()
    result = json.loads((directory / files.RESULT_FILE).read_text())
    assert (result["status"], result["workspace"]) == ("completed", None)


@pytest.mark.integration
@pytest.mark.slow
def test_files_that_differ_only_in_case_grade_zero_with_the_reason(make_runner: Make) -> None:
    # The task already has clamp.py; Clamp.py next to it would overwrite it on a case-insensitive disk.
    with FakeSGLang(agent_script(write_call("/workspace/Clamp.py", FIX), "Fixed.")) as model:
        record = asyncio.run(run_graded(make_runner(model.url), CommandGrader(SUITE), HARNESS, TASK, POLICY))
    assert record.outcome.workspace_location is None
    assert "('Clamp.py', 'clamp.py')" in str(record.outcome.failure)
    assert (record.score, record.feedback) == (0.0, record.outcome.failure)


@pytest.mark.integration
def test_a_tar_that_fails_fails_the_copy_out_command(image: str) -> None:
    # No /workspace: tar exits 2. With pipefail the pipeline says so; without it, base64's 0 would hide it.
    # The copy-out runs as root, as the sandbox's exec does by default.
    command = worker.copy_out_command((), 1024)
    failed = docker("run", "--rm", "--user", "root", "--entrypoint", "bash", image, "-c", command, check=False)
    assert failed.returncode == 2, failed
    ok = docker(
        "run",
        "--rm",
        "--user",
        "root",
        "--entrypoint",
        "bash",
        image,
        "-c",
        f"mkdir /workspace; {command}",
        check=False,
    )
    assert ok.returncode == 0, ok


# --- the restricted network and the disk caps, through the worker -------------------------------------------------

PROBE = REPO_ROOT / "tests" / "fakes" / "egress_probe.py"


def probing(spec: Mapping[str, object]) -> str:
    """A shell command for the fake CLI's ``RUN``: the probe, carried as base64 so no quoting can bite."""
    code = base64.b64encode(PROBE.read_bytes()).decode()
    return f"echo {code} | base64 -d > /tmp/probe.py && python3 /tmp/probe.py '{json.dumps(spec)}'"


def host_gateway_address(image: str) -> str:
    """The address ``host-gateway`` stands for: the Mac's side under colima, the bridge gateway on Linux."""
    hosts = docker("run", "--rm", "--add-host", "probe-host:host-gateway", image, "getent", "hosts", "probe-host")
    return hosts.stdout.split()[0]


@pytest.mark.integration
@pytest.mark.slow
def test_the_agent_reaches_the_adapter_and_not_the_policy_server_the_host_or_the_internet(
    make_runner: Make, image: str
) -> None:
    gateway = host_gateway_address(image)
    with FakeSGLang(lambda prompt: "ok") as model:
        port = int(model.url.rsplit(":", 1)[1].split("/")[0])
        spec = {
            "http": {"adapter": "$ANTHROPIC_BASE_URL/healthz"},
            # SGLang itself, whose admin routes take no key: by name, and at the address host-gateway reaches.
            "tcp": {
                "sglang_by_name": ["host.docker.internal", port],
                "sglang_by_address": [gateway, port],
                "internet": ["1.1.1.1", 443],
            },
            "udp": {"dns_server": ["1.1.1.1", 53]},
            "dns": [f"honing-{uuid.uuid4().hex}.example.com"],
        }
        # The probe expands $ANTHROPIC_BASE_URL itself: the URL the CLI was given, the proxy's.
        model.reply = agent_script(write_call("/workspace/note.txt", "probing"), f"RUN {probing(spec)}")
        outcome = run(make_runner(model.url))
    out = Path(str(outcome.workspace_location))
    assert (out / "run.code").read_text() == "0", (out / "run.out").read_text()
    seen = json.loads((out / "run.out").read_text())
    assert seen["http"]["adapter"].startswith("200"), seen
    assert seen["tcp"] == {
        "sglang_by_name": "no-answer",
        "sglang_by_address": "unreachable",
        "internet": "unreachable",
    }
    assert seen["udp"] == {"dns_server": "unreachable"}
    assert list(seen["dns"].values()) == ["no-answer"]
    assert [route["gateway"] for route in seen["routes"]] == ["00000000"], seen["routes"]
    assert seen["ipv6"] == ["lo"]


@pytest.mark.integration
@pytest.mark.slow
def test_an_agent_that_fills_its_workspace_gets_enospc_and_is_graded_on_what_it_left(
    make_runner: Make, tmp_path: Path
) -> None:
    # 64 MiB of zeros into a 16 MiB working directory. The CLI cannot write run.out on the full disk either, so it
    # crashes; the episode still ends as the agent's, with the workspace copied back at the cap.
    fill = "dd if=/dev/zero of=/workspace/fill bs=1M count=64"
    with FakeSGLang(agent_script(write_call("/workspace/note.txt", "filling"), f"RUN {fill}")) as model:
        outcome = run(make_runner(model.url, workspace_bytes=16 * 2**20))
    result = result_of(outcome)
    assert result["status"] == "completed"
    assert outcome.exit_code != 0
    size = (Path(str(outcome.workspace_location)) / "fill").stat().st_size
    assert 8 * 2**20 < size <= 16 * 2**20
    assert "No space left on device" in Path(str(outcome.transcript_location)).read_text()


@pytest.mark.integration
@pytest.mark.slow
def test_an_agent_that_makes_too_many_files_gets_enospc_and_is_graded_on_what_it_left(make_runner: Make) -> None:
    # Empty files take no pages, so only the file cap stops them. With every inode of the working directory used,
    # the CLI cannot create run.out either and crashes; the episode is still the agent's, copied back at the cap.
    tiny = (
        "python3 -c 'import os\n"
        "for n in range(5000):\n"
        '    os.close(os.open("/workspace/tiny-%d" % n, os.O_CREAT | os.O_WRONLY))\''
    )
    with FakeSGLang(agent_script(write_call("/workspace/note.txt", "filling"), f"RUN {tiny}")) as model:
        outcome = run(make_runner(model.url, workspace_inodes=300))
    result = result_of(outcome)
    assert result["status"] == "completed"
    assert outcome.exit_code != 0
    made = list(Path(str(outcome.workspace_location)).glob("tiny-*"))
    assert 250 < len(made) < 300
    assert "No space left on device" in Path(str(outcome.transcript_location)).read_text()


@pytest.mark.integration
@pytest.mark.slow
def test_an_agent_that_fills_tmp_waits_out_its_time_budget_and_is_graded(make_runner: Make) -> None:
    # Slime's launcher writes its done marker to /tmp (sandbox.py:108 at the pin). With /tmp full the marker never
    # appears, so slime waits until the budget runs out; the episode is graded on what the agent left.
    fill = "dd if=/dev/zero of=/tmp/fill bs=1M count=64; echo dd=$?"
    with FakeSGLang(agent_script(write_call("/workspace/note.txt", "filling"), f"RUN {fill}")) as model:
        started, started_wall = time.monotonic(), time.time()
        outcome = run(make_runner(model.url, time_budget_seconds=20))
    # Slime's deadline is on the wall clock (time.time(), sandbox.py:73 at the pin), which a clock step can move,
    # while the monotonic clock stops when the machine sleeps (macOS). A step or a pause shortens one of them, never
    # both, so slime waited out its budget if either shows 20 s; it fell 1.25 s short on the monotonic clock alone.
    assert max(time.monotonic() - started, time.time() - started_wall) >= 20
    result = result_of(outcome)
    assert (result["status"], outcome.exit_code) == ("time_budget_exceeded", -1)
    out = Path(str(outcome.workspace_location))
    assert "No space left on device" in (out / "run.out").read_text()
    assert (out / "note.txt").read_text() == "filling"


@pytest.mark.integration
@pytest.mark.slow
def test_an_open_network_runs_the_episode_without_a_proxy(make_runner: Make, tmp_path: Path) -> None:
    with FakeSGLang(SOLVES) as model:
        outcome = run(make_runner(model.url, network="open"))
    assert (outcome.exit_code, outcome.final_output) == (0, "Fixed clamp.")
    (directory,) = (tmp_path / "episodes").iterdir()
    state = json.loads((directory / files.STATE_FILE).read_text())
    assert (state["proxy_id"], state["network"]) == (None, None)
    assert "open bridge network" in (directory / files.LOG_FILE).read_text()


@pytest.mark.integration
@pytest.mark.slow
def test_the_real_cli_runs_an_episode_on_the_restricted_network(make_runner: Make) -> None:
    # integrations/claude-code/Dockerfile's image: the real CLI, which cannot reach npm's registry or anything but
    # the adapter here. The fake model answers every call with plain text, so the CLI ends after one turn.
    tag = "honing-claude-code:dev"
    if docker("image", "inspect", tag, check=False).returncode != 0:
        require("claude_code_image", f"build {tag} from integrations/claude-code/Dockerfile to run this")
    with FakeSGLang(lambda prompt: "Nothing to change.") as model:
        outcome = run(make_runner(model.url, image=tag))
    result = result_of(outcome)
    assert result["cli_version"] == "2.1.302 (Claude Code)"
    assert (result["status"], outcome.exit_code, result["upstream_errors"]) == ("completed", 0, 0)
    assert result["turns"] >= 1
    assert outcome.final_output == "Nothing to change."
