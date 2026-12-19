"""Claude Code episodes in an enroot sandbox: the episode file, the worker's choices, and the runner's checks.

The sandbox itself is tested in ``tests/test_enroot_sandbox.py``. Here the runner runs the fake
worker (``tests/fakes/slime_agent_worker.py``), as ``tests/test_slime_agent_runner.py`` does, and the
worker's helpers that need no Slime are called directly.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path

import pytest

from honing.backends.docker.sandbox import LocalContainerSandbox, SandboxError
from honing.backends.enroot.sandbox import AGENT_UID, EnrootSandbox
from honing.backends.slime import AgentEpisodeSettings, AgentWorkerError
from honing.backends.slime import agent_episode as files
from honing.backends.slime import agent_worker as worker
from honing.backends.slime.agent_runner import place_harness
from honing.core import ContractError, Task
from tests.test_slime_agent_runner import ENDPOINT, EVERY_KIND, POLICY, episode_dir, make_runner, removed, run

ENROOT_SETTINGS = {"runtime": files.RUNTIME_ENROOT}


@pytest.fixture
def docker_log(tmp_path: Path) -> Path:
    """Where the fake ``docker`` that ``make_runner`` puts on the worker's PATH logs its calls."""
    return tmp_path / "docker.log"


def _settings(tmp_path: Path, **overrides: object) -> AgentEpisodeSettings:
    image = tmp_path / "claude-code.sqsh"
    image.write_bytes(b"hsqs")
    return AgentEpisodeSettings(image=str(image), **{**ENROOT_SETTINGS, **overrides})  # type: ignore[arg-type]


def _episode(tmp_path: Path, **sandbox: object) -> files.Episode:
    """An episode read back from the runner's own ``episode.json``, with ``sandbox`` fields replaced."""
    runner = make_runner(tmp_path, settings=_settings(tmp_path))
    record = json.loads((_prepared(runner, tmp_path) / files.EPISODE_FILE).read_text())
    record["sandbox"].update(sandbox)
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(record))
    return files.read_episode(path)


def _prepared(runner, tmp_path: Path) -> Path:  # type: ignore[no-untyped-def]
    return runner._prepare(EVERY_KIND, Task("t1", "fix main.py"), POLICY, ENDPOINT, place_harness(EVERY_KIND))


# --- settings and the episode file --------------------------------------------------------------------------------


@pytest.mark.unit
def test_an_unknown_runtime_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="runtime must be one of"):
        AgentEpisodeSettings(image="x", runtime="podman")


@pytest.mark.unit
def test_an_enroot_sandbox_has_only_the_restricted_network(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="only the restricted network"):
        AgentEpisodeSettings(image="x", runtime="enroot", network=files.NETWORK_OPEN)


@pytest.mark.unit
def test_the_runtime_and_its_directory_reach_the_worker(tmp_path: Path) -> None:
    episode = _episode(tmp_path)
    assert episode.runtime == files.RUNTIME_ENROOT
    assert episode.enroot_runtime_dir == files.ENROOT_RUNTIME_DIR
    assert episode.image == str(tmp_path / "claude-code.sqsh")


@pytest.mark.unit
def test_an_episode_file_without_a_runtime_is_a_docker_one(tmp_path: Path) -> None:
    episode = _episode(tmp_path, runtime=None, enroot_runtime_dir=None)
    assert (episode.runtime, episode.enroot_runtime_dir) == (files.RUNTIME_DOCKER, files.ENROOT_RUNTIME_DIR)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("sandbox", "message"),
    [
        ({"runtime": "podman"}, "runtime must be one of"),
        ({"network": files.NETWORK_OPEN}, "only the restricted network"),
    ],
)
def test_the_worker_refuses_a_bad_runtime(tmp_path: Path, sandbox: dict[str, object], message: str) -> None:
    with pytest.raises(files.EpisodeFileError, match=message):
        _episode(tmp_path, **sandbox)


# --- the worker's choices -----------------------------------------------------------------------------------------


@pytest.mark.unit
def test_the_adapter_listens_on_loopback_under_enroot_without_asking_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_docker(*args: object, **kwargs: object) -> None:
        raise AssertionError("docker was asked")

    monkeypatch.setattr(worker.subprocess, "run", no_docker)
    monkeypatch.setattr(worker.sys, "platform", "linux")
    episode = _episode(tmp_path)
    assert worker._bind_host(episode) == "127.0.0.1"
    record = json.loads((tmp_path / "edited.json").read_text())
    record["adapter"]["bind_host"] = "10.0.0.5"
    (tmp_path / "edited.json").write_text(json.dumps(record))
    assert worker._bind_host(files.read_episode(tmp_path / "edited.json")) == "10.0.0.5"


@pytest.mark.unit
def test_an_enroot_episode_gets_an_enroot_sandbox_whose_only_way_out_is_the_adapter(tmp_path: Path) -> None:
    episode = _episode(tmp_path, enroot_runtime_dir="/tmp/he")
    sandbox = worker._sandbox(episode, 43210)
    assert isinstance(sandbox, EnrootSandbox)
    assert sandbox.image == Path(episode.image)
    assert sandbox.directory.parent == Path("/tmp/he")
    assert sandbox.egress is not None
    assert (sandbox.egress.target_host, sandbox.egress.target_port) == ("127.0.0.1", 43210)
    assert [mount.path for mount in sandbox.tmpfs] == [files.WORKDIR, "/tmp", files.AGENT_HOME, files.RUN_DIR]
    # No IS_SANDBOX: the agent runs as AGENT_UID, not root, so Claude Code's root check passes without it.
    assert sandbox.environment == {"GIT_CONFIG_SYSTEM": files.GIT_CONFIG_SYSTEM, "DISABLE_AUTOUPDATER": "1"}
    assert sandbox.lifetime_seconds == episode.lifetime_seconds
    assert sandbox.sandbox_id.startswith(episode.name_prefix)
    assert worker._route(episode, 43210) is None
    assert worker._adapter_url(episode, None, sandbox, 43210) == sandbox.egress.url == "http://127.0.0.1:8080"


@pytest.mark.unit
def test_a_docker_episode_still_gets_a_docker_sandbox(tmp_path: Path) -> None:
    episode = _episode(tmp_path, runtime=files.RUNTIME_DOCKER)
    sandbox = worker._sandbox(episode, 43210)
    assert isinstance(sandbox, LocalContainerSandbox)
    assert sandbox.environment == {"GIT_CONFIG_SYSTEM": files.GIT_CONFIG_SYSTEM}
    assert worker._adapter_url(episode, None, sandbox, 43210) == f"http://{episode.adapter_alias}:43210"


@pytest.mark.unit
def test_state_names_the_enroot_sandbox_before_it_exists(tmp_path: Path) -> None:
    episode = _episode(tmp_path)
    result = worker._empty_result()
    route, sandbox = worker._containers(tmp_path, episode, result, 43210)
    state = json.loads((tmp_path / files.STATE_FILE).read_text())
    assert route is None
    assert isinstance(sandbox, EnrootSandbox)
    assert state == {
        "runtime": files.RUNTIME_ENROOT,
        "sandbox_id": sandbox.sandbox_id,
        "proxy_id": None,
        "network": None,
        "enroot_dir": str(sandbox.directory),
        "adapter_port": 43210,
    }
    assert not sandbox.directory.exists()


class _Stopping(EnrootSandbox):
    def __init__(self, answer: int | SandboxError) -> None:
        self.answer = answer

    async def stop_agent(self) -> int:
        if isinstance(self.answer, SandboxError):
            raise self.answer
        return self.answer

    async def exec(self, *args: object, **kwargs: object) -> tuple[int, str, str]:
        raise AssertionError("pkill must not run in an enroot sandbox")


@pytest.mark.unit
def test_an_enroot_agent_is_stopped_by_the_sandbox_not_by_pkill() -> None:
    assert asyncio.run(worker._stop_agent(_Stopping(3))) == 3


@pytest.mark.unit
def test_an_enroot_agent_that_outlives_the_stop_is_an_infrastructure_fault() -> None:
    with pytest.raises(worker._InfraError, match="outlived kill"):
        asyncio.run(worker._stop_agent(_Stopping(SandboxError("the agent's processes outlived kill in x"))))


# --- the runner ---------------------------------------------------------------------------------------------------


def _tools(tmp_path: Path, *names: str) -> dict[str, str]:
    """An environment whose PATH has stand-ins for ``names`` (they are never run here) before the real PATH."""
    bin_dir = tmp_path / "tools"
    bin_dir.mkdir(exist_ok=True)
    for name in names:
        tool = bin_dir / name
        tool.write_text("#!/bin/sh\nexit 1\n")
        tool.chmod(0o755)
    return {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "HOME": "/home/tester"}


@pytest.mark.functional
def test_an_enroot_episode_runs_without_asking_docker(tmp_path: Path, docker_log: Path) -> None:
    runner = make_runner(tmp_path, settings=_settings(tmp_path), environ=_tools(tmp_path, "enroot", "nsenter"))
    outcome = run(runner)
    assert outcome.exit_code == 0 and outcome.failure is None
    assert not docker_log.exists(), "an enroot episode called docker"
    state = json.loads((episode_dir(tmp_path) / files.STATE_FILE).read_text())
    assert state["runtime"] == files.RUNTIME_ENROOT


@pytest.mark.functional
def test_the_worker_gets_an_absolute_enroot_image_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    image = tmp_path / "claude.sqsh"
    image.write_bytes(b"hsqs")
    settings = AgentEpisodeSettings(image=image.name, runtime="enroot")
    runner = make_runner(tmp_path, settings=settings, environ=_tools(tmp_path, "enroot", "nsenter"))
    assert run(runner).exit_code == 0
    directory = episode_dir(tmp_path)
    seen = json.loads((directory / "fake_env.json").read_text())
    assert Path(seen["cwd"]) == directory.resolve()
    assert Path(seen["cwd"]) != Path.cwd()
    assert seen["image_header"] == "hsqs"
    episode = files.read_episode(directory / files.EPISODE_FILE)
    assert episode.image == str(image.resolve())


@pytest.mark.unit
def test_the_runner_removes_the_enroot_directory_from_outside_the_worker_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Keep the absolute path short enough for the egress socket on macOS too.
    monkeypatch.chdir("/")
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="") as root:
        runtime = Path(root) / "rt"
        settings = _settings(tmp_path, enroot_runtime_dir=str(runtime.relative_to("/")))
        runner = make_runner(tmp_path, settings=settings)
        runner._proc = tmp_path / "empty-proc"
        directory = _prepared(runner, tmp_path)
        with monkeypatch.context() as worker_cwd:
            worker_cwd.chdir(directory)
            episode = files.read_episode(directory / files.EPISODE_FILE)
            _, sandbox = worker._containers(directory, episode, worker._empty_result(), 43210)
            assert isinstance(sandbox, EnrootSandbox)
            created = sandbox.directory.absolute()
            created.mkdir(parents=True)

        state = json.loads((directory / files.STATE_FILE).read_text())
        asyncio.run(runner._remove_enroot(state))
        assert not created.exists()
        assert created.parent == runtime


@pytest.mark.unit
def test_the_absolute_enroot_runtime_directory_must_fit_the_socket_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ContractError, match=r"enroot_runtime_dir is too long.*longer than 100 bytes") as error:
        make_runner(tmp_path, settings=_settings(tmp_path, enroot_runtime_dir="rt"))
    assert str(Path.cwd() / "rt") in str(error.value)


@pytest.mark.functional
def test_a_missing_enroot_image_raises_before_any_episode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    settings = AgentEpisodeSettings(image="absent.sqsh", runtime="enroot")
    runner = make_runner(tmp_path, settings=settings, environ=_tools(tmp_path, "enroot", "nsenter"))
    with pytest.raises(AgentWorkerError, match=r"absent\.sqsh is not a file"):
        run(runner)
    assert not (tmp_path / "episodes").exists()


@pytest.mark.functional
@pytest.mark.parametrize(("present", "missing"), [(("enroot",), "nsenter"), (("nsenter",), "enroot"), ((), "enroot")])
def test_enroot_and_nsenter_must_be_on_the_workers_path(
    tmp_path: Path, present: tuple[str, ...], missing: str
) -> None:
    environ = _tools(tmp_path, *present)
    environ["PATH"] = str(tmp_path / "tools")  # nothing else, so the machine's own tools are not found
    runner = make_runner(tmp_path, settings=_settings(tmp_path), environ=environ)
    with pytest.raises(AgentWorkerError, match=f"needs .*{missing}.* on the worker's PATH"):
        run(runner)


def _dead(pid: int) -> bool:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


@pytest.mark.integration  # starts subprocesses and waits on them
def test_a_killed_enroot_episode_takes_its_init_and_its_directory(
    tmp_path: Path, docker_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = tmp_path / "proc"
    proc.mkdir()
    monkeypatch.setattr(files, "PRE_LAUNCH_SECONDS", 0)
    monkeypatch.setattr(files, "STOP_AGENT_SECONDS", 0)
    monkeypatch.setattr(files, "COPY_OUT_SECONDS", 0)
    settings = _settings(
        tmp_path, time_budget_seconds=1, setup_timeout_seconds=1, worker_margin_seconds=1, sandbox_lifetime_seconds=10
    )
    environ = {**_tools(tmp_path, "enroot", "nsenter"), "FAKE_PROC": str(proc)}
    runner = make_runner(tmp_path, settings=settings, environ=environ, knobs={"sleep": 60, "init": True}, grace=1.0)
    runner._passthrough = (*runner._passthrough, "FAKE_PROC")
    runner._proc = proc
    with pytest.raises(AgentWorkerError, match="ran past 3s and was killed"):
        run(runner)
    directory = episode_dir(tmp_path)
    init = int((directory / "init.pid").read_text())
    try:
        assert _dead(init), "the sandbox's init outlived the killed worker"
    finally:
        if not _dead(init):
            os.kill(init, 9)
    assert not (directory / "enroot-fake").exists()
    assert removed(docker_log) == []


@pytest.mark.unit
def test_an_enroot_runtime_dir_too_long_for_the_egress_socket_is_refused_with_the_settings() -> None:
    # The socket path is the directory, a 60-character sandbox id and /egress/adapter.sock: 100 bytes at 19.
    assert AgentEpisodeSettings(image="i.sqsh", runtime="enroot", enroot_runtime_dir="/" + "d" * 18)
    with pytest.raises(ContractError, match=r"enroot_runtime_dir is too long.*longer than 100 bytes"):
        AgentEpisodeSettings(image="i.sqsh", runtime="enroot", enroot_runtime_dir="/" + "d" * 19)
    # The default fits, and a Docker episode never binds the socket.
    assert AgentEpisodeSettings(image="i.sqsh", runtime="enroot")
    assert AgentEpisodeSettings(image="i", enroot_runtime_dir="/" + "d" * 200)


@pytest.mark.unit
def test_the_enroot_image_has_the_users_the_sandbox_runs_as() -> None:
    script = (Path(__file__).resolve().parents[1] / "scripts" / "enroot" / "build-claude-code.sh").read_text()
    # agent is root's uid (the only owner root can chown to), in /etc/passwd and /etc/group; AGENT_UID is named.
    for line in (
        "agent:x:0:0:agent:/home/agent:/bin/bash' >> /etc/passwd",
        "agent:x:0:' >> /etc/group",
        f"honing-agent:x:{AGENT_UID}:{AGENT_UID}:agent:/home/agent:/bin/bash' >> /etc/passwd",
        f"honing-agent:x:{AGENT_UID}:' >> /etc/group",
    ):
        assert line in script, line
