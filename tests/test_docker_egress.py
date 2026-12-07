"""The agent sandbox's restricted network and disk caps (#152, #164).

The unit tests read the commands :class:`~honing.backends.docker.egress.EgressRoute` and the
worker's sandbox would run. The integration tests build the route and the sandbox the way the
slime agent worker does (``agent_worker._route``, ``_sandbox``, ``_join``), start them on a real
Docker daemon, and probe from inside as the ``agent`` user (``tests/fakes/egress_probe.py``): it
reaches the adapter through the proxy and nothing else, not the host by name, by the
``host-gateway`` address, by the bridge gateway or by the network's own gateway, not the
internet, not DNS; and every path it can write is capped. They skip without Docker;
``HONING_REQUIRE_DOCKER=1`` makes that a failure.
"""

from __future__ import annotations

import asyncio
import http.server
import json
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from honing.backends.docker.egress import INHIBIT_IPV4, LABEL, EgressRoute, prune_argv
from honing.backends.docker.sandbox import ContainerLimits, LocalContainerSandbox, SandboxError, Tmpfs
from honing.backends.slime import agent_episode as files
from honing.backends.slime import agent_worker as worker
from tests.conftest import REPO_ROOT, require
from tests.fakes import docker_images
from tests.fakes.docker_images import docker

PROBE = REPO_ROOT / "tests" / "fakes" / "egress_probe.py"
MiB = 2**20


def episode(**overrides: object) -> files.Episode:
    """An episode as the worker reads it, with small mounts; only the sandbox's fields matter here."""
    base = files.Episode(
        task_id="t",
        prompt="p",
        sglang_url="http://127.0.0.1:1",
        served_model="m",
        tokenizer_location="/t",
        image="honing-agent:test",
        time_budget_seconds=60,
        setup_timeout_seconds=60,
        copy_out_max_bytes=MiB,
        limits=ContainerLimits(cpus=1.0, memory_bytes=512 * MiB, pids=256),
        network=files.NETWORK_RESTRICTED,
        adapter_alias="honing-adapter",
        proxy_image="honing-egress:test",
        workspace_bytes=16 * MiB,
        tmp_bytes=8 * MiB,
        home_bytes=4 * MiB,
        process_headroom_bytes=256 * MiB,
        workspace_inodes=300,
        tmp_inodes=200,
        home_inodes=100,
        lifetime_seconds=600,
        name_prefix="honing-egress-test",
        placement=(),
    )
    return replace(base, **overrides)  # type: ignore[arg-type]


def _values(argv: list[str], flag: str) -> list[str]:
    return [argv[index + 1] for index, item in enumerate(argv) if item == flag]


# --- the commands ------------------------------------------------------------------------------------------------


@pytest.mark.unit
def test_the_network_is_internal_and_gives_the_host_no_address() -> None:
    argv = EgressRoute(9000, proxy_image="p").network_create_argv()
    assert argv[:3] == ["docker", "network", "create"]
    assert "--internal" in argv
    assert _values(argv, "--opt") == [INHIBIT_IPV4]
    assert _values(argv, "--label") == [LABEL]
    # Docker's resolver forwards to a --dns server even from an internal network, and IPv6 would be a second path.
    assert not {"--dns", "--ipv6", "--gateway"} & set(argv)


@pytest.mark.unit
def test_the_proxy_forwards_one_port_as_nobody_with_nothing_else() -> None:
    route = EgressRoute(9000, proxy_image="proxy:1", listen_port=8080, lifetime_seconds=77)
    argv = route.proxy_create_argv()
    assert _values(argv, "--network") == [route.network]
    assert _values(argv, "--add-host") == ["host.docker.internal:host-gateway"]
    assert _values(argv, "--user") == ["65534:65534"]
    assert _values(argv, "--cap-drop") == ["ALL"] and "--cap-add" not in argv
    assert _values(argv, "--security-opt") == ["no-new-privileges"]
    assert {"--read-only", "--rm", "--init"} <= set(argv)
    assert argv[argv.index("proxy:1") :] == [
        "proxy:1",
        "timeout",
        "77",
        "socat",
        "TCP-LISTEN:8080,fork,reuseaddr",
        "TCP:host.docker.internal:9000",
    ]
    assert route.url == "http://honing-adapter:8080"
    assert route.proxy_id == f"{route.network}-proxy"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"target_port": 0}, "target_port must be a TCP port"),
        ({"listen_port": 70000}, "listen_port must be a TCP port"),
        ({"lifetime_seconds": 0}, "lifetime_seconds must be positive"),
        ({"alias": "two words"}, "alias must be a host name label"),
    ],
)
def test_a_route_with_a_bad_setting_is_refused(kwargs: dict[str, object], message: str) -> None:
    arguments: dict[str, object] = {"target_port": 9000, "proxy_image": "p", **kwargs}
    with pytest.raises(ValueError, match=message):
        EgressRoute(**arguments)  # type: ignore[arg-type]


@pytest.mark.unit
def test_stale_networks_are_pruned_by_label_and_age() -> None:
    assert prune_argv(older_than_seconds=600) == [
        "docker",
        "network",
        "prune",
        "--force",
        "--filter",
        f"label={LABEL}",
        "--filter",
        "until=600s",
    ]
    with pytest.raises(ValueError, match="positive"):
        prune_argv(older_than_seconds=0)


@pytest.mark.unit
def test_the_agents_sandbox_has_a_read_only_root_capped_mounts_and_gits_config_on_one() -> None:
    sandbox = worker._sandbox(episode(), 9000)
    argv = sandbox.create_argv()
    assert "--read-only" in argv
    assert _values(argv, "--tmpfs") == [
        f"/workspace:rw,exec,nosuid,nodev,size={16 * MiB},nr_inodes=300,mode=0755",
        f"/tmp:rw,exec,nosuid,nodev,size={8 * MiB},nr_inodes=200,mode=1777",
        f"/home/agent:rw,exec,nosuid,nodev,size={4 * MiB},nr_inodes=100,mode=0755",
        f"/run/honing:rw,exec,nosuid,nodev,size={MiB},nr_inodes=64,mode=0755",
    ]
    assert _values(argv, "--env") == ["GIT_CONFIG_SYSTEM=/run/honing/gitconfig"]
    assert "--dns" not in argv


@pytest.mark.unit
def test_on_a_route_the_alias_names_the_proxy_and_not_the_host() -> None:
    ep = episode()
    route = worker._route(ep, 9000)
    assert route is not None
    route.address = "172.30.0.2"
    sandbox = worker._sandbox(ep, 9000)
    worker._join(sandbox, route)
    argv = sandbox.create_argv()
    assert _values(argv, "--network") == [route.network]
    assert _values(argv, "--add-host") == ["honing-adapter:172.30.0.2"]
    assert "host-gateway" not in " ".join(argv)


@pytest.mark.unit
def test_an_open_network_has_no_route_and_the_alias_is_the_host(caplog: pytest.LogCaptureFixture) -> None:
    ep = episode(network=files.NETWORK_OPEN)
    assert worker._route(ep, 9000) is None
    assert "open bridge network" in caplog.text
    argv = worker._sandbox(ep, 9000).create_argv()
    assert _values(argv, "--network") == ["bridge"]
    assert _values(argv, "--add-host") == ["honing-adapter:host-gateway"]
    # The disk caps hold on an open network too.
    assert "--read-only" in argv


@pytest.mark.unit
def test_a_tmpfs_inode_cap_is_passed_only_when_set_and_must_be_positive() -> None:
    assert Tmpfs("/t", MiB).argument() == f"/t:rw,exec,nosuid,nodev,size={MiB},mode=0755"
    assert Tmpfs("/t", MiB, inodes=7).argument() == f"/t:rw,exec,nosuid,nodev,size={MiB},nr_inodes=7,mode=0755"
    with pytest.raises(ValueError, match="inode cap must be positive"):
        Tmpfs("/t", MiB, inodes=0)


@pytest.mark.unit
def test_an_environment_variable_that_could_break_the_create_command_is_refused() -> None:
    with pytest.raises(ValueError, match="not an environment variable"):
        LocalContainerSandbox("i", environment={"BAD NAME": "x"})
    with pytest.raises(ValueError, match="not an environment variable"):
        LocalContainerSandbox("i", environment={"OK": "a\0b"})


@pytest.mark.integration  # starts subprocesses
def test_a_cancel_during_the_proxys_create_waits_for_it_then_removes_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A docker create whose client is killed can still create the container after a removal by name has run. The
    # fake CLI's create takes 1.5 s; the route is cancelled 0.5 s in, and must remove only after create is done.
    log = tmp_path / "docker.log"
    cli = tmp_path / "docker"
    cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{REPO_ROOT / "tests/fakes/docker_cli.py"}" "$@"\n')
    cli.chmod(0o755)
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(log))
    monkeypatch.setenv("FAKE_DOCKER", json.dumps({"create": {"seconds": 1.5}}))
    route = EgressRoute(9000, proxy_image="p", docker=str(cli))

    async def scenario() -> None:
        async def enter() -> None:
            async with route:
                pass

        task = asyncio.ensure_future(enter())
        await asyncio.sleep(0.5)
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(scenario())
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    order = [entry.get("done") or " ".join(entry["argv"][:2]) for entry in entries]
    assert order.index("create") < order.index("rm --force"), order
    assert [entry["argv"] for entry in entries if "argv" in entry][-2:] == [
        ["rm", "--force", route.proxy_id],
        ["network", "rm", "--force", route.network],
    ]


# --- real containers ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def images() -> dict[str, str]:
    return {"agent": docker_images.agent_image(), "proxy": docker_images.proxy_image()}


@pytest.fixture
def nothing_left() -> Iterator[None]:
    yield
    containers = docker("ps", "--all", "--quiet", "--filter", "name=honing-egress-test").stdout.split()
    networks = docker("network", "ls", "--quiet", "--filter", "name=honing-egress-test").stdout.split()
    for container in containers:
        docker("rm", "--force", container, check=False)
    for network in networks:
        docker("network", "rm", "--force", network, check=False)
    assert (containers, networks) == ([], []), f"left behind: {containers} {networks}"


def bind_address() -> str:
    """Where the adapter listens: the Mac's loopback under colima, the default bridge's gateway on Linux."""
    if sys.platform == "darwin":
        return "127.0.0.1"
    return docker("network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}").stdout.strip()


class Server:
    """An HTTP server on the host that answers every GET with its name."""

    def __init__(self, name: str, host: str) -> None:
        body = name.encode()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer((host, 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def servers() -> Iterator[dict[str, Server]]:
    """``adapter`` where the adapter would listen, and ``other`` beside it. On Linux ``other`` listens on every
    address, as an SGLang started with ``--host 0.0.0.0`` does, so any path to the host reaches it."""
    started = {
        "adapter": Server("adapter", bind_address()),
        "other": Server("other", "127.0.0.1" if sys.platform == "darwin" else "0.0.0.0"),
    }
    yield started
    for server in started.values():
        server.close()


def host_gateway_address(image: str) -> str:
    hosts = docker("run", "--rm", "--add-host", "probe-host:host-gateway", image, "getent", "hosts", "probe-host")
    return hosts.stdout.split()[0]


async def _probe(sandbox: LocalContainerSandbox, spec: dict[str, object]) -> dict[str, object]:
    await sandbox.write_file("/tmp/probe.py", PROBE.read_bytes())
    code, out, err = await sandbox.exec(f"python3 /tmp/probe.py '{json.dumps(spec)}'", user="agent", timeout=120)
    assert code == 0, err
    return json.loads(out)


async def _prepare(sandbox: LocalContainerSandbox) -> None:
    """What slime's ensure_agent_user does on a read-only root: the agent's home and working directory become its."""
    code, _, err = await sandbox.exec(
        "id agent && chown -R agent:agent /home/agent /workspace && git config --system --add safe.directory '*'",
        timeout=60,
    )
    assert code == 0, err


# Creates up to ``count`` empty files under ``path`` in one process, and prints how many it made and the error's name.
MAKE_FILES = (
    "python3 -c 'import errno, os, sys\n"
    'made, error = 0, "none"\n'
    "for n in range({count}):\n"
    "    try:\n"
    '        os.close(os.open("{path}/tiny-%d" % n, os.O_CREAT | os.O_WRONLY))\n'
    "    except OSError as e:\n"
    "        error = errno.errorcode[e.errno]\n"
    "        break\n"
    "    made += 1\n"
    "print(made, error)'"
)


def run_restricted(images: dict[str, str], adapter_port: int, body: object, **overrides: object) -> object:
    """Start the route and the sandbox as the worker does, run ``body(route, sandbox)``, and remove both."""
    ep = episode(image=images["agent"], proxy_image=images["proxy"], **overrides)

    async def scenario() -> object:
        route = worker._route(ep, adapter_port)
        assert route is not None
        sandbox = worker._sandbox(ep, adapter_port)
        async with route:
            worker._join(sandbox, route)
            async with sandbox:
                await _prepare(sandbox)
                return await body(route, sandbox)  # type: ignore[operator]

    return asyncio.run(scenario())


@pytest.mark.integration
def test_the_agent_reaches_the_adapter_through_the_proxy_and_nothing_else(
    images: dict[str, str], servers: dict[str, Server], nothing_left: None
) -> None:
    adapter, other = servers["adapter"], servers["other"]
    gateway = host_gateway_address(images["agent"])
    bridge = docker("network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}").stdout.strip()
    unique = f"honing-{time.time_ns()}.example.com"

    async def body(route: EgressRoute, sandbox: LocalContainerSandbox) -> tuple[dict[str, object], dict[str, object]]:
        inspected = json.loads(docker("network", "inspect", route.network).stdout)[0]
        # The network's own gateway is the Docker host (colima's VM, or this Linux machine) when it has one.
        gateways = [config.get("Gateway", "") for config in inspected["IPAM"]["Config"] if config.get("Gateway")]
        spec = {
            "http": {"adapter": f"{route.url}/"},
            "tcp": {
                "proxy_other_port": [route.alias, other.port],
                "host_by_name": ["host.docker.internal", other.port],
                "host_gateway": [gateway, other.port],
                "bridge_gateway": [bridge, other.port],
                "internet": ["1.1.1.1", 443],
                **{f"network_gateway_{port}": [gateway, port] for gateway in gateways for port in (22, other.port)},
            },
            "udp": {"dns_server": ["1.1.1.1", 53]},
            "dns": [unique, "host.docker.internal"],
        }
        return inspected, await _probe(sandbox, spec)

    inspected, seen = run_restricted(images, adapter.port, body)  # type: ignore[misc]
    tcp = dict(seen["tcp"])
    # C1: the adapter, through the proxy.
    assert seen["http"] == {"adapter": "200 adapter"}
    # C4: no name outside the network resolves, and no resolver answered for it (that would be no-such-name).
    assert seen["dns"] == {unique: "no-answer", "host.docker.internal": "no-answer"}
    # C2: not the host, whichever way it is named; the proxy listens on its one port only. "refused" from a
    # gateway would mean the host answered: on colima its sshd listens on every address, on Linux "other" does.
    assert tcp.pop("proxy_other_port") == "refused"
    assert tcp.pop("host_by_name") == "no-answer"
    assert {name: tcp.pop(name) for name in ("host_gateway", "bridge_gateway")} == {
        "host_gateway": "unreachable",
        "bridge_gateway": "unreachable",
    }
    gateway = {name: tcp.pop(name) for name in list(tcp) if name.startswith("network_gateway")}
    assert not {name: result for name, result in gateway.items() if result in ("open", "refused")}, gateway
    # C3: not the internet; the only route is the network's own subnet, with no gateway.
    assert tcp == {"internet": "unreachable"}
    assert seen["udp"] == {"dns_server": "unreachable"}
    assert [route["gateway"] for route in seen["routes"]] == ["00000000"]
    # C5: no IPv6 address but loopback's.
    assert seen["ipv6"] == ["lo"]
    # What makes it so: an internal network on which the host has no address, so no gateway, and no IPv6.
    assert inspected["Internal"] is True
    assert inspected["Options"].get("com.docker.network.bridge.inhibit_ipv4") == "true"
    assert [config.get("Gateway", "") for config in inspected["IPAM"]["Config"]] == [""]
    assert inspected["EnableIPv6"] is False


@pytest.mark.integration
def test_the_proxy_runs_unprivileged(images: dict[str, str], servers: dict[str, Server], nothing_left: None) -> None:
    async def body(route: EgressRoute, sandbox: LocalContainerSandbox) -> tuple[dict[str, object], str]:
        inspected = json.loads(docker("inspect", route.proxy_id).stdout)[0]
        status = docker("exec", route.proxy_id, "cat", "/proc/1/status").stdout
        return inspected, status

    inspected, status = run_restricted(images, servers["adapter"].port, body)  # type: ignore[misc]
    host_config = inspected["HostConfig"]
    assert inspected["Config"]["User"] == "65534:65534"
    assert host_config["ReadonlyRootfs"] is True
    assert host_config["CapDrop"] == ["ALL"] and not host_config["CapAdd"]
    assert host_config["SecurityOpt"] == ["no-new-privileges"]
    assert (host_config["Memory"], host_config["PidsLimit"]) == (64 * MiB, 128)
    effective = next(line for line in status.splitlines() if line.startswith("CapEff:"))
    assert int(effective.split()[1], 16) == 0


@pytest.mark.integration
def test_every_path_the_agent_can_write_is_capped_and_the_root_is_read_only(
    images: dict[str, str], servers: dict[str, Server], nothing_left: None
) -> None:
    sizes = {"/workspace": 16 * MiB, "/tmp": 8 * MiB, "/home/agent": 4 * MiB}
    inodes = {"/workspace": 300, "/tmp": 200, "/home/agent": 100}

    async def body(route: EgressRoute, sandbox: LocalContainerSandbox) -> dict[str, tuple[int, str, str]]:
        seen = {}
        for path in sizes:
            seen[path] = await sandbox.exec(
                f"dd if=/dev/zero of={path}/fill bs=1M count=64 2>&1; stat -c %s {path}/fill", user="agent"
            )
        for path in inodes:
            # Empty files take no pages, so only the inode cap stops them; 10x the cap, then the error's name.
            seen[f"{path} inodes"] = await sandbox.exec(
                MAKE_FILES.format(path=path, count=10 * inodes[path]), user="agent"
            )
        for path in ("/fill", "/var/tmp/fill", "/etc/fill", "/opt/fill", "/usr/local/bin/fill"):
            # The shell reports a redirection it could not open on its own stderr.
            seen[path] = await sandbox.exec(f"echo x > {path}", user="root")
        return seen

    seen = run_restricted(images, servers["adapter"].port, body)
    assert isinstance(seen, dict)
    for path, size in sizes.items():
        code, out, _ = seen[path]
        assert "No space left on device" in out, (path, out)
        assert 0 < int(out.split()[-1]) <= size, (path, out)
    for path, cap in inodes.items():
        code, out, err = seen[f"{path} inodes"]
        made, error = out.split()
        # The fill file and the root directory hold inodes too, so fewer than the cap are made.
        assert (code, error) == (0, "ENOSPC"), (path, out, err)
        assert cap - 10 <= int(made) < cap, (path, out)
    for path in ("/fill", "/var/tmp/fill", "/etc/fill", "/opt/fill", "/usr/local/bin/fill"):
        code, _, err = seen[path]
        assert code != 0 and "Read-only file system" in err, (path, err)


@pytest.mark.integration
def test_the_route_is_removed_when_the_body_raises(
    images: dict[str, str], servers: dict[str, Server], nothing_left: None
) -> None:
    async def body(route: EgressRoute, sandbox: LocalContainerSandbox) -> None:
        raise RuntimeError("the episode failed")

    with pytest.raises(RuntimeError, match="the episode failed"):
        run_restricted(images, servers["adapter"].port, body)


@pytest.mark.integration
@pytest.mark.parametrize("after_seconds", [0.05, 0.5, 2.0])
def test_a_route_cancelled_while_it_starts_leaves_nothing(
    images: dict[str, str], servers: dict[str, Server], nothing_left: None, after_seconds: float
) -> None:
    route = EgressRoute(
        servers["adapter"].port, proxy_image=images["proxy"], name_prefix="honing-egress-test", lifetime_seconds=600
    )

    async def scenario() -> None:
        async def enter() -> None:
            async with route:
                await asyncio.sleep(60)

        task = asyncio.ensure_future(enter())
        await asyncio.sleep(after_seconds)
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(scenario())


@pytest.mark.integration
def test_a_proxy_that_never_listens_raises_and_leaves_nothing(
    images: dict[str, str], servers: dict[str, Server], nothing_left: None
) -> None:
    # The sandbox's image has no socat, so the proxy's command fails at once.
    route = EgressRoute(
        servers["adapter"].port,
        proxy_image=docker_images.sandbox_image(),
        name_prefix="honing-egress-test",
        lifetime_seconds=600,
    )

    async def scenario() -> None:
        async with route:
            pass

    with pytest.raises(SandboxError, match="did not listen"):
        asyncio.run(scenario())


@pytest.mark.integration
def test_prune_removes_old_unused_networks_and_keeps_new_ones(images: dict[str, str], nothing_left: None) -> None:
    old, new = "honing-egress-test-old", "honing-egress-test-new"
    docker("network", "create", "--internal", "--label", LABEL, old)
    time.sleep(3)
    docker("network", "create", "--internal", "--label", LABEL, new)
    docker(*prune_argv(older_than_seconds=2)[1:])
    names = docker("network", "ls", "--format", "{{.Name}}").stdout.split()
    assert old not in names and new in names
    docker("network", "rm", new)


@pytest.mark.integration
def test_the_real_cli_image_runs_with_no_network_and_a_read_only_root() -> None:
    # Built in CI's test-agent-worker job and by hand; skipped where it is not on the daemon.
    tag = "honing-claude-code:dev"
    docker_images.require_docker()
    if docker("image", "inspect", tag, check=False).returncode != 0:
        require("claude_code_image", f"build {tag} from integrations/claude-code/Dockerfile to run this")
    ran = docker(
        "run", "--rm", "--network", "none", "--read-only", "--user", "agent", tag, "claude", "--version", check=False
    )
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.strip() == "2.1.302 (Claude Code)"
    assert Path(REPO_ROOT / "integrations" / "claude-code" / "Dockerfile").read_text().count("2.1.302") == 1
