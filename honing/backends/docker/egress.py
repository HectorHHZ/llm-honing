"""A restricted network for an agent sandbox: one port on the host, and nothing else.

The agent in :class:`~honing.backends.docker.sandbox.LocalContainerSandbox` needs one
connection, to the model adapter the worker serves on the host. :class:`EgressRoute`
gives it a network of its own and a proxy that forwards one port to that adapter:

- The network is ``--internal`` and its bridge has no IPv4 address
  (``com.docker.network.bridge.inhibit_ipv4``). ``--internal`` alone leaves the network's
  gateway, which is the Docker host (colima's VM, or a Linux machine), reachable on every
  port it listens on; without an address there is no gateway. A container on it has a
  route to its own subnet and nowhere else, and no IPv6 address.
- Docker's embedded resolver does not forward queries from an internal network, so
  names outside the network do not resolve, ``host.docker.internal`` included. It does
  forward to a server named with ``--dns``, so nothing here passes one.
- The proxy (``egress.Dockerfile``: socat, as nobody, read-only, no capabilities) is on
  that network and on ``egress_network`` (Docker's default ``bridge``), and forwards
  ``listen_port`` to ``target_host:target_port``, which it resolves through
  ``host-gateway``. The agent reaches it as ``alias``, an ``/etc/hosts`` entry with the
  proxy's address, so the URL does not depend on any resolver.

The route is an async context manager. It creates the network and the proxy on the
way in and removes both on every way out, cancellation included; the agent's container
must be gone first, because Docker does not remove a network a container is still on.
The proxy's main process is ``timeout lifetime_seconds socat ...`` and it runs with
``--rm``, so one whose owner was killed outright removes itself then; a network is left
behind, which :func:`prune_networks` removes later. Everything carries the label
``honing.sandbox=1``.

Like :mod:`~honing.backends.docker.sandbox`, this module imports only the standard
library and that module.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections.abc import Sequence
from types import TracebackType

from honing.backends.docker.sandbox import SandboxError, _decode, _run, _through_cancellation

_LOGGER = logging.getLogger(__name__)

LABEL = "honing.sandbox=1"
# The bridge driver's option that leaves the bridge without an IPv4 address, so the host has none on the network.
INHIBIT_IPV4 = "com.docker.network.bridge.inhibit_ipv4=true"
PROXY_USER = "65534:65534"
PROXY_MEMORY_BYTES = 64 * 2**20
PROXY_PIDS = 128
PROXY_CPUS = 0.5
_STEP_SECONDS = 120.0
_READY_SECONDS = 30.0
_READY_POLL_SECONDS = 0.2
_REMOVE_SECONDS = 30.0
_HOSTNAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")


class EgressRoute:
    """A per-sandbox internal network whose only way out is a proxy that forwards to one host port.

    After ``async with``, :attr:`network` is the network to put the sandbox on,
    :attr:`alias` and :attr:`address` the ``--add-host`` entry that names the proxy,
    and :attr:`url` the adapter's URL as the sandbox sees it.
    """

    def __init__(
        self,
        target_port: int,
        *,
        proxy_image: str,
        alias: str = "honing-adapter",
        listen_port: int = 8080,
        target_host: str = "host.docker.internal",
        host_address: str = "host-gateway",
        egress_network: str = "bridge",
        lifetime_seconds: int = 3600,
        docker: str = "docker",
        name_prefix: str = "honing-egress",
    ) -> None:
        for name, port in (("target_port", target_port), ("listen_port", listen_port)):
            if not 0 < port < 65536:
                raise ValueError(f"{name} must be a TCP port, not {port}")
        if lifetime_seconds <= 0:
            raise ValueError(f"lifetime_seconds must be positive, not {lifetime_seconds}")
        if not _HOSTNAME.fullmatch(alias):
            raise ValueError(f"alias must be a host name label, not {alias!r}")
        self.target_port = target_port
        self.proxy_image = proxy_image
        self.alias = alias
        self.listen_port = listen_port
        self.target_host = target_host
        self.host_address = host_address
        self.egress_network = egress_network
        self.lifetime_seconds = lifetime_seconds
        self.docker = docker
        # Named before they exist, so they can be removed by name whatever point creation reached.
        name = f"{name_prefix}-{uuid.uuid4().hex}"
        self.network = name
        self.proxy_id = f"{name}-proxy"
        self.address: str | None = None
        self._entered = False

    @property
    def url(self) -> str:
        """The adapter's URL from inside the sandbox."""
        return f"http://{self.alias}:{self.listen_port}"

    def network_create_argv(self) -> list[str]:
        return [
            self.docker,
            "network",
            "create",
            "--driver",
            "bridge",
            "--internal",
            "--opt",
            INHIBIT_IPV4,
            "--label",
            LABEL,
            self.network,
        ]

    def proxy_create_argv(self) -> list[str]:
        return [
            self.docker,
            "create",
            "--pull",
            "never",
            "--rm",
            "--init",
            "--name",
            self.proxy_id,
            "--label",
            LABEL,
            "--network",
            self.network,
            "--add-host",
            f"{self.target_host}:{self.host_address}",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            PROXY_USER,
            "--cpus",
            str(PROXY_CPUS),
            "--memory",
            str(PROXY_MEMORY_BYTES),
            "--memory-swap",
            str(PROXY_MEMORY_BYTES),
            "--pids-limit",
            str(PROXY_PIDS),
            # One log line per failed connection would otherwise grow on the Docker host's disk without bound.
            "--log-opt",
            "max-size=1m",
            "--log-opt",
            "max-file=1",
            self.proxy_image,
            "timeout",
            str(self.lifetime_seconds),
            "socat",
            f"TCP-LISTEN:{self.listen_port},fork,reuseaddr",
            f"TCP:{self.target_host}:{self.target_port}",
        ]

    async def __aenter__(self) -> EgressRoute:
        if self._entered:
            raise SandboxError(f"egress route {self.network} was already entered")
        self._entered = True
        try:
            await self._finish("network create", self.network_create_argv())
            await self._finish("create", self.proxy_create_argv())
            await self._step(
                "network connect", [self.docker, "network", "connect", self.egress_network, self.proxy_id]
            )
            await self._step("start", [self.docker, "start", self.proxy_id])
            await self._wait_listening()
            self.address = await self._proxy_address()
        except BaseException:
            # ``async with`` does not call __aexit__ when __aenter__ fails.
            await self._remove(raise_on_failure=False)
            raise
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self._remove(raise_on_failure=exc_type is None)

    async def _finish(self, step: str, argv: Sequence[str]) -> None:
        """Run a creating step to its end even if cancelled meanwhile, then re-raise the cancellation.

        A ``docker create`` whose client is killed can still create the object after the
        removal by name has run, so creation is waited out, as the sandbox's is.
        """
        creation = asyncio.ensure_future(_run(argv, timeout_seconds=_STEP_SECONDS))
        if await _through_cancellation(creation):
            raise asyncio.CancelledError
        self._check(step, creation.result())

    async def _step(self, step: str, argv: Sequence[str]) -> tuple[int, bytes, bytes]:
        result = await _run(argv, timeout_seconds=_STEP_SECONDS)
        return self._check(step, result)

    def _check(self, step: str, result: tuple[int, bytes, bytes] | None) -> tuple[int, bytes, bytes]:
        if result is None:
            raise SandboxError(f"docker {step} did not finish in time for {self.network}")
        if result[0] != 0:
            raise SandboxError(
                f"docker {step} failed (exit={result[0]}) for {self.network}: {_decode(result[2])[-1000:]}"
            )
        return result

    async def _wait_listening(self) -> None:
        """Wait until socat listens: its port in ``/proc/net/tcp``, state 0A (LISTEN), on any address."""
        needle = f":{self.listen_port:04X} 00000000:0000 0A"
        probe = [self.docker, "exec", "--user", PROXY_USER, self.proxy_id, "grep", "-q", needle, "/proc/net/tcp"]
        deadline = time.monotonic() + _READY_SECONDS
        while time.monotonic() < deadline:
            result = await _run(probe, timeout_seconds=_STEP_SECONDS)
            if result is not None and result[0] == 0:
                return
            await asyncio.sleep(_READY_POLL_SECONDS)
        logs = await _run([self.docker, "logs", "--tail", "20", self.proxy_id], timeout_seconds=_STEP_SECONDS)
        detail = _decode(logs[1] + logs[2])[-1000:] if logs is not None else ""
        raise SandboxError(f"the egress proxy {self.proxy_id} did not listen in {_READY_SECONDS:.0f}s: {detail}")

    async def _proxy_address(self) -> str:
        template = f'{{{{(index .NetworkSettings.Networks "{self.network}").IPAddress}}}}'
        _, out, _ = await self._step("inspect", [self.docker, "inspect", "--format", template, self.proxy_id])
        address = _decode(out).strip()
        if not address:
            raise SandboxError(f"the egress proxy {self.proxy_id} has no address on {self.network}")
        return address

    async def _remove(self, *, raise_on_failure: bool) -> None:
        """Remove the proxy, then the network, and wait for both even through a cancellation."""
        removal = asyncio.ensure_future(self._remove_both())
        cancelled = await _through_cancellation(removal)
        failure: str | None = None
        if removal.cancelled():
            failure = "the removal itself was cancelled"
        elif (error := removal.exception()) is not None:
            failure = f"{type(error).__name__}: {error}"
        elif problems := removal.result():
            failure = "; ".join(problems)
        if failure is not None:
            message = f"could not remove egress route {self.network}: {failure}"
            if raise_on_failure and not cancelled:
                raise SandboxError(message)
            _LOGGER.warning("%s", message)
        if cancelled:
            raise asyncio.CancelledError

    async def _remove_both(self) -> list[str]:
        problems = []
        for argv in (
            [self.docker, "rm", "--force", self.proxy_id],
            # --force: no error for a network that was never created.
            [self.docker, "network", "rm", "--force", self.network],
        ):
            result = await _run(argv, timeout_seconds=_REMOVE_SECONDS)
            if result is None:
                problems.append(f"{' '.join(argv[1:3])} did not finish in {_REMOVE_SECONDS:.0f}s")
            elif result[0] != 0:
                problems.append(f"{' '.join(argv[1:3])} failed (exit={result[0]}): {_decode(result[2])[-500:]}")
        return problems


def prune_argv(*, older_than_seconds: int, docker: str = "docker") -> list[str]:
    """The command that removes routes' networks left by owners killed outright.

    It removes networks with the label that no container is on (Docker's prune skips
    those) and that are older than ``older_than_seconds``, which keeps it off a network
    another sandbox has just created and not yet joined. Use the sandboxes' lifetime.
    """
    if older_than_seconds <= 0:
        raise ValueError(f"older_than_seconds must be positive, not {older_than_seconds}")
    return [
        docker,
        "network",
        "prune",
        "--force",
        "--filter",
        f"label={LABEL}",
        "--filter",
        f"until={older_than_seconds}s",
    ]
