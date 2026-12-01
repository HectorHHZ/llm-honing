"""The images the Docker tests run, each tagged by a hash of what it is built from and built only when missing."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

from tests.conftest import REPO_ROOT, require

DOCKER_DIR = REPO_ROOT / "honing" / "backends" / "docker"
SANDBOX_DOCKERFILE = DOCKER_DIR / "sandbox.Dockerfile"
EGRESS_DOCKERFILE = DOCKER_DIR / "egress.Dockerfile"
CLI_DIR = REPO_ROOT / "tests" / "fakes" / "claude_code"


def docker(*argv: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *argv], capture_output=True, text=True, check=check)


def require_docker() -> None:
    if shutil.which("docker") is None or docker("info", check=False).returncode != 0:
        require("docker", "no docker daemon is reachable")


def _built(dockerfile: Path, name: str, sources: tuple[Path, ...], *build_args: str) -> str:
    digest = hashlib.sha256(b"".join(path.read_bytes() for path in (dockerfile, *sources))).hexdigest()[:12]
    tag = f"{name}:{digest}"
    if docker("image", "inspect", tag, check=False).returncode != 0:
        docker("build", "--quiet", *build_args, "--tag", tag, "--file", str(dockerfile), str(dockerfile.parent))
    return tag


def sandbox_image() -> str:
    """The sandbox image, without the CLI."""
    require_docker()
    return _built(SANDBOX_DOCKERFILE, "honing-sandbox-test", ())


def agent_image() -> str:
    """The sandbox image with python3, the fake Claude Code CLI and the agent user."""
    base = sandbox_image()
    return _built(
        CLI_DIR / "Dockerfile",
        "honing-agent-test",
        (SANDBOX_DOCKERFILE, CLI_DIR / "claude"),
        "--build-arg",
        f"BASE={base}",
    )


def proxy_image() -> str:
    """The egress proxy's image."""
    require_docker()
    return _built(EGRESS_DOCKERFILE, "honing-egress-test", ())
