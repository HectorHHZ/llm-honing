"""The GPU check: every pull request waits for it, and its scripts parse."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.unit
def test_every_pull_request_waits_for_the_gpu_check() -> None:
    """The status job sets `gpu` to pending on every push and never to success: only the runner passes it."""
    workflow = (ROOT / ".github" / "workflows" / "gpu.yml").read_text()
    status = workflow.split("\n  status:\n", 1)[1].split("\n  queue:\n", 1)[0]
    assert "state=pending" in status and "context=gpu" in status
    assert "success" not in status


@pytest.mark.functional
@pytest.mark.parametrize("script", ["setup.sh", "check.sh"])
def test_the_scripts_parse(script: str) -> None:
    subprocess.run(["bash", "-n", str(ROOT / "scripts" / "gpu" / script)], check=True)


# check.sh's steps, with python replaced: each step notes when it ran and on which GPUs, sleeps, and passes unless
# $FAKE_FAIL names it. The real interpreter still runs check.sh's own inline scripts (python - <file>).
FAKE_PYTHON = """#!{python}
import json, os, sys, time

args = sys.argv[1:]
if args[:1] == ["-"]:
    os.execv({python!r}, [{python!r}, *args])
steps = {{"scripts/gpu/health.py": "gpu-health", "scripts/e2e/tank_campaign.py": "tank", "-m": "gpu-tests"}}
step = steps.get(args[0])
if step is None:  # check_campaign.py
    sys.exit(0)
started = time.time()
if step != "gpu-health":
    time.sleep(1)
if step == "gpu-tests":
    xml = next(a for a in args if a.startswith("--junitxml=")).split("=", 1)[1]
    open(xml, "w").write('<testsuites><testsuite tests="3" skipped="0"/></testsuites>')
if step == "tank":
    print("train: published (candidate 0.64 vs incumbent 0.32, 128 episodes)")
names = ("NANOJEV_GPU", "HONING_CHECK_GPUS", "HONING_NANOJEV_GPUS", "HONING_NANOJEV_EDIT_GPU")
entry = {{"step": step, "args": args, "start": started, "end": time.time(), **{{k: os.environ.get(k) for k in names}}}}
with open(os.environ["FAKE_CHECK_LOG"], "a") as log:
    log.write(json.dumps(entry) + "\\n")
sys.exit(1 if os.environ.get("FAKE_FAIL") == step else 0)
"""


def _check(tmp_path: Path, *gpus: str, fail: str = "") -> tuple[subprocess.CompletedProcess[str], dict[str, dict]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "python"
    fake.write_text(FAKE_PYTHON.format(python=sys.executable))
    fake.chmod(0o755)
    log = tmp_path / "steps.jsonl"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "FAKE_CHECK_LOG": str(log),
        "FAKE_FAIL": fail,
        "HONING_NANOJEV_SOURCE": str(tmp_path),
    }
    done = subprocess.run(
        ["bash", str(ROOT / "scripts" / "gpu" / "check.sh"), str(tmp_path / "out"), *gpus],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    steps = {entry["step"]: entry for entry in map(json.loads, log.read_text().splitlines())} if log.exists() else {}
    return done, steps


@pytest.mark.functional
def test_with_four_gpus_the_tests_run_beside_the_tank_step_on_the_fourth(tmp_path: Path) -> None:
    done, steps = _check(tmp_path, "1", "3", "5", "7")
    assert done.returncode == 0, done.stderr
    tests, tank = steps["gpu-tests"], steps["tank"]
    assert (tests["NANOJEV_GPU"], tests["HONING_CHECK_GPUS"]) == ("7", "7")
    assert (tank["HONING_NANOJEV_GPUS"], tank["HONING_NANOJEV_EDIT_GPU"]) == ("1,3", "5")
    assert tests["start"] < tank["end"] and tank["start"] < tests["end"]  # at once
    assert steps["gpu-health"]["args"][2:] == ["1", "3", "5", "7"]
    rows = [line.split(" | ")[0] for line in (tmp_path / "out" / "summary.md").read_text().splitlines()[2:6]]
    assert rows == ["| gpu-health", "| gpu-tests", "| sglang-runners", "| tank-direction-edit"]
    assert "train: published" in (tmp_path / "out" / "summary.md").read_text()


@pytest.mark.functional
def test_with_three_gpus_the_tests_run_first_on_the_first(tmp_path: Path) -> None:
    done, steps = _check(tmp_path, "1", "3", "5")
    assert done.returncode == 0, done.stderr
    tests, tank = steps["gpu-tests"], steps["tank"]
    assert (tests["NANOJEV_GPU"], tests["HONING_CHECK_GPUS"]) == ("1", "1")
    assert (tank["HONING_NANOJEV_GPUS"], tank["HONING_NANOJEV_EDIT_GPU"]) == ("1,3", "5")
    assert tests["end"] <= tank["start"]


@pytest.mark.functional
@pytest.mark.parametrize("gpus", [("1", "3", "5", "7"), ("1", "3", "5")])
@pytest.mark.parametrize("fail", ["gpu-tests", "tank"])
def test_a_failed_step_fails_the_check_once_both_are_done(tmp_path: Path, gpus: tuple[str, ...], fail: str) -> None:
    done, steps = _check(tmp_path, *gpus, fail=fail)
    assert done.returncode == 1
    assert {"gpu-tests", "tank"} <= set(steps)
    summary = (tmp_path / "out" / "summary.md").read_text()
    failed = "gpu-tests" if fail == "gpu-tests" else "tank-direction-edit"
    passed = "tank-direction-edit" if fail == "gpu-tests" else "gpu-tests"
    assert f"| {failed} | fail |" in summary and f"| {passed} | pass |" in summary


@pytest.mark.functional
def test_gpus_past_the_fourth_are_left_alone_and_too_few_are_refused(tmp_path: Path) -> None:
    done, steps = _check(tmp_path, "0", "1", "2", "3", "4", "5")
    assert done.returncode == 0, done.stderr
    assert steps["gpu-health"]["args"][2:] == ["0", "1", "2", "3"]
    refused = subprocess.run(
        ["bash", str(ROOT / "scripts" / "gpu" / "check.sh"), str(tmp_path / "few"), "0", "1"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode == 2 and "usage: check.sh" in refused.stderr
