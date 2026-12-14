"""scripts/gpu/health.py: the verdicts it gives a GPU, and the exit codes check.sh acts on.

The fixture is gpu_probe.cu's report from two H100s of an 8-GPU NVSwitch node (nvidia-smi 2 and 5), with the
host name and GPU UUIDs replaced. Each failure below is injected into that real report.
"""

from __future__ import annotations

import copy
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import REPO_ROOT, load_script

health = load_script("scripts/gpu/health.py")
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "gpu_health" / "h100_two_gpus.json"


@pytest.fixture
def report() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(FIXTURE.read_text())
    return loaded


def verdicts(report: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {verdict["gpu"]: verdict for verdict in health.judge(report)}


@pytest.mark.unit
def test_healthy_gpus_are_ok_and_named_by_their_nvidia_smi_index(report: dict[str, Any]) -> None:
    judged = verdicts(report)
    assert sorted(judged) == [2, 5]
    assert [judged[gpu]["verdict"] for gpu in (2, 5)] == ["ok", "ok"]
    said = health.line(judged[2])
    assert said.startswith("GPU 2 ok: 18/18 NVLinks, peers 388 GB/s one way, 760 both, 0.85 us a remote read")
    assert said.endswith("host 27.7/28.6 GB/s in/out")


@pytest.mark.unit
def test_a_link_that_is_down_makes_the_gpu_bad(report: dict[str, Any]) -> None:
    report["gpus"][1]["nvlink"]["links"][7]["active"] = False
    judged = verdicts(report)
    assert judged[5]["verdict"] == "bad"
    assert judged[5]["reasons"] == ["NVLink 7 down"]
    assert judged[2]["verdict"] == "ok"


@pytest.mark.unit
@pytest.mark.parametrize(("kind", "verdict"), [("recovery", "bad"), ("replay", "degraded"), ("crc_data", "degraded")])
def test_errors_the_probe_traffic_caused_are_judged_by_kind(report: dict[str, Any], kind: str, verdict: str) -> None:
    report["gpus"][0]["nvlink"]["links"][3]["errors_new"][kind] = 2
    judged = verdicts(report)
    assert judged[2]["verdict"] == verdict
    assert judged[2]["reasons"] == [f"NVLink 3: 2 {kind} errors under load"]


@pytest.mark.unit
def test_errors_counted_before_the_probe_are_not_held_against_a_link(report: dict[str, Any]) -> None:
    # Every link of the fixture's node carries a few hundred data CRC errors from its 25 days up.
    assert all(link["errors"]["crc_data"] > 0 for link in report["gpus"][0]["nvlink"]["links"])
    assert verdicts(report)[2]["verdict"] == "ok"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        (("ecc", "volatile_uncorrected"), 1, "1 uncorrectable ECC errors"),
        (("remapped_rows", "pending"), True, "row remapping pending, needs a GPU reset"),
        (("remapped_rows", "failure"), True, "row remapping failed"),
        (("fabric", "state"), "in_progress", "fabric registration in_progress, success"),
    ],
)
def test_memory_and_fabric_faults_make_the_gpu_bad(
    report: dict[str, Any], field: tuple[str, str], value: object, reason: str
) -> None:
    report["gpus"][0][field[0]][field[1]] = value
    judged = verdicts(report)
    assert (judged[2]["verdict"], judged[2]["reasons"]) == ("bad", [reason])


@pytest.mark.unit
def test_slowdowns_a_narrow_pcie_link_and_heat_only_degrade(report: dict[str, Any]) -> None:
    gpu = report["gpus"][0]
    gpu["clock_event_reasons"] = ["gpu_idle", "hw_thermal_slowdown"]
    gpu["pcie"]["width"] = 8
    gpu["temperature_c"] = 91
    gpu["pcie_replay_new"] = 4
    judged = verdicts(report)
    assert judged[2]["verdict"] == "degraded"
    assert judged[2]["reasons"] == [
        "4 PCIe replays under load",
        "clocks held down: hw_thermal_slowdown",
        "91 C",
        "PCIe x8 of x16",
    ]


@pytest.mark.unit
def test_a_slow_peer_copy_degrades_its_source(report: dict[str, Any]) -> None:
    report["pairs"][0]["gbps"] = 200.0
    judged = verdicts(report)
    assert judged[2]["verdict"] == "degraded"
    assert judged[2]["reasons"] == ["200 GB/s to GPU 5, under 70% of 478"]
    assert judged[5]["verdict"] == "ok"


@pytest.mark.unit
def test_no_peer_access_over_active_links_is_bad_for_both(report: dict[str, Any]) -> None:
    for pair in report["pairs"]:
        pair.update(peer=False)
    judged = verdicts(report)
    assert judged[2]["reasons"][0] == "no peer access to GPU 5 over active NVLinks"
    assert judged[5]["reasons"][0] == "no peer access to GPU 2 over active NVLinks"
    assert {judged[2]["verdict"], judged[5]["verdict"]} == {"bad"}


@pytest.mark.unit
def test_pcie_only_gpus_without_peer_access_are_fine(report: dict[str, Any]) -> None:
    for gpu in report["gpus"]:
        gpu["nvlink"].update(active=0, present=0, links=[])
        gpu["fabric"] = {"state": "not_supported"}
    for pair in report["pairs"]:
        pair.update(peer=False)
    judged = verdicts(report)
    assert {judged[2]["verdict"], judged[5]["verdict"]} == {"ok"}
    assert health.line(judged[2]) == "GPU 2 ok: 0/0 NVLinks, host 27.7/28.6 GB/s in/out"


@pytest.mark.unit
def test_a_host_copy_far_below_the_others_degrades_that_gpu(report: dict[str, Any]) -> None:
    third = copy.deepcopy(report["gpus"][1])
    third.update(gpu=2, nvml_index=6)
    report["gpus"].append(third)
    report["host_copies"].append({"gpu": 2, "h2d_gbps": 9.0, "d2h_gbps": 28.5})
    judged = verdicts(report)
    assert judged[6]["reasons"] == ["h2d 9.0 GB/s, median 27.7"]
    assert judged[6]["verdict"] == "degraded"


def fake_probe(tmp_path: Path, report: dict[str, Any] | None, exit_code: int = 0) -> str:
    """A command that prints ``report`` (or fails) the way gpu_probe does, ignoring its arguments."""
    printed = tmp_path / "report.json"
    printed.write_text(json.dumps(report))
    script = tmp_path / "probe.py"
    script.write_text(
        "import sys\n"
        f"sys.stdout.write(open({str(printed)!r}).read()) if {exit_code} == 0 else sys.stderr.write('CUDA error')\n"
        f"sys.exit({exit_code})\n"
    )
    return shlex.join([sys.executable, str(script)])


@pytest.mark.functional
def test_the_command_writes_its_verdicts_and_passes_healthy_gpus(
    tmp_path: Path, report: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    code = health.main([str(tmp_path / "out"), "2", "5", "--probe", fake_probe(tmp_path, report)])
    assert code == 0
    assert capsys.readouterr().out.splitlines()[1].startswith("GPU 5 ok: 18/18 NVLinks")
    written = json.loads((tmp_path / "out" / "health.json").read_text())
    assert written["requested"] == [2, 5]
    assert [verdict["verdict"] for verdict in written["verdicts"]] == ["ok", "ok"]


@pytest.mark.functional
def test_a_bad_gpu_exits_3_so_the_runner_moves_the_check(tmp_path: Path, report: dict[str, Any]) -> None:
    report["gpus"][1]["ecc"]["volatile_uncorrected"] = 3
    assert health.main([str(tmp_path / "out"), "2", "5", "--probe", fake_probe(tmp_path, report)]) == 3


@pytest.mark.functional
def test_a_probe_that_fails_on_free_gpus_marks_them_bad(tmp_path: Path) -> None:
    assert health.main([str(tmp_path / "out"), "2", "5", "--probe", fake_probe(tmp_path, None, exit_code=2)]) == 3
    written = json.loads((tmp_path / "out" / "health.json").read_text())
    assert [verdict["verdict"] for verdict in written["verdicts"]] == ["bad", "bad"]
    assert "CUDA error" in written["error"]


@pytest.mark.functional
def test_a_report_on_other_gpus_than_asked_judges_nothing(tmp_path: Path, report: dict[str, Any]) -> None:
    assert health.main([str(tmp_path / "out"), "2", "3", "--probe", fake_probe(tmp_path, report)]) == 2


@pytest.mark.functional
def test_without_nvcc_the_probe_is_not_built_and_nothing_is_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    monkeypatch.setenv("HONING_GPU_CACHE", str(tmp_path / "cache"))
    assert health.main([str(tmp_path / "out"), "0"]) == 2
    assert "no nvcc" in json.loads((tmp_path / "out" / "health.json").read_text())["error"]


@pytest.mark.functional
def test_check_sh_stops_on_a_bad_gpu_with_exit_3_and_says_why(tmp_path: Path, report: dict[str, Any]) -> None:
    third = copy.deepcopy(report["gpus"][1])
    third.update(gpu=2, nvml_index=6)
    third["remapped_rows"]["pending"] = True
    report["gpus"].append(third)
    report["host_copies"].append({"gpu": 2, "h2d_gbps": 27.6, "d2h_gbps": 28.5})
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "HONING_GPU_PROBE": fake_probe(tmp_path, report),
    }
    out = tmp_path / "out"
    done = subprocess.run(
        ["bash", "scripts/gpu/check.sh", str(out), "2", "5", "6"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert done.returncode == 3, done.stderr
    summary = (out / "summary.md").read_text()
    assert "| gpu-health | bad |" in summary
    assert "GPU 6 bad: row remapping pending, needs a GPU reset." in summary
    assert not (out / "gpu-tests.log").exists()


@pytest.mark.gpu
def test_the_probe_builds_and_passes_this_machines_free_gpus(tmp_path: Path) -> None:
    if shutil.which("nvidia-smi") is None:
        pytest.skip("no NVIDIA driver here")
    gpus = os.environ.get("HONING_CHECK_GPUS", os.environ.get("NANOJEV_GPU", "0")).split()
    code = health.main([str(tmp_path / "out"), *gpus, "--mib", "64", "--iters", "4"])
    written = json.loads((tmp_path / "out" / "health.json").read_text())
    assert code == 0, written.get("error") or [verdict["reasons"] for verdict in written["verdicts"]]
    assert sorted(verdict["gpu"] for verdict in written["verdicts"]) == sorted(map(int, gpus))
