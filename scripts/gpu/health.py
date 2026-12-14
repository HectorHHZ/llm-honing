"""Judge the GPUs a GPU check is about to use, before it spends minutes on them.

    python scripts/gpu/health.py <out-dir> <gpu> [<gpu> ...]

The GPUs are nvidia-smi indices, as check.sh takes them. scripts/gpu/probe/gpu_probe.cu reports each one's NVLinks
and their error counters, ECC, remapped rows, clock slowdowns and PCIe link, then copies data host to device and
between every pair (gpu_probe.cu says how). It is built with nvcc into $HONING_GPU_CACHE (else ~/.cache/honing),
named by its source's hash, so a machine builds each revision once.

Writes <out-dir>/health.json (the probe's report and a verdict per GPU) and prints one line per GPU. Exit 0 when
every GPU is usable, 3 when one is bad, 2 when the probe could not be built or its report does not cover the GPUs
asked for. A bad GPU is the machine's fault, not the pull request's: the runner moves the check to other GPUs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "probe" / "gpu_probe.cu"
OK, DEGRADED, BAD = "ok", "degraded", "bad"
#: Copies between two GPUs, as a share of what the slower one's active links carry. An H100 SXM node moves 396 GB/s
#: one way over 18 links of 26.6 GB/s, 83 percent of it.
PEER_FLOOR = 0.7
#: Copies to and from the host, as a share of the median over the GPUs probed together.
HOST_FLOOR = 0.5
HOT_C = 85
SLOWDOWNS = ("hw_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown", "sw_thermal_slowdown")
#: A link that retrains under load drops traffic, the others are corrected by retransmission.
LINK_ERRORS = {"recovery": BAD, "replay": DEGRADED, "crc_flit": DEGRADED, "crc_data": DEGRADED}


class ProbeError(Exception):
    """The probe could not be built or run, so nothing was judged."""


def build(cache: Path) -> Path:
    """The probe binary for this source, compiled once per source hash."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
    binary = cache / f"gpu_probe-{digest}"
    if binary.exists():
        return binary
    nvcc = shutil.which("nvcc") or str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "nvcc")
    if not Path(nvcc).exists():
        raise ProbeError("no nvcc on PATH or in $CUDA_HOME/bin")
    cache.mkdir(parents=True, exist_ok=True)
    partial = cache / f"{binary.name}.{os.getpid()}"
    archs = ["-gencode=arch=compute_80,code=sm_80", "-gencode=arch=compute_90,code=[sm_90,compute_90]"]
    done = subprocess.run(
        [nvcc, "-O2", "-std=c++17", *archs, "-o", str(partial), str(SOURCE), "-lnvidia-ml"],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    if done.returncode != 0:
        raise ProbeError(f"nvcc failed: {done.stderr.strip()[-2000:]}")
    partial.replace(binary)  # atomic, so two checks building at once both end with a whole binary
    return binary


def run(command: list[str], gpus: list[int], timeout: float = 600) -> dict[str, Any]:
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus))}
    done = subprocess.run(command, capture_output=True, text=True, env=env, check=False, timeout=timeout)
    if done.returncode != 0:
        raise ProbeError(f"probe exited {done.returncode}: {done.stderr.strip()[-2000:]}")
    report: dict[str, Any] = json.loads(done.stdout)
    return report


def physical(gpu: dict[str, Any]) -> int:
    """The nvidia-smi index, which is what check.sh and the runner speak."""
    index = gpu.get("nvml_index")
    return int(index if index is not None else gpu["gpu"])


def link_rate(gpu: dict[str, Any]) -> float | None:
    """GB/s the GPU's active links carry one way, or None when the probe saw no link speeds."""
    speeds = [link["speed_mbps"] for link in gpu["nvlink"]["links"] if link["active"] and link["speed_mbps"]]
    return sum(speeds) / 1000 if speeds else None


Finding = tuple[str, str]  # (severity, what was found)


def device_findings(gpu: dict[str, Any]) -> list[Finding]:
    """What NVML says about one GPU: its fabric, links, memory, clocks and PCIe link."""
    found: list[Finding] = []
    fabric = gpu["fabric"]
    if fabric["state"] in ("not_started", "in_progress") or fabric.get("status", "success") != "success":
        found.append((BAD, f"fabric registration {fabric['state']}, {fabric.get('status')}"))
    for link in gpu["nvlink"]["links"]:
        if not link["active"]:
            found.append((BAD, f"NVLink {link['link']} down"))
        found += [
            (severity, f"NVLink {link['link']}: {link['errors_new'][kind]} {kind} errors under load")
            for kind, severity in LINK_ERRORS.items()
            if link["errors_new"].get(kind)
        ]
    if gpu["ecc"]["volatile_uncorrected"]:
        found.append((BAD, f"{gpu['ecc']['volatile_uncorrected']} uncorrectable ECC errors"))
    rows = gpu["remapped_rows"] or {}
    if rows.get("pending"):
        found.append((BAD, "row remapping pending, needs a GPU reset"))
    if rows.get("failure"):
        found.append((BAD, "row remapping failed"))
    if gpu["pcie_replay_new"]:
        found.append((DEGRADED, f"{gpu['pcie_replay_new']} PCIe replays under load"))
    slow = [reason for reason in gpu["clock_event_reasons"] or [] if reason in SLOWDOWNS]
    if slow:
        found.append((DEGRADED, "clocks held down: " + ", ".join(slow)))
    if (gpu["temperature_c"] or 0) > HOT_C:
        found.append((DEGRADED, f"{gpu['temperature_c']} C"))
    pcie = gpu["pcie"]
    if pcie["width"] and pcie["max_width"] and pcie["width"] < pcie["max_width"]:
        found.append((DEGRADED, f"PCIe x{pcie['width']} of x{pcie['max_width']}"))
    return found


def peer_findings(report: dict[str, Any], gpus: dict[int, dict[str, Any]]) -> list[tuple[int, Finding]]:
    """What the copies between GPUs showed, as (CUDA ordinal, finding)."""
    found: list[tuple[int, Finding]] = []
    for pair in report["pairs"]:
        src, dst = gpus[pair["src"]], gpus[pair["dst"]]
        if not pair["peer"]:
            if src["nvlink"]["active"] and dst["nvlink"]["active"]:
                found += [
                    (a["gpu"], (BAD, f"no peer access to GPU {physical(b)} over active NVLinks"))
                    for a, b in ((src, dst), (dst, src))
                ]
            continue
        rates = [rate for rate in (link_rate(src), link_rate(dst)) if rate]
        if rates and pair["gbps"] < PEER_FLOOR * min(rates):
            text = f"{pair['gbps']:.0f} GB/s to GPU {physical(dst)}, under {PEER_FLOOR:.0%} of {min(rates):.0f}"
            found.append((src["gpu"], (DEGRADED, text)))
    return found


def host_findings(report: dict[str, Any]) -> list[tuple[int, Finding]]:
    """GPUs whose copies to or from the host fall far below the others'."""
    copies = report["host_copies"]
    if len(copies) < 2:
        return []
    found: list[tuple[int, Finding]] = []
    for direction in ("h2d_gbps", "d2h_gbps"):
        median = statistics.median(copy[direction] for copy in copies)
        found += [
            (copy["gpu"], (DEGRADED, f"{direction[:3]} {copy[direction]:.1f} GB/s, median {median:.1f}"))
            for copy in copies
            if copy[direction] < HOST_FLOOR * median
        ]
    return found


def judge(report: dict[str, Any]) -> list[dict[str, Any]]:
    """A verdict per GPU in the report: ok, degraded (usable, worth a look) or bad (move the check elsewhere)."""
    gpus = {gpu["gpu"]: gpu for gpu in report["gpus"]}
    found = {ordinal: device_findings(gpu) for ordinal, gpu in gpus.items()}
    for ordinal, finding in peer_findings(report, gpus) + host_findings(report):
        found[ordinal].append(finding)
    verdicts = []
    for ordinal, gpu in gpus.items():
        severities = {severity for severity, _ in found[ordinal]}
        verdict = BAD if BAD in severities else DEGRADED if DEGRADED in severities else OK
        reasons = list(dict.fromkeys(text for _, text in found[ordinal]))  # a pair can say the same thing twice
        verdicts.append({"gpu": physical(gpu), "verdict": verdict, "reasons": reasons, **facts(report, gpu)})
    return verdicts


def facts(report: dict[str, Any], gpu: dict[str, Any]) -> dict[str, Any]:
    """The numbers a verdict line shows: links, and the median of what this GPU measured as a source."""
    pairs = [pair for pair in report["pairs"] if pair["src"] == gpu["gpu"] and pair["peer"]]
    host = next((copy for copy in report["host_copies"] if copy["gpu"] == gpu["gpu"]), None)

    def median(key: str) -> float | None:
        return statistics.median(pair[key] for pair in pairs) if pairs else None

    return {
        "nvlinks": f"{gpu['nvlink']['active']}/{gpu['nvlink']['present']}",
        "peer_gbps": median("gbps"),
        "peer_bidir_gbps": median("bidir_gbps"),
        "peer_read_latency_us": median("read_latency_us"),
        "h2d_gbps": host["h2d_gbps"] if host else None,
        "d2h_gbps": host["d2h_gbps"] if host else None,
        "numa_local": gpu["numa_local"],
    }


def line(verdict: dict[str, Any]) -> str:
    said = [f"{verdict['nvlinks']} NVLinks"]
    if verdict["peer_gbps"] is not None:
        said.append(
            f"peers {verdict['peer_gbps']:.0f} GB/s one way, {verdict['peer_bidir_gbps']:.0f} both, "
            f"{verdict['peer_read_latency_us']:.2f} us a remote read"
        )
    if verdict["h2d_gbps"] is not None:
        said.append(f"host {verdict['h2d_gbps']:.1f}/{verdict['d2h_gbps']:.1f} GB/s in/out")
    reasons = "; ".join(verdict["reasons"])
    return f"GPU {verdict['gpu']} {verdict['verdict']}: " + (f"{reasons}. " if reasons else "") + ", ".join(said)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("gpus", type=int, nargs="+")
    parser.add_argument(
        "--probe",
        default=os.environ.get("HONING_GPU_PROBE"),
        help="run this command instead of building gpu_probe.cu (tests use a fake); default $HONING_GPU_PROBE",
    )
    parser.add_argument("--mib", type=int, default=256, help="bytes per copy, in MiB")
    parser.add_argument("--iters", type=int, default=8, help="copies per measurement")
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "health.json"
    try:
        command = shlex.split(args.probe) if args.probe else [str(build(cache_dir()))]
        report = run([*command, "--mib", str(args.mib), "--iters", str(args.iters)], args.gpus)
    except ProbeError as error:
        # A probe that cannot run on GPUs nvidia-smi showed as free is itself a finding about the machine,
        # unless it never got that far (no compiler, no binary).
        bad = "probe exited" in str(error)
        verdicts = [{"gpu": gpu, "verdict": BAD, "reasons": [str(error)]} for gpu in args.gpus] if bad else []
        out.write_text(json.dumps({"requested": args.gpus, "error": str(error), "verdicts": verdicts}, indent=2))
        print(f"probe failed: {error}", file=sys.stderr)
        return 3 if bad else 2
    verdicts = judge(report)
    seen = sorted(verdict["gpu"] for verdict in verdicts)
    out.write_text(json.dumps({"requested": args.gpus, "report": report, "verdicts": verdicts}, indent=2))
    if seen != sorted(args.gpus):
        print(f"asked for GPUs {sorted(args.gpus)}, the probe saw {seen}", file=sys.stderr)
        return 2
    for verdict in verdicts:
        print(line(verdict))
    return 3 if any(verdict["verdict"] == BAD for verdict in verdicts) else 0


def cache_dir() -> Path:
    return Path(os.environ.get("HONING_GPU_CACHE") or Path.home() / ".cache" / "honing")


if __name__ == "__main__":
    sys.exit(main())
