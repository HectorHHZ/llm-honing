"""Check the System 2 diagnoser CLI end to end, on two recorded tank rounds, in read, probe and agent mode.

Run from the repository root: python scripts/e2e/check_diagnose.py

It reads ``s3114-blue-destroyed`` and ``s3138-red-opponent-self-hit`` from
``tests/fixtures/decision_traces`` with ``load_run``, renders each with
``render_traces``, and writes them as the ``{"episode_id", "text"}`` rows the
shared Exp 0 tools write. The probe results are placeholders, since no probe
ran on these rounds. Then it runs ``scripts/system2/diagnose.py`` as a separate
process in each mode, with the shared Exp 0 prompt and schema, a forbidden-term
list, and a scripted model that refuses a request holding probe results in
read mode or lacking them in probe mode. The rounds go in under the neutral
ids ``tw001`` and ``tw002``.

The agent mode runs the scripted agent (``tests.fakes.harness:diagnosis_agent``)
against the real tool server, ``scripts/system2/diagnosis_tools.py``. The rounds'
decisions are served by the stand-in model of ``check_probe.py`` through
Honing's real ``DecisionServer``, and a weaker stand-in serves as the reference
weights. The agent asks the identity probe, the reference weights and a text
probe, and its sessions' working directories, copied under ``sessions/``, must
hold every probe's rows under the neutral id, with no run name and no digest.

Each run must diagnose both rounds, every record must read back, and the
summary's tokens must be the records' sum.

It prints one line per mode and exits 1 when a check fails.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import re  # noqa: E402
import threading  # noqa: E402

from honing.backends.jev.server import DecisionServer  # noqa: E402
from honing.backends.tank.traces import load_run  # noqa: E402
from honing.harness.diagnosis import DIAGNOSES_FILE, SUMMARY_FILE, DiagnosisRecord, canonical  # noqa: E402
from honing.harness.traces import render_traces  # noqa: E402
from tests.fakes.tank import START_QUALITY, ForecastModel  # noqa: E402

FIXTURES = ROOT / "tests/fixtures/decision_traces"
ROUNDS = {"tw001": "s3114-blue-destroyed", "tw002": "s3138-red-opponent-self-hit"}
RECORDED, REFERENCE = "a" * 64, "b" * 64
AGENT_PROBES = ({}, {"weights": "reference"}, {"strip": ["Fire permitted=true."]})
EXP0 = ROOT / "integrations/_shared/exp0"
# Label field names and generic words that integrations/_shared/exp0/isolation_check.py searches for. Its
# "intervention" is left out: the tank state says "Future interventions are unknown." in every round.
FORBIDDEN = ("fault", "inject", "verified_component", "annotation_status", "no_injection", "clean_request")


def write_inputs(scratch: Path) -> tuple[Path, Path, Path]:
    inputs, probes, terms = scratch / "read-inputs.jsonl", scratch / "probe-inputs.jsonl", scratch / "forbidden.txt"
    with inputs.open("w", encoding="utf-8") as reads, probes.open("w", encoding="utf-8") as repeats:
        for episode_id, name in ROUNDS.items():
            text = render_traces(load_run(FIXTURES / name))
            reads.write(canonical({"episode_id": episode_id, "text": text}) + "\n")
            placeholder = "Placeholder for the CI run: no probe was run on this round."
            repeats.write(canonical({"episode_id": episode_id, "text": placeholder}) + "\n")
    terms.write_text("\n".join(FORBIDDEN) + "\n", encoding="utf-8")
    return inputs, probes, terms


def mode_arguments(scratch: Path, mode: str, recorded: str, reference: str) -> list[str]:
    """The arguments that choose ``mode``'s scripted model or agent and its probes."""
    if mode != "agent":
        chat = ["--chat-factory", "tests.fakes.harness:diagnosis_chat"]
        chat += ["--chat-args", json.dumps({"expect_probes": mode == "probe"})]
        return [*chat, *(("--probes", str(scratch / "probe-inputs.jsonl")) if mode == "probe" else ())]
    runs = scratch / "runs.jsonl"
    rows = [
        {"episode_id": episode_id, "run": str(FIXTURES / name), "server": recorded, "policy_checksum": RECORDED}
        for episode_id, name in ROUNDS.items()
    ]
    runs.write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8")
    agent = ["--agent-factory", "tests.fakes.harness:diagnosis_agent"]
    agent += ["--agent-args", json.dumps({"probes": AGENT_PROBES}), "--runs", str(runs)]
    return [*agent, "--reference-server", reference, "--reference-checksum", REFERENCE]


def session_problem(out: Path) -> str | None:
    """Why the agent sessions' saved working directories are wrong, or ``None``."""
    for episode_id, name in ROUNDS.items():
        workdir = out / "sessions" / episode_id / "workdir"
        files = sorted(path.relative_to(workdir).as_posix() for path in workdir.rglob("*") if path.is_file())
        expected = ["probes/probe-1.jsonl", "probes/probe-2.jsonl", "probes/probe-3.jsonl", "trace.txt"]
        if files != expected:
            return f"{episode_id}'s working directory holds {files}, not {expected}"
        for probe in files[:-1]:
            text = (workdir / probe).read_text(encoding="utf-8")
            rows = [json.loads(line) for line in text.splitlines()]
            if not rows or {row["episode_id"] for row in rows} != {episode_id}:
                return f"{episode_id}'s {probe} is empty or names another episode"
            if name.split("-")[0] in text or re.search(r"\b[0-9a-f]{64}\b", text):
                return f"{episode_id}'s {probe} shows the run's name or a digest"
    return None


def check(scratch: Path, mode: str, recorded: str, reference: str) -> str | None:
    """The reason the run in ``mode`` failed, or ``None``."""
    inputs, _, terms = write_inputs(scratch)
    out = scratch / f"diagnosis-{mode}"
    command = [
        sys.executable,
        str(ROOT / "scripts/system2/diagnose.py"),
        *("--inputs", str(inputs), "--mode", mode, "--out", str(out)),
        *("--prompt", str(EXP0 / "diagnosis_prompt.txt"), "--schema", str(EXP0 / "diagnosis_schema.json")),
        *("--forbidden-terms", str(terms), "--max-total-tokens", "1000000"),
        *mode_arguments(scratch, mode, recorded, reference),
    ]
    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    if not (out / SUMMARY_FILE).exists():
        return f"diagnose.py exited {run.returncode} without a summary: {run.stderr.strip()[-500:]}"
    summary = json.loads((out / SUMMARY_FILE).read_text(encoding="utf-8"))
    if run.returncode:
        return f"diagnose.py exited {run.returncode}: {summary['status']}, {summary.get('error')}"
    rows = (out / DIAGNOSES_FILE).read_text(encoding="utf-8").splitlines()
    records = [DiagnosisRecord.from_json(json.loads(row)) for row in rows]
    if summary["status"] != "complete" or sorted(record.episode_id for record in records) != sorted(ROUNDS):
        return f"the run did not diagnose both rounds: {summary['status']}, {len(records)} records"
    if summary["input_tokens"] != sum(record.input_tokens for record in records):
        return "the summary's input tokens are not the records' sum"
    if mode == "agent" and (problem := session_problem(out)) is not None:
        return problem
    print(
        f"{mode}: {len(records)} rounds diagnosed, {summary['input_tokens']} input tokens, causes {summary['causes']}"
    )
    return None


def serve(quality: float, checksum: str) -> DecisionServer:
    server = DecisionServer(("127.0.0.1", 0), ForecastModel(quality, checksum))
    threading.Thread(target=server.serve, daemon=True).start()
    return server


def main() -> int:
    failures = []
    recorded, reference = serve(0.7, RECORDED), serve(START_QUALITY, REFERENCE)
    try:
        for mode in ("read", "probe", "agent"):
            with tempfile.TemporaryDirectory() as scratch:
                problem = check(Path(scratch), mode, recorded.url, reference.url)
            if problem is not None:
                print(f"{mode}: FAILED: {problem}")
                failures.append(mode)
    finally:
        recorded.stop()
        reference.stop()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
