"""Check the System 2 diagnoser CLI end to end, on two recorded tank rounds, in read and probe mode.

Run from the repository root: python scripts/e2e/check_diagnose.py

It reads ``s3114-blue-destroyed`` and ``s3138-red-opponent-self-hit`` from
``tests/fixtures/decision_traces`` with ``load_run``, renders each with
``render_traces``, and writes them as the ``{"episode_id", "text"}`` rows the
shared Exp 0 tools write. The probe results are placeholders, since no probe
ran on these rounds. Then it runs ``scripts/system2/diagnose.py`` as a separate
process in each mode, with the shared Exp 0 prompt and schema, a forbidden-term
list, and a scripted model that refuses a request holding probe results in
read mode or lacking them in probe mode. Each run must diagnose both rounds,
every record must read back, and the summary's tokens must be the records' sum.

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

from honing.backends.tank.traces import load_run  # noqa: E402
from honing.harness.diagnosis import DIAGNOSES_FILE, SUMMARY_FILE, DiagnosisRecord, canonical  # noqa: E402
from honing.harness.traces import render_traces  # noqa: E402

ROUNDS = ("s3114-blue-destroyed", "s3138-red-opponent-self-hit")
EXP0 = ROOT / "integrations/_shared/exp0"
# Label field names and generic words that integrations/_shared/exp0/isolation_check.py searches for. Its
# "intervention" is left out: the tank state says "Future interventions are unknown." in every round.
FORBIDDEN = ("fault", "inject", "verified_component", "annotation_status", "no_injection", "clean_request")


def write_inputs(scratch: Path) -> tuple[Path, Path, Path]:
    inputs, probes, terms = scratch / "read-inputs.jsonl", scratch / "probe-inputs.jsonl", scratch / "forbidden.txt"
    with inputs.open("w", encoding="utf-8") as reads, probes.open("w", encoding="utf-8") as repeats:
        for name in ROUNDS:
            text = render_traces(load_run(ROOT / "tests/fixtures/decision_traces" / name))
            reads.write(canonical({"episode_id": name, "text": text}) + "\n")
            placeholder = "Placeholder for the CI run: no probe was run on this round."
            repeats.write(canonical({"episode_id": name, "text": placeholder}) + "\n")
    terms.write_text("\n".join(FORBIDDEN) + "\n", encoding="utf-8")
    return inputs, probes, terms


def check(scratch: Path, mode: str) -> str | None:
    """The reason the run in ``mode`` failed, or ``None``."""
    inputs, probes, terms = write_inputs(scratch)
    out = scratch / f"diagnosis-{mode}"
    command = [
        sys.executable,
        str(ROOT / "scripts/system2/diagnose.py"),
        *("--inputs", str(inputs), "--mode", mode, "--out", str(out)),
        *("--prompt", str(EXP0 / "diagnosis_prompt.txt"), "--schema", str(EXP0 / "diagnosis_schema.json")),
        *("--forbidden-terms", str(terms), "--chat-factory", "tests.fakes.harness:diagnosis_chat"),
        *("--chat-args", json.dumps({"expect_probes": mode == "probe"}), "--max-total-tokens", "1000000"),
        *(("--probes", str(probes)) if mode == "probe" else ()),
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
    print(
        f"{mode}: {len(records)} rounds diagnosed, {summary['input_tokens']} input tokens, causes {summary['causes']}"
    )
    return None


def main() -> int:
    failures = []
    for mode in ("read", "probe"):
        with tempfile.TemporaryDirectory() as scratch:
            problem = check(Path(scratch), mode)
        if problem is not None:
            print(f"{mode}: FAILED: {problem}")
            failures.append(mode)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
