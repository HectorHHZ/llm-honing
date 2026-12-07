"""Stage or reproduce a complete REA-Issac Exp 0 v0 release locally."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from honing.backends.rea_issac_agent.collect_exp0 import HASH_FILE, _files, _read, _rows, _write, verify
from honing.backends.rea_issac_agent.prepare_exp0 import digest
from honing.backends.rea_issac_agent.score_exp0 import MODES, score

REPO = "honinglab/exp0-data"
REMOTE_DIRECTORY = "rea-issac/v0"


def _results(collection: Path, prepared: Path, diagnosis: Path) -> dict[str, Any]:
    verified = verify(collection)
    provenance = _read(prepared / "preparation.json")
    if (
        provenance != _read(diagnosis / "settings.json")["preparation"]
        or provenance["collection_hashes_sha256"] != digest(collection / HASH_FILE)
        or provenance["cases_sha256"] != digest(prepared / "cases.jsonl")
        or provenance["map_sha256"] != digest(prepared / "evaluator-map.json")
    ):
        raise ValueError("prepared inputs and diagnosis settings do not match the release collection")
    index = _read(collection / "episode_index.json")
    mapping = _read(prepared / "evaluator-map.json")
    cases = _rows(prepared / "cases.jsonl")
    if [case["case_id"] for case in cases] != sorted(mapping) or sorted(mapping.values()) != sorted(
        row["episode_id"] for row in index
    ):
        raise ValueError("release cases differ from the collection index")
    replies = _rows(diagnosis / "normalized-replies.jsonl")
    scores = score(index, replies)
    by_case = {(row["episode_id"], row["mode"]): row for row in replies}
    usage: dict[str, Any] = {}
    for mode in MODES:
        attempts = []
        for position, case in enumerate(cases, start=1):
            logged = _read(diagnosis / "calls" / f"{position:02}-{mode}.json")
            final = logged[-1]
            expected = by_case[mapping[case["case_id"]], mode]
            recorded = {
                **final["diagnosis"],
                "cost_usd": final["cost_usd"],
                "response_model": final["response"]["model"],
            }
            if final["status"] != "complete" or any(expected[key] != value for key, value in recorded.items()):
                raise ValueError("normalized diagnosis differs from the API run record")
            attempts.extend(logged)
        billable = [item for item in attempts if "response" in item]
        costs = [item["cost_usd"] for item in billable if item["cost_usd"] is not None]
        usage[mode] = {
            "attempts": len(attempts),
            "failed_attempts": sum(item["status"] != "complete" for item in attempts),
            "elapsed_seconds": sum(item["elapsed_seconds"] for item in attempts),
            "input_tokens": sum((item["response"].get("usage") or {}).get("input_tokens", 0) for item in billable),
            "output_tokens": sum((item["response"].get("usage") or {}).get("output_tokens", 0) for item in billable),
            "known_cost_usd_including_retries": sum(costs),
            "total_cost_usd_including_retries": sum(costs) if len(costs) == len(attempts) else None,
        }
    probe_log = _rows(prepared / "probe-audit.jsonl")
    probe_counts = Counter((row["case_id"], row["kind"], row["status"]) for row in probe_log)
    expected_probes = {
        (case["case_id"], kind, "complete"): len(case["probes"])
        for case in cases
        for kind in ("repeat", "render", "checkpoint")
    }
    if probe_counts != expected_probes:
        raise ValueError("probe call records differ from the paired probe inputs")
    return {
        "collection": verified,
        "scores": scores,
        "api_usage": usage,
        "probe_calls": dict(Counter(row["kind"] for row in probe_log)),
    }


def stage(collection: Path, prepared: Path, diagnosis: Path, output: Path) -> dict[str, Any]:
    sources = {"collection": collection, "prepared": prepared, "diagnosis": diagnosis}
    for source in sources.values():
        if output.resolve().is_relative_to(source.resolve()):
            raise ValueError("release output must be outside its input directories")
        _files(source)  # Reject symlinks before copying.
    results = _results(collection, prepared, diagnosis)
    output.mkdir(parents=True, exist_ok=False)
    for name, source in sources.items():
        shutil.copytree(source, output / name)
    _write(output / "scores.json", results)
    _write(
        output / "receipt.json",
        {
            "dataset_path": f"{REPO}/{REMOTE_DIRECTORY}",
            "source_git_revision": _read(collection / "protocol.json")["code_commit"],
            "collection_hashes_sha256": digest(collection / HASH_FILE),
            "diagnoser_model": _read(diagnosis / "settings.json")["model"],
        },
    )
    _write(output / HASH_FILE, _files(output))
    return reproduce(output)


def reproduce(directory: Path) -> dict[str, Any]:
    if _read(directory / HASH_FILE) != _files(directory):
        raise ValueError("release file list or hashes differ")
    results = _results(directory / "collection", directory / "prepared", directory / "diagnosis")
    if _read(directory / "scores.json") != results:
        raise ValueError("published scores do not reproduce from saved API records")
    return results


def download(revision: str, output: Path) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("use the immutable 40-character Hugging Face commit SHA")
    if output.exists():
        raise FileExistsError(output)
    subprocess.run(
        [
            "hf",
            "download",
            REPO,
            "--repo-type",
            "dataset",
            "--revision",
            revision,
            "--include",
            f"{REMOTE_DIRECTORY}/**",
            "--local-dir",
            str(output),
        ],
        check=True,
    )
    return {"hf_revision": revision, **reproduce(output / REMOTE_DIRECTORY)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    create = subcommands.add_parser("stage")
    create.add_argument("--collection", required=True, type=Path)
    create.add_argument("--prepared", required=True, type=Path)
    create.add_argument("--diagnosis", required=True, type=Path)
    create.add_argument("--out", required=True, type=Path)
    check = subcommands.add_parser("verify")
    check.add_argument("--release", required=True, type=Path)
    fetch = subcommands.add_parser("download-and-verify")
    fetch.add_argument("--revision", required=True)
    fetch.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "stage":
        result = stage(args.collection, args.prepared, args.diagnosis, args.out)
    elif args.command == "verify":
        result = reproduce(args.release)
    else:
        result = download(args.revision, args.out)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
