"""Run the frozen clean Kev-4B REA-Issac baseline on chosen seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from honing.backends.rea_issac.harness import seed_harness
from honing.backends.rea_issac.model import DecisionClient
from honing.backends.rea_issac.scenarios import ReaIssacScenario
from honing.backends.rea_issac_agent.checkpoint import PORTABLE_REVISION, REVISION
from honing.backends.rea_issac_agent.match import PROFILES, TWO_MAP_TACTICS, audit_agent_run, run_agent_match

ROOT = Path(__file__).resolve().parents[3]
HARNESS = Path(__file__).parent / "door_choice_safe_lanes_harness"
ENGINE_SHA256 = "36b71568a5016503ed619d85df365f66ce810966d04cb111afd24ce70082e651"


def run_preflight(
    server_url: str,
    output: Path,
    *,
    seeds: tuple[int, ...],
    observation_profile: str = TWO_MAP_TACTICS,
    expected_revision: str | None = None,
) -> dict[str, Any]:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and distinct")
    if observation_profile not in PROFILES:
        raise ValueError("unknown observation profile")
    if output.exists():
        raise FileExistsError(output)
    engine_hash = hashlib.sha256((ROOT / "integrations/rea_issac/engine.py").read_bytes()).hexdigest()
    if engine_hash != ENGINE_SHA256:
        raise ValueError("frozen engine source changed")
    scenarios = [ReaIssacScenario(seed, 1800, 3) for seed in seeds]
    metadata = DecisionClient(server_url).health()["metadata"]
    if expected_revision is None:
        if metadata.get("revision") not in (REVISION, PORTABLE_REVISION):
            raise ValueError("decision service is not serving the expected Kev checkpoint")
        expected_revision = metadata["revision"]
    if metadata.get("revision") != expected_revision or metadata.get("weightsSha256") != expected_revision:
        raise ValueError("decision service is not serving the expected Kev checkpoint")
    spec = seed_harness(HARNESS)
    output.mkdir(parents=True)
    summary: dict[str, Any] = {
        "status": "running",
        "checkpoint_sha256": expected_revision,
        "engine_sha256": ENGINE_SHA256,
        "seeds": list(seeds),
        "decision_frames": 3,
        "max_ticks": 1800,
        "observation_profile": observation_profile,
        "games": [],
    }

    def save() -> None:
        (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    save()
    try:
        for scenario in scenarios:
            run_dir = output / f"s{scenario.seed}-model"
            result = run_agent_match(
                scenario,
                run_dir,
                spec,
                decision_server=server_url,
                policy_checksum=expected_revision,
                observation_profile=observation_profile,
            )
            audit = audit_agent_run(run_dir)
            summary["games"].append({"seed": scenario.seed, "result": result, "audit": audit})
            save()
        summary["status"] = "complete"
        save()
        return summary
    except BaseException:
        summary["status"] = "incomplete"
        save()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision-server", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--observation-profile", choices=PROFILES, default=TWO_MAP_TACTICS)
    parser.add_argument("--expected-revision", choices=(REVISION, PORTABLE_REVISION))
    args = parser.parse_args()
    run_preflight(
        args.decision_server,
        args.out,
        seeds=tuple(args.seeds),
        observation_profile=args.observation_profile,
        expected_revision=args.expected_revision,
    )


if __name__ == "__main__":
    main()
