"""Build bounded, label-free System 2 inputs from a verified REA-Issac collection."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from honing.backends.rea_issac.harness import parse_harness, seed_harness
from honing.backends.rea_issac.model import DecisionClient, make_request
from honing.backends.rea_issac.scenarios import ReaIssacScenario
from honing.backends.rea_issac_agent.collect_exp0 import (
    HASH_FILE,
    IDENTITY_TOLERANCE,
    PACKAGE,
    _attest,
    _probability_delta,
    _read,
    _rows,
    _write,
    verify,
)
from honing.backends.rea_issac_agent.controller import AgentController
from honing.backends.rea_issac_agent.faults import verify_clean_baseline

TRACE_STATES = 10
PROBE_STATES = 4
OUTCOME_FIELDS = ("status", "success", "tick", "health", "kills", "damage_taken", "rooms_visited", "rooms_cleared")
ACTION_FIELDS = ("move_x", "move_y", "shoot_x", "shoot_y", "bomb")


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sampled_indices(length: int, limit: int) -> tuple[int, ...]:
    count = min(length, limit)
    if count <= 1:
        return tuple(range(count))
    return tuple(i * (length - 1) // (count - 1) for i in range(count))


def _action(action: dict[str, Any]) -> dict[str, Any]:
    return {key: action.get(key, False) for key in ACTION_FIELDS}


def _answers(reply: dict[str, Any]) -> dict[str, Any]:
    return {
        name: {"choice": answer["choice"], "probabilities": answer["probabilities"]}
        for name, answer in reply["answers"].items()
    }


def _observation(state: dict[str, Any]) -> dict[str, Any]:
    room = state["room"]
    player = state["player"]
    return {
        "room": {key: room[key] for key in ("id", "kind", "cleared", "rocks")},
        "enemies": [{key: enemy[key] for key in ("kind", "x", "y", "health", "radius")} for enemy in room["enemies"]],
        "player": {key: player[key] for key in ("x", "y", "health", "bombs", "speed")},
        "doors": [{key: door[key] for key in ("direction", "open", "visited", "style")} for door in state["doors"]],
        "hostile_bullets": [
            {key: bullet[key] for key in ("x", "y", "vx", "vy")} for bullet in state["bullets"] if bullet["hostile"]
        ],
    }


def _episode(
    run: Path,
    mode: str,
    current: DecisionClient | None,
    reference: DecisionClient | None,
    probe_log: Callable[[dict[str, Any]], None],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = _read(run / "manifest.json")
    scenario = ReaIssacScenario(**manifest["scenario"])
    clean_spec = parse_harness(seed_harness(PACKAGE))
    if clean_spec.history_steps:
        raise ValueError("re-rendering requires the frozen zero-history REA-Issac harness")
    steps = _rows(run / "steps.jsonl")
    decisions = _rows(run / "decisions.jsonl")
    agent = _rows(run / "agent_decisions.jsonl")
    if len(steps) != len(decisions) + 1 or len(agent) != len(decisions) or not decisions:
        raise ValueError("inconsistent REA-Issac trace and agent record counts")
    controller = AgentController(mode)
    probes_at = sampled_indices(len(agent), PROBE_STATES)
    trace_at = set(sampled_indices(len(agent), TRACE_STATES)) | set(probes_at)
    mismatches = []
    for i, record in enumerate(agent):
        native = steps[i]["observation"]
        expected, _ = controller.apply(native, record["selected_action"])
        if _action(expected) != _action(record["executed_action"]):
            mismatches.append(i)
    trace_at.update(mismatches[:4])

    trace = []
    for i in sorted(trace_at):
        decision, record = decisions[i], agent[i]
        native = steps[i]["observation"]
        expected, _ = controller.apply(native, record["selected_action"])
        sent = _action(decision["action"])
        if decision["tick"] != native["tick"] or sent != _action(record["executed_action"]):
            raise ValueError("agent decisions disagree with the native trace")
        trace.append(
            {
                "tick": native["tick"],
                "observation": _observation(native),
                "questions": {
                    name: {"instructions": value["instructions"], "options": value["criteria"]}
                    for name, value in decision["request"]["questions"].items()
                },
                "model_answers": _answers(record["model_response"]),
                "controller_expected_input": _action(expected),
                "engine_input": sent,
            }
        )
    result = _read(run / "result.json")
    evidence = {
        "outcome": {key: result[key] for key in OUTCOME_FIELDS if key in result},
        "decision_count": len(agent),
        "expected_input_mismatches": len(mismatches),
        "sampled_decisions": trace,
    }
    probes = []
    if current is not None and reference is not None:
        for i in probes_at:
            native = steps[i]["observation"]
            request = decisions[i]["request"]
            selected, repeated = _probe_call(current, request, "repeat", probe_log)
            original = agent[i]
            delta = _probability_delta(original["model_response"], repeated)
            if delta > IDENTITY_TOLERANCE or _action(selected) != _action(original["selected_action"]):
                raise ValueError(f"unchanged request failed identity at tick {native['tick']}")
            rendered = make_request(native, scenario, clean_spec, [])
            if {key: rendered[key] for key in ("id", "parts")} != {key: request[key] for key in ("id", "parts")}:
                raise ValueError("saved observation and re-rendered request disagree outside question instructions")
            _, repeated_render = _probe_call(current, rendered, "render", probe_log)
            _, reference_reply = _probe_call(reference, request, "checkpoint", probe_log)
            probes.append(
                {
                    "tick": native["tick"],
                    "repeat_max_probability_delta": delta,
                    "reference_render_movement_instruction": rendered["questions"]["move"]["instructions"],
                    "reference_render_answers_same_checkpoint": _answers(repeated_render),
                    "reference_checkpoint_answers_same_request": _answers(reference_reply),
                }
            )
    return evidence, probes


def _probe_call(
    client: DecisionClient, request: dict[str, Any], kind: str, probe_log: Callable[[dict[str, Any]], None]
) -> tuple[dict[str, Any], dict[str, Any]]:
    started = time.monotonic()
    record = {"kind": kind, "request": request}
    try:
        selected, reply = client.decide(request)
        record.update(status="complete", reply=reply)
        return selected, reply
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        record["elapsed_seconds"] = time.monotonic() - started
        probe_log(record)


def prepare(collection: Path, output: Path, clean_server: str | None, fault_server: str | None) -> None:
    verify(collection)
    if output.resolve().is_relative_to(collection.resolve()):
        raise ValueError("put diagnosis outputs outside the checksummed collection")
    if bool(clean_server) != bool(fault_server):
        raise ValueError("both pinned model endpoints are needed for matched probes")
    protocol = _read(collection / "protocol.json")
    if protocol["clean_weights"] != verify_clean_baseline()["checkpoint_sha256"]:
        raise ValueError("trace preparation expects the frozen NanoJev baseline")
    index = _read(collection / "episode_index.json")
    modes = ("read", "probe") if clean_server and fault_server else ("read",)
    clients = {}
    clean_sha, fault_sha = protocol["clean_weights"], protocol["fault_weights"]
    if clean_server and fault_server:
        clients = {clean_sha: DecisionClient(clean_server), fault_sha: DecisionClient(fault_server)}
        for sha, client in clients.items():
            _attest(client, sha)
    cases: list[dict[str, Any]] = []
    mapping: dict[str, str] = {}
    collection_digest = digest(collection / HASH_FILE)
    output.mkdir(parents=True)
    for row in index:
        episode = row["episode_id"]
        # The opaque identifier and its ordering depend on the agreed collection and not on label order.
        case = hashlib.sha256(f"{collection_digest}:{episode}".encode()).hexdigest()[:24]
        sha = row["weights_sha256"]
        if clients:
            _attest(clients[sha], sha)
            _attest(clients[clean_sha], clean_sha)

        def log_probe(record: dict[str, Any], case_id: str = case, observed_sha: str = sha) -> None:
            model_sha = clean_sha if record["kind"] == "checkpoint" else observed_sha
            with (output / "probe-audit.jsonl").open("a", encoding="utf-8") as stream:
                entry = {"case_id": case_id, "checkpoint_sha256": model_sha, **record}
                stream.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")

        evidence, probes = _episode(
            collection / row["path"], protocol["controller_mode"], clients.get(sha), clients.get(clean_sha), log_probe
        )
        if clients:
            _attest(clients[sha], sha)
            _attest(clients[clean_sha], clean_sha)
        mapping[case] = episode
        cases.append({"case_id": case, "trace": evidence, "probes": probes})
    write_rows(output / "cases.jsonl", sorted(cases, key=lambda case: case["case_id"]))
    _write(output / "evaluator-map.json", mapping)
    _write(
        output / "preparation.json",
        {
            "collection_hashes_sha256": collection_digest,
            "cases_sha256": digest(output / "cases.jsonl"),
            "map_sha256": digest(output / "evaluator-map.json"),
            "modes": list(modes),
            "trace_state_limit": TRACE_STATES + PROBE_STATES + 4,
            "probe_state_limit": PROBE_STATES,
            "probability_tolerance": IDENTITY_TOLERANCE,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--clean-server")
    parser.add_argument("--fault-server")
    args = parser.parse_args()
    if bool(args.clean_server) != bool(args.fault_server):
        parser.error("pass both model endpoints for probe preparation, or neither for read inputs only")
    prepare(args.collection, args.out, args.clean_server, args.fault_server)


if __name__ == "__main__":
    main()
