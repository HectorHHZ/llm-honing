"""Agent-only decision proxy around the frozen REA-Issac match recorder."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from honing.backends.rea_issac.catalog import DIRECTIONS, OPTIONS
from honing.backends.rea_issac.match import run_match
from honing.backends.rea_issac.model import DecisionClient, validate_reply
from honing.backends.rea_issac.replay import audit_run
from honing.backends.rea_issac.scenarios import ReaIssacScenario
from honing.backends.rea_issac_agent.ascii_observation_ablation import (
    BASE,
    PROFILES,
    render_ablation_request,
)
from honing.backends.rea_issac_agent.checkpoint import FILES, REVISION
from honing.backends.rea_issac_agent.controller import MODEL_DOOR_CHOICE, AgentController
from honing.core import HarnessSpec

FORMAT = "rea-issac-agent-record-v1"
REVERSE_DIRECTIONS = {vector: name for name, vector in DIRECTIONS.items()}


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _renderer_checksum(profile: str) -> str:
    if profile not in PROFILES:
        raise ValueError("unknown observation profile")
    root = Path(__file__).parent
    names = [f"ascii_observation{suffix}.py" for suffix in ("", "_v2", "_v3", "_v4", "_v5", "_v6")]
    if profile != BASE:
        names.append("ascii_observation_ablation.py")
    data = b"".join((root / name).read_bytes() for name in names)
    return hashlib.sha256(data).hexdigest()


def _observation(request: dict[str, Any]) -> dict[str, Any]:
    state = request["parts"]["essential"][0]
    marker = "Public observation: "
    line = state.split(marker, 1)[1].split("\n", 1)[0]
    observation = json.loads(line)
    if not isinstance(observation, dict) or request["id"].split("-t")[-1] != str(observation["tick"]):
        raise ValueError("agent request lacks the expected public observation")
    return observation


def _ordered_model_input(request: dict[str, Any]) -> dict[str, Any]:
    """Restore the frozen request's wire order after the recorder sorts JSON keys."""
    return {
        "id": request["id"],
        "parts": {name: request["parts"][name] for name in ("essential", "details", "memory", "logs")},
        "questions": {
            name: {
                "type": request["questions"][name]["type"],
                "instructions": request["questions"][name]["instructions"],
                "criteria": {option: request["questions"][name]["criteria"][option] for option in OPTIONS[name]},
            }
            for name in OPTIONS
        },
    }


def _proxy_reply(original: dict[str, Any], action: dict[str, Any]) -> dict[str, Any]:
    choices = {
        "move": REVERSE_DIRECTIONS[action["move_x"], action["move_y"]],
        "shoot": REVERSE_DIRECTIONS[action["shoot_x"], action["shoot_y"]],
        "bomb": "YES" if action.get("bomb", False) else "NO",
    }
    response = json.loads(json.dumps(original))
    for name, options in OPTIONS.items():
        choice = choices[name]
        response["answers"][name] = {
            "choice": choice,
            "probabilities": {option: float(option == choice) for option in options},
        }
    return response


def _model_request(request: dict[str, Any], mode: str, observation: dict[str, Any]) -> dict[str, Any]:
    if mode != MODEL_DOOR_CHOICE or observation["room"]["enemies"] or not observation["room"]["cleared"]:
        return request
    labels = {"north": "N", "east": "E", "south": "S", "west": "W"}
    criteria = {
        labels[door["direction"]]: (
            f"Enter the open {door['direction']} door to {door['destination']}; "
            f"visited={str(door['visited']).lower()}, style={door['style']}."
        )
        for door in observation["doors"]
        if door["open"] and door["direction"] in labels
    }
    if not criteria:
        return request
    if len(criteria) == 1:
        criteria["NONE"] = "Stay in this room instead of entering the open door."
    model_request = json.loads(json.dumps(request))
    model_request["questions"]["move"]["criteria"] = criteria
    return model_request


def _selected_from_response(
    request: dict[str, Any], response: dict[str, Any], mode: str, model_request: dict[str, Any] | None = None
) -> dict[str, Any]:
    if model_request is None:
        model_request = _model_request(request, mode, _observation(request))
    checked = json.loads(json.dumps(response))
    if mode == MODEL_DOOR_CHOICE:
        for answer in checked.get("answers", {}).values():
            probabilities = answer.get("probabilities") if isinstance(answer, dict) else None
            if not isinstance(probabilities, dict) or not probabilities:
                continue
            values = list(probabilities.values())
            if any(
                type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 for value in values
            ):
                continue
            total = sum(values)
            if total > 0 and abs(total - 1.0) <= 0.0005:
                answer["probabilities"] = {option: value / total for option, value in probabilities.items()}
    if model_request is request:
        return validate_reply(request, checked)
    move = checked.get("answers", {}).get("move", {})
    probabilities = move.get("probabilities") if isinstance(move, dict) else None
    offered = model_request["questions"]["move"]["criteria"]
    if not isinstance(probabilities, dict) or set(probabilities) != set(offered):
        raise ValueError("model did not answer exactly the offered open doors")
    expanded = checked
    expanded["answers"]["move"]["probabilities"] = {
        option: probabilities.get(option, 0.0) for option in OPTIONS["move"]
    }
    validation_request = json.loads(json.dumps(request))
    validation_request["parts"]["essential"] = model_request["parts"]["essential"]
    return validate_reply(validation_request, expanded)


def _selected_open_door(observation: dict[str, Any], selected: dict[str, Any]) -> bool:
    directions = {(-1, 0): "west", (1, 0): "east", (0, -1): "north", (0, 1): "south"}
    direction = directions.get((selected["move_x"], selected["move_y"]))
    return any(door["open"] and door["direction"] == direction for door in observation["doors"])


def _action_reply(request: dict[str, Any], action: dict[str, Any]) -> dict[str, Any]:
    """Bridge a selected program phase to the frozen primitive-action recorder."""
    return _proxy_reply(
        {
            "id": request["id"],
            "stateText": request["parts"]["essential"][0],
            "trimmed": [],
            "tokenAudit": {},
            "answers": {},
        },
        action,
    )


def _checked_health(upstream: DecisionClient, expected_revision: str) -> dict[str, Any]:
    health = upstream.health()
    metadata = health.get("metadata", {})
    if metadata.get("revision") != expected_revision or metadata.get("weightsSha256") != expected_revision:
        raise ValueError("decision service is not serving the expected Kev checkpoint")
    if expected_revision == REVISION:
        path = metadata.get("path")
        if not isinstance(path, str):
            raise ValueError("baseline decision service did not report its checkpoint path")
        digest = hashlib.sha256((Path(path) / "adapter_config.json").read_bytes()).hexdigest()
        if digest != FILES["adapter_config.json"]:
            raise ValueError("baseline adapter_config.json changed")
    return health


@contextmanager
def _agent_server(
    upstream: DecisionClient, records: Path, profile: str, revision: str
) -> Iterator[tuple[str, dict[str, Any]]]:
    controller = AgentController()
    health = _checked_health(upstream, revision)
    active_door: dict[str, Any] | None = None
    previous: dict[str, Any] | None = None

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/v1/health":
                self.send_error(404)
                return
            self._send(health)

        def do_POST(self) -> None:
            nonlocal active_door, previous
            if self.path != "/v1/decide":
                self.send_error(404)
                return
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 4 * 1024 * 1024:
                    raise ValueError("agent request size is invalid")
                request = json.loads(self.rfile.read(length))
                observation = _observation(request)
                if active_door is not None and (
                    active_door["room"] != observation["room"]["id"]
                    or observation["room"]["enemies"]
                    or not observation["room"]["cleared"]
                ):
                    active_door = None
                if active_door is not None:
                    selected = active_door["selected"]
                    executed, reason = controller.apply(observation, selected)
                    executed = {**executed, "bomb": executed.get("bomb", False)}
                    response = _action_reply(request, executed)
                    record = {
                        "request_id": request["id"],
                        "request_sha256": _digest(request),
                        "model_response": None,
                        "selected_action": selected,
                        "executed_action": executed,
                        "controller_reason": reason,
                        "door_origin_tick": active_door["origin_tick"],
                        "model_request_wire": None,
                    }
                else:
                    model_request = _model_request(_ordered_model_input(request), MODEL_DOOR_CHOICE, observation)
                    model_request = render_ablation_request(model_request, observation, previous, profile)
                    original = upstream._request("/v1/decide", model_request)
                    selected = _selected_from_response(request, original, MODEL_DOOR_CHOICE, model_request)
                    executed, reason = controller.apply(observation, selected)
                    executed = {**executed, "bomb": executed.get("bomb", False)}
                    if (
                        observation["room"]["cleared"]
                        and not observation["room"]["enemies"]
                        and _selected_open_door(observation, selected)
                    ):
                        active_door = {
                            "room": observation["room"]["id"],
                            "selected": selected,
                            "origin_tick": observation["tick"],
                        }
                    response = _proxy_reply(original, executed)
                    response["stateText"] = request["parts"]["essential"][0]
                    response["tokenAudit"] = {"agentProxy": {"stateTruncated": False}}
                    record = {
                        "request_id": request["id"],
                        "request_sha256": _digest(request),
                        "model_response": original,
                        "selected_action": selected,
                        "executed_action": executed,
                        "controller_reason": reason,
                        "model_request_wire": json.dumps(model_request, allow_nan=False),
                    }
                validate_reply(request, response)
                with records.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                previous = {
                    "room": observation["room"]["id"],
                    "tick": observation["tick"],
                    "x": observation["player"]["x"],
                    "y": observation["player"]["y"],
                    "action": executed,
                    "observation": observation,
                }
                self._send(response)
            except (KeyError, TypeError, ValueError, OSError) as error:
                self.send_error(502, str(error))

        def _send(self, value: dict[str, Any]) -> None:
            body = json.dumps(value, sort_keys=True, allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", health
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def run_agent_match(
    scenario: ReaIssacScenario,
    out: Path,
    spec: HarnessSpec,
    *,
    decision_server: str,
    policy_checksum: str,
    observation_profile: str = BASE,
) -> dict[str, Any]:
    """Run the single-model baseline without changing the frozen game recorder."""
    if observation_profile not in PROFILES:
        raise ValueError("unknown observation profile")
    upstream = DecisionClient(decision_server)
    with _agent_server(upstream, out / "agent_decisions.jsonl", observation_profile, policy_checksum) as (
        proxy,
        health,
    ):
        result = run_match(scenario, out, spec, policy="model", decision_server=proxy, policy_checksum=policy_checksum)
    if _checked_health(upstream, policy_checksum) != health:
        raise ValueError("decision service changed during the episode")
    records_path = out / "agent_decisions.jsonl"
    metadata = {
        "format": FORMAT,
        "controller_mode": MODEL_DOOR_CHOICE,
        "observation_profile": observation_profile,
        "controller_sha256": hashlib.sha256((Path(__file__).parent / "controller.py").read_bytes()).hexdigest(),
        "observation_renderer_sha256": _renderer_checksum(observation_profile),
        "served_model": health,
        "adapter_config_sha256": FILES["adapter_config.json"] if policy_checksum == REVISION else None,
        "agent_decisions_sha256": hashlib.sha256(records_path.read_bytes()).hexdigest(),
        "commit_doors": True,
        "upstream_model_calls": sum(
            json.loads(line)["model_response"] is not None for line in records_path.read_text().splitlines()
        ),
    }
    (out / "agent.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    audit_agent_run(out)
    return result


def audit_agent_run(out: Path) -> dict[str, Any]:
    """Replay the game and reconstruct every model request and controller action."""
    audit_run(out)
    metadata = json.loads((out / "agent.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    records_path = out / "agent_decisions.jsonl"
    if (
        metadata["format"] != FORMAT
        or metadata["controller_mode"] != MODEL_DOOR_CHOICE
        or metadata["observation_profile"] not in PROFILES
        or not metadata["commit_doors"]
        or metadata["controller_sha256"]
        != hashlib.sha256((Path(__file__).parent / "controller.py").read_bytes()).hexdigest()
        or metadata["observation_renderer_sha256"] != _renderer_checksum(metadata["observation_profile"])
        or metadata["agent_decisions_sha256"] != hashlib.sha256(records_path.read_bytes()).hexdigest()
        or metadata["served_model"] != manifest["model"]
        or metadata["served_model"]["metadata"].get("weightsSha256") != manifest["policy_checksum"]
        or metadata["served_model"]["metadata"].get("revision") != manifest["policy_checksum"]
        or (
            metadata["served_model"]["metadata"].get("weightsSha256") == REVISION
            and metadata["adapter_config_sha256"] != FILES["adapter_config.json"]
        )
    ):
        raise ValueError("agent metadata changed")
    controller = AgentController()
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    decisions = [json.loads(line) for line in (out / "decisions.jsonl").read_text().splitlines()]
    if len(records) != len(decisions):
        raise ValueError("agent decision count differs from match")
    previous: dict[str, Any] | None = None
    active_door: dict[str, Any] | None = None
    model_calls = 0
    for record, decision in zip(records, decisions, strict=True):
        request = decision["request"]
        observation = _observation(request)
        if active_door is not None and (
            active_door["room"] != observation["room"]["id"]
            or observation["room"]["enemies"]
            or not observation["room"]["cleared"]
        ):
            active_door = None
        if active_door is not None:
            selected = active_door["selected"]
            executed, reason = controller.apply(observation, selected)
            executed = {**executed, "bomb": executed.get("bomb", False)}
            response = _action_reply(request, executed)
            if (
                record.get("model_response") is not None
                or record.get("model_request_wire") is not None
                or record.get("door_origin_tick") != active_door["origin_tick"]
            ):
                raise ValueError("model-selected door continuation changed")
        else:
            model_request = _model_request(_ordered_model_input(request), MODEL_DOOR_CHOICE, observation)
            model_request = render_ablation_request(
                model_request, observation, previous, metadata["observation_profile"]
            )
            if record.get("model_request_wire") != json.dumps(model_request, allow_nan=False):
                raise ValueError("model input changed")
            selected = _selected_from_response(request, record["model_response"], MODEL_DOOR_CHOICE, model_request)
            executed, reason = controller.apply(observation, selected)
            executed = {**executed, "bomb": executed.get("bomb", False)}
            if (
                observation["room"]["cleared"]
                and not observation["room"]["enemies"]
                and _selected_open_door(observation, selected)
            ):
                active_door = {
                    "room": observation["room"]["id"],
                    "selected": selected,
                    "origin_tick": observation["tick"],
                }
            response = _proxy_reply(record["model_response"], executed)
            response["stateText"] = request["parts"]["essential"][0]
            response["tokenAudit"] = {"agentProxy": {"stateTruncated": False}}
            model_calls += 1
        if (
            record["request_id"] != request["id"]
            or record["request_sha256"] != _digest(request)
            or record["selected_action"] != selected
            or record["executed_action"] != executed
            or record["controller_reason"] != reason
            or decision["response"] != response
            or decision["action"] != executed
        ):
            raise ValueError("agent decision differs from match")
        if observation["room"]["enemies"] and selected != executed:
            raise ValueError("controller changed a combat action")
        previous = {
            "room": observation["room"]["id"],
            "tick": observation["tick"],
            "x": observation["player"]["x"],
            "y": observation["player"]["y"],
            "action": executed,
            "observation": observation,
        }
    if model_calls != metadata["upstream_model_calls"]:
        raise ValueError("model call count changed")
    return {"verified": True, "decisions": len(records), "model_calls": model_calls}
