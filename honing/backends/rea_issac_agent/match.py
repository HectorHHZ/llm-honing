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

from honing.backends.rea_issac.catalog import DIRECTIONS, OPTIONS, action_for
from honing.backends.rea_issac.match import run_match
from honing.backends.rea_issac.model import DecisionClient, validate_reply
from honing.backends.rea_issac.replay import audit_run
from honing.backends.rea_issac.scenarios import ReaIssacScenario
from honing.backends.rea_issac_agent.ascii_observation_ablation import BASE
from honing.backends.rea_issac_agent.ascii_observation_ablation import PROFILES as MAP_PROFILES
from honing.backends.rea_issac_agent.ascii_observation_ablation import TWO_MAP_FOOTPRINT, render_ablation_request
from honing.backends.rea_issac_agent.checkpoint import FILES, PORTABLE_REVISION, REVISION
from honing.backends.rea_issac_agent.controller import DOOR_DIRECTIONS, MODEL_DOOR_CHOICE, AgentController
from honing.backends.rea_issac_agent.stall import StallWindow
from honing.backends.rea_issac_agent.warden import Plan, offer_tactics
from honing.core import HarnessSpec

TWO_MAP_TACTICS = "two-map-tactics"
PROFILES = (TWO_MAP_TACTICS, *MAP_PROFILES)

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
    if profile == TWO_MAP_TACTICS:
        names.extend(["warden.py", "stall.py"])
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
    response["agentProxy"] = "executed-action-only"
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
    request: dict[str, Any], response: dict[str, Any], plans: dict[str, Plan] | None
) -> dict[str, Any]:
    """Validate the unmodified Kev reply, including its actual menu and rounded probabilities."""
    audit = response.get("tokenAudit")
    if (
        response.get("id") != request["id"]
        or response.get("stateText") != request["parts"]["essential"][0]
        or response.get("trimmed") != []
        or not isinstance(audit, dict)
        or any(not isinstance(entry, dict) or entry.get("stateTruncated") is True for entry in audit.values())
    ):
        raise ValueError("model did not preserve complete decision context")
    answers = response.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(request["questions"]):
        raise ValueError("model omitted a question")
    choices: dict[str, str] = {}
    for name, question in request["questions"].items():
        answer = answers[name]
        if not isinstance(answer, dict):
            raise ValueError("invalid model answer")
        probabilities, choice = answer.get("probabilities"), answer.get("choice")
        options = question["criteria"]
        if (
            not isinstance(probabilities, dict)
            or set(probabilities) != set(options)
            or not isinstance(choice, str)
            or choice not in options
        ):
            raise ValueError(f"invalid {name} choice or incomplete probabilities")
        values = list(probabilities.values())
        if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 for value in values):
            raise ValueError(f"invalid {name} probability")
        if abs(sum(values) - 1) > 0.0005 or probabilities[choice] < max(values):
            raise ValueError(f"inconsistent {name} choice probability")
        choices[name] = choice
    if plans is not None:
        choices["move"] = plans[choices.pop("tactic")][0]
    return action_for(choices)


def _selected_open_door(observation: dict[str, Any], selected: dict[str, Any]) -> bool:
    direction = DOOR_DIRECTIONS.get((selected["move_x"], selected["move_y"]))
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
    if (
        expected_revision in (REVISION, PORTABLE_REVISION)
        and metadata.get("adapterConfigSha256") != FILES["adapter_config.json"]
    ):
        raise ValueError("baseline adapter_config.json changed or unverified")
    return {**health, "agentProxy": MODEL_DOOR_CHOICE, "metadata": {k: v for k, v in metadata.items() if k != "path"}}


class AgentSession:
    """Use the same stateful request and execution logic during play and offline replay."""

    def __init__(self, profile: str) -> None:
        self.profile = profile
        self.controller = AgentController()
        self.stall = StallWindow()
        self.door: dict[str, Any] | None = None
        self.previous: dict[str, Any] | None = None
        self.calls = 0
        self.combat = 0

    def prepare(
        self, request: dict[str, Any], state: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, dict[str, Plan] | None]:
        room = state["room"]
        if self.door and self.door["room"] == room["id"] and room["cleared"] and not room["enemies"]:
            return None, None
        self.door = None
        base = _model_request(_ordered_model_input(request), MODEL_DOOR_CHOICE, state)
        profile = TWO_MAP_FOOTPRINT if self.profile == TWO_MAP_TACTICS else self.profile
        model = render_ablation_request(base, state, self.previous, profile)
        model["id"] = f"rea-issac-t{state['tick']}"
        plans = None
        if self.profile == TWO_MAP_TACTICS and room["enemies"]:
            if room["kind"] == "boss":
                plans = offer_tactics(model, state)
            elif room["kind"] == "combat":
                self.stall.annotate(model, state, self.previous)
        return model, plans

    def apply(
        self,
        request: dict[str, Any],
        state: dict[str, Any],
        model: dict[str, Any] | None,
        plans: dict[str, Plan] | None,
        original: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        room = state["room"]
        record: dict[str, Any] = {
            "request_id": request["id"],
            "request_sha256": _digest(request),
            "model_response": original,
            "model_request_wire": None,
        }
        if model is None:
            if not self.door or original is not None:
                raise ValueError("unexpected door continuation")
            selected = self.door["selected"]
            record["door_origin_tick"] = self.door["origin_tick"]
        else:
            if not isinstance(original, dict):
                raise ValueError("missing model reply")
            selected = _selected_from_response(model, original, plans)
            record["model_request_wire"] = json.dumps(model, allow_nan=False)
            self.calls += 1
            if room["cleared"] and not room["enemies"] and _selected_open_door(state, selected):
                self.door = {"room": room["id"], "selected": selected, "origin_tick": state["tick"]}
        executed, reason = self.controller.apply(state, selected)
        if room["enemies"] or not room["cleared"]:
            if selected != executed:
                raise ValueError("controller changed a combat action")
            self.combat += 1
        record.update(selected_action=selected, executed_action=executed, controller_reason=reason)
        self.previous = {
            "room": room["id"],
            "tick": state["tick"],
            "x": state["player"]["x"],
            "y": state["player"]["y"],
            "action": executed,
            "observation": state,
        }
        return _action_reply(request, executed), record


@contextmanager
def _agent_server(
    upstream: DecisionClient, records: Path, profile: str, revision: str
) -> Iterator[tuple[str, dict[str, Any]]]:
    session = AgentSession(profile)
    health = _checked_health(upstream, revision)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/v1/health":
                self.send_error(404)
                return
            self._send(health)

        def do_POST(self) -> None:
            if self.path != "/v1/decide":
                self.send_error(404)
                return
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 4 * 1024 * 1024:
                    raise ValueError("agent request size is invalid")
                request = json.loads(self.rfile.read(length))
                observation = _observation(request)
                model, plans = session.prepare(request, observation)
                original = None
                try:
                    if model is not None:
                        original = upstream._request("/v1/decide", model)
                    response, record = session.apply(request, observation, model, plans, original)
                    validate_reply(request, response)
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    rejected = {
                        "request_id": request["id"],
                        "model_request": model,
                        "reply": exc.doc if isinstance(exc, json.JSONDecodeError) else original,
                        "reason": str(exc),
                    }
                    records.with_name("rejected.json").write_text(json.dumps(rejected, indent=2))
                    raise
                with records.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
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
    observation_profile: str = TWO_MAP_TACTICS,
) -> dict[str, Any]:
    """Run the single-model baseline without changing the frozen game recorder."""
    if observation_profile not in PROFILES:
        raise ValueError("unknown observation profile")
    if scenario.decision_frames != 3:
        raise ValueError("Kev requires three-tick decisions")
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
        "adapter_config_sha256": (
            FILES["adapter_config.json"] if policy_checksum in (REVISION, PORTABLE_REVISION) else None
        ),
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
        or manifest["model"].get("agentProxy") != MODEL_DOOR_CHOICE
        or metadata["served_model"] != manifest["model"]
        or metadata["served_model"]["metadata"].get("weightsSha256") != manifest["policy_checksum"]
        or metadata["served_model"]["metadata"].get("revision") != manifest["policy_checksum"]
        or (
            metadata["served_model"]["metadata"].get("weightsSha256") in (REVISION, PORTABLE_REVISION)
            and (
                metadata["adapter_config_sha256"] != FILES["adapter_config.json"]
                or metadata["served_model"]["metadata"].get("adapterConfigSha256") != metadata["adapter_config_sha256"]
            )
        )
    ):
        raise ValueError("agent metadata changed")
    session = AgentSession(metadata["observation_profile"])
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    decisions = [json.loads(line) for line in (out / "decisions.jsonl").read_text().splitlines()]
    if len(records) != len(decisions):
        raise ValueError("agent decision count differs from match")
    for record, decision in zip(records, decisions, strict=True):
        request = decision["request"]
        state = _observation(request)
        model, plans = session.prepare(request, state)
        response, expected = session.apply(request, state, model, plans, record["model_response"])
        if record != expected or decision["response"] != response or decision["action"] != expected["executed_action"]:
            raise ValueError("agent decision differs from match")
    if session.calls != metadata["upstream_model_calls"]:
        raise ValueError("model call count changed")
    return {
        "verified": True,
        "decisions": len(records),
        "model_calls": session.calls,
        "combat_actions": session.combat,
    }
