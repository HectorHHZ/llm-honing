"""The clean agent extends the frozen game without taking combat decisions from Kev."""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from honing.backends.rea_issac.catalog import OPTIONS
from honing.backends.rea_issac.harness import parse_harness, seed_harness
from honing.backends.rea_issac.model import make_request
from honing.backends.rea_issac.scenarios import ReaIssacScenario
from honing.backends.rea_issac_agent import checkpoint as checkpoint_module
from honing.backends.rea_issac_agent import match as agent_match_module
from honing.backends.rea_issac_agent import model_preflight as preflight_module
from honing.backends.rea_issac_agent import model_server as model_server_module
from honing.backends.rea_issac_agent.ascii_observation_ablation import (
    BOSS_FOOTPRINT,
    COMBINED,
    FULL_DETAIL,
    TWO_MAP,
    TWO_MAP_FOOTPRINT,
    render_ablation_request,
)
from honing.backends.rea_issac_agent.ascii_observation_v6 import render_ascii_v6_request
from honing.backends.rea_issac_agent.controller import MODEL_DOOR_CHOICE, AgentController
from honing.backends.rea_issac_agent.match import _model_request, audit_agent_run, run_agent_match
from honing.backends.rea_issac_agent.model_preflight import ENGINE_SHA256, HARNESS, ROOT
from integrations.rea_issac.engine import Engine
from integrations.rea_issac.policy import Baseline


@pytest.mark.unit
def test_baseline_keeps_frozen_engine_and_uses_own_harness() -> None:
    assert hashlib.sha256((ROOT / "integrations/rea_issac/engine.py").read_bytes()).hexdigest() == ENGINE_SHA256
    assert HARNESS != ROOT / "integrations/rea_issac"
    assert parse_harness(seed_harness(HARNESS)).history_steps == 0


@pytest.mark.unit
def test_model_controls_all_combat_inputs() -> None:
    observation = Engine(1002).observe()
    observation["room"]["enemies"] = [{"id": "visible-enemy"}]
    observation["room"]["cleared"] = False
    selected = {"move_x": 1, "move_y": -1, "shoot_x": -1, "shoot_y": 0, "bomb": True}
    executed, reason = AgentController().apply(observation, selected)
    assert executed == selected and executed is not selected
    assert reason == "model_direct_combat"


@pytest.mark.unit
def test_ascii_input_adds_maps_without_removing_combat_choices() -> None:
    scenario = ReaIssacScenario(1002, 1800, 3)
    observation = Engine(scenario.seed, scenario.max_ticks).observe()
    observation["room"]["cleared"] = False
    harness = parse_harness(seed_harness(HARNESS))
    request = make_request(observation, scenario, harness, [])
    offered = _model_request(request, MODEL_DOOR_CHOICE, observation)
    rendered = render_ascii_v6_request(offered, observation, None)
    assert rendered["questions"] == request["questions"]
    assert "Floor map" in rendered["parts"]["essential"][0]
    assert "Whole room" in rendered["parts"]["essential"][0]
    assert "Nearby room" in rendered["parts"]["essential"][0]


@pytest.mark.unit
def test_full_detail_and_boss_footprint_are_independent_input_changes() -> None:
    scenario = ReaIssacScenario(1002, 1800, 3)
    observation = Engine(scenario.seed, scenario.max_ticks).observe()
    observation["room"]["cleared"] = False
    observation["room"]["enemies"] = [
        {"id": "far", "kind": "chaser", "x": 80, "y": 330, "radius": 13, "health": 10},
        {"id": "warden", "kind": "boss", "x": 320, "y": 140, "radius": 26, "health": 100},
    ]
    observation["bullets"] = [{"x": 320, "y": 140, "vx": 0, "vy": 0, "radius": 4, "life": 12, "hostile": True}]
    request = make_request(observation, scenario, parse_harness(seed_harness(HARNESS)), [])

    def map_rows(text: str, label: str) -> list[str]:
        lines = text.splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith(label))
        end = next(i for i in range(start + 2, len(lines)) if lines[i].startswith("+"))
        return lines[start + 2 : end]

    inputs = {
        profile: render_ablation_request(request, observation, None, profile)
        for profile in (FULL_DETAIL, BOSS_FOOTPRINT, COMBINED)
    }
    assert all(rendered["questions"] == request["questions"] for rendered in inputs.values())
    full = inputs[FULL_DETAIL]["parts"]["essential"][0]
    boss = inputs[BOSS_FOOTPRINT]["parts"]["essential"][0]
    both = inputs[COMBINED]["parts"]["essential"][0]
    assert "C" in "".join(map_rows(full, "Room detail view"))
    assert "C" not in "".join(map_rows(boss, "Nearby room view"))
    for text, label in ((boss, "Whole room view"), (boss, "Nearby room view"), (both, "Room detail view")):
        assert any("BBB" in row for row in map_rows(text, label))
    assert map_rows(both, "Room detail view")[7][17] == "X"  # Hostile bullet overlapping the boss.
    assert "WWW" not in both


@pytest.mark.unit
def test_two_map_input_keeps_floor_and_full_room_detail() -> None:
    scenario = ReaIssacScenario(74, 1800, 3)
    observation = Engine(scenario.seed, scenario.max_ticks).observe()
    observation["room"]["enemies"] = [{"id": "enemy", "kind": "chaser", "x": 400, "y": 200, "radius": 13, "health": 8}]
    request = make_request(observation, scenario, parse_harness(seed_harness(HARNESS)), [])
    rendered = render_ablation_request(request, observation, None, TWO_MAP)
    essential = rendered["parts"]["essential"][0]
    assert essential.count("Floor map") == 1
    assert essential.count("Room detail view") == 1
    assert "Whole room view" not in essential and "Nearby room view" not in essential
    assert "C" in essential.split("Room detail view", 1)[1].split("Player:", 1)[0]
    assert rendered["questions"] == request["questions"]


@pytest.mark.unit
def test_two_map_footprint_keeps_boss_size_without_middle_map() -> None:
    scenario = ReaIssacScenario(74, 1800, 3)
    observation = Engine(scenario.seed, scenario.max_ticks).observe()
    observation["room"]["enemies"] = [
        {"id": "warden", "kind": "boss", "x": 320, "y": 140, "radius": 26, "health": 100}
    ]
    request = make_request(observation, scenario, parse_harness(seed_harness(HARNESS)), [])
    rendered = render_ablation_request(request, observation, None, TWO_MAP_FOOTPRINT)
    essential = rendered["parts"]["essential"][0]
    assert essential.count("Floor map") == 1
    assert essential.count("Room detail view") == 1
    assert "Whole room view" not in essential and "Nearby room view" not in essential
    detail = essential.split("Room detail view", 1)[1].split("Player:", 1)[0]
    assert "BBB" in detail
    assert rendered["questions"] == request["questions"]


@pytest.mark.unit
def test_selected_door_navigation_never_chooses_another_door() -> None:
    selected = {"move_x": 1, "move_y": 0, "shoot_x": 0, "shoot_y": -1, "bomb": False}
    observation = {
        "room": {"cleared": True, "enemies": [], "rocks": []},
        "doors": [{"direction": "east", "open": True, "x": 602, "y": 208}],
        "player": {"x": 593.8, "y": 208, "speed": 138, "radius": 10},
        "width": 640,
        "height": 416,
        "fps": 30,
    }
    action, reason = AgentController().apply(observation, selected)
    assert (action["move_x"], action["move_y"]) == (1, -1)
    assert (action["shoot_x"], action["shoot_y"], action["bomb"]) == (0, -1, False)
    assert reason == "model_selected_door_skill"
    observation["doors"] = []
    assert AgentController().apply(observation, selected) == (selected, "model_direct_no_door_target")


@pytest.mark.unit
def test_controller_collects_clear_room_loot_around_rock_without_combat_override() -> None:
    engine = Engine(74, 1800)
    engine.player.update(x=200, y=208)
    engine.room["cleared"] = True
    engine.room["rocks"] = [[290, 160, 60, 100]]
    engine.room["pickups"] = [{"id": "coin-test", "kind": "coin", "x": 400, "y": 208}]
    selected = {"move_x": -1, "move_y": 0, "shoot_x": 1, "shoot_y": 0, "bomb": True}
    controller = AgentController()
    for _ in range(40):
        action, reason = controller.apply(engine.observe(), selected)
        if reason != "post_clear_pickup":
            break
        assert action["shoot_x"] == action["shoot_y"] == 0 and not action["bomb"]
        engine.step(action, 3)
    assert not engine.room["pickups"]
    assert engine.metrics["coins_collected"] == 1
    engine.room["enemies"] = [{"id": "enemy"}]
    assert controller.apply(engine.observe(), selected) == (selected, "model_direct_combat")


@pytest.mark.unit
def test_controller_skips_unavailable_pickups() -> None:
    observation = Engine(74).observe()
    observation["room"]["pickups"] = [
        {"id": "full-heart", "kind": "heart", "x": 320, "y": 208},
        {"id": "shop-item", "kind": "upgrade", "price": 3, "x": 350, "y": 208},
    ]
    selected = {"move_x": 0, "move_y": 0, "shoot_x": 0, "shoot_y": 0, "bomb": False}
    assert AgentController().apply(observation, selected) == (selected, "model_direct_no_door_target")


@pytest.mark.integration
def test_ascii_renderer_handles_real_combat_and_projectiles() -> None:
    scenario = ReaIssacScenario(1002, 900, 3)
    engine = Engine(scenario.seed, scenario.max_ticks)
    harness = parse_harness(seed_harness(HARNESS))
    rule = Baseline()
    previous: dict[str, Any] | None = None
    observed = {"combat": False, "bullets": False, "multiple_rooms": False}
    rooms: set[str] = set()
    for _ in range(300):
        observation = engine.observe()
        rooms.add(observation["room"]["id"])
        observed["combat"] |= bool(observation["room"]["enemies"])
        observed["bullets"] |= bool(observation["bullets"])
        observed["multiple_rooms"] |= len(rooms) > 1
        request = make_request(observation, scenario, harness, [])
        rendered = render_ascii_v6_request(request, observation, previous)
        assert rendered["questions"] == request["questions"]
        if observation["room"]["enemies"]:
            assert "movement previews" in rendered["parts"]["essential"][0]
        action = rule.act(observation)
        previous = {
            "room": observation["room"]["id"],
            "tick": observation["tick"],
            "x": observation["player"]["x"],
            "y": observation["player"]["y"],
            "action": action,
            "observation": observation,
        }
        engine.step(action, 3)
        if engine.status != "running":
            break
    assert all(observed.values())


@pytest.mark.unit
def test_checkpoint_manifest_is_portable_and_rejects_changed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_dir = tmp_path / "downloaded" / "checkpoint"
    checkpoint_dir.mkdir(parents=True)
    names = checkpoint_module.FILES
    files = {}
    for name in names:
        contents = name.encode()
        (checkpoint_dir / name).write_bytes(contents)
        files[name] = hashlib.sha256(contents).hexdigest()
    monkeypatch.setattr(checkpoint_module, "FILES", files)
    monkeypatch.setattr(checkpoint_module, "REVISION", checkpoint_module.weights_checksum(checkpoint_dir))
    manifest_path = tmp_path / "checkpoint.local.json"
    checkpoint_module.write_manifest(checkpoint_dir, manifest_path)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["path"] == str(checkpoint_dir.resolve())
    assert manifest["weightsSha256"] == checkpoint_module.weights_checksum(checkpoint_dir)
    assert (
        checkpoint_module.verify_serving_manifest(manifest_path)["adapter_config_sha256"]
        == files["adapter_config.json"]
    )
    (checkpoint_dir / "head.pt").write_bytes(b"portable")
    monkeypatch.setattr(checkpoint_module, "PORTABLE_HEAD", hashlib.sha256(b"portable").hexdigest())
    portable = checkpoint_module.weights_checksum(checkpoint_dir)
    monkeypatch.setattr(checkpoint_module, "PORTABLE_REVISION", portable)
    with pytest.raises(ValueError, match="manifest differs"):
        checkpoint_module.verify_serving_manifest(manifest_path)
    checkpoint_module.write_manifest(checkpoint_dir, manifest_path)
    assert json.loads(manifest_path.read_text())["revision"] == portable
    checkpoint_module.verify_serving_manifest(manifest_path)
    (checkpoint_dir / "adapter_config.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match=r"adapter_config\.json"):
        checkpoint_module.verify_serving_manifest(manifest_path)
    (checkpoint_dir / "adapter_config.json").write_bytes(b"adapter_config.json")
    (checkpoint_dir / "head.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="wrong SHA-256"):
        checkpoint_module.verify_checkpoint(checkpoint_dir)


@pytest.mark.unit
def test_model_server_verifies_checkpoint_before_loading(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    events: list[object] = []
    manifest = tmp_path / "checkpoint.local.json"
    config = tmp_path / "adapter_config.json"
    config.write_bytes(b"original")
    data = {"manifest_sha256": "pin", "adapter_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest()}
    model = model_server_module.VerifiedKev(None, None, {"path": str(tmp_path), "trainingManifestSha256": "pin"}, 1, 1)
    assert "path" not in model.metadata
    monkeypatch.setattr(model_server_module, "verify_serving_manifest", lambda path: events.append(path) or data)
    monkeypatch.setattr(
        model_server_module.VerifiedKev, "load", lambda settings: events.append(settings.model) or nullcontext(model)
    )
    service = MagicMock(url="http://localhost")
    monkeypatch.setattr(model_server_module, "DecisionServer", lambda address, model: nullcontext(service))
    argv = ["--checkpoint-manifest", str(manifest), "--pins", "pins.json", "--kev-source", "kev", "--gpu", "0"]
    model_server_module.main(argv)
    assert events == [manifest, "kev-4b"]
    service.serve.assert_called_once()
    config.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed while loading"):
        model_server_module.main(argv)
    service.serve.assert_called_once()


@pytest.mark.unit
def test_episode_check_rejects_changed_adapter_config(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = hashlib.sha256(b"original").hexdigest()
    monkeypatch.setattr(agent_match_module, "FILES", {"adapter_config.json": expected})
    monkeypatch.setattr(agent_match_module, "REVISION", "test")

    class Service:
        digest = expected

        def health(self) -> dict[str, Any]:
            return {"metadata": {"revision": "test", "weightsSha256": "test", "adapterConfigSha256": self.digest}}

    service = Service()
    agent_match_module._checked_health(service, "test")
    service.digest = "bad"
    with pytest.raises(ValueError, match=r"adapter_config\.json changed"):
        agent_match_module._checked_health(service, "test")


@pytest.mark.unit
def test_preflight_checks_revision_and_records_seeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from honing.backends.rea_issac.model import DecisionClient

    monkeypatch.setattr(
        DecisionClient,
        "health",
        lambda self: {
            "metadata": {"revision": checkpoint_module.REVISION, "weightsSha256": checkpoint_module.REVISION}
        },
    )
    seen = []

    def fake_run(scenario: ReaIssacScenario, out: Path, _spec: Any, **_kwargs: Any) -> dict[str, Any]:
        seen.append((scenario.seed, scenario.max_ticks, scenario.decision_frames, out.name))
        return {"success": False}

    monkeypatch.setattr(preflight_module, "run_agent_match", fake_run)
    monkeypatch.setattr(preflight_module, "audit_agent_run", lambda _out: {"verified": True})
    summary = preflight_module.run_preflight("http://127.0.0.1:8000", tmp_path / "runs", seeds=(67, 68))
    assert summary["status"] == "complete"
    assert seen == [(67, 1800, 3, "s67-model"), (68, 1800, 3, "s68-model")]
    with pytest.raises(ValueError, match="distinct"):
        preflight_module.run_preflight("http://127.0.0.1:8000", tmp_path / "bad", seeds=(67, 67))


@pytest.mark.unit
def test_preflight_accepts_an_explicit_candidate_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from honing.backends.rea_issac.model import DecisionClient

    candidate = "candidate-checksum"
    monkeypatch.setattr(
        DecisionClient, "health", lambda self: {"metadata": {"revision": candidate, "weightsSha256": candidate}}
    )
    seen = []

    def fake_run(_scenario: ReaIssacScenario, _out: Path, _spec: Any, **kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs["policy_checksum"])
        return {"success": True}

    monkeypatch.setattr(preflight_module, "run_agent_match", fake_run)
    monkeypatch.setattr(preflight_module, "audit_agent_run", lambda _out: {"verified": True})
    summary = preflight_module.run_preflight(
        "http://127.0.0.1:8000", tmp_path / "candidate", seeds=(75,), expected_revision=candidate
    )
    assert summary["checkpoint_sha256"] == candidate and seen == [candidate]


@pytest.mark.integration
def test_proxy_records_and_audits_a_complete_game(tmp_path: Path) -> None:
    class Handler(BaseHTTPRequestHandler):
        revision = "test"

        def do_GET(self) -> None:
            self.send_json({"ready": True, "metadata": {"revision": self.revision, "weightsSha256": self.revision}})

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            move = next(iter(request["questions"]["move"]["criteria"]))
            choices = {"move": move, "shoot": "N", "bomb": "NO"}
            self.send_json(
                {
                    "id": request["id"],
                    "stateText": request["parts"]["essential"][0],
                    "trimmed": [],
                    "tokenAudit": {},
                    "answers": {
                        name: {
                            "choice": choices[name],
                            "probabilities": {
                                option: float(option == choices[name])
                                for option in request["questions"][name]["criteria"]
                            },
                        }
                        for name in OPTIONS
                    },
                }
            )

        def send_json(self, value: dict[str, Any]) -> None:
            body = json.dumps(value).encode()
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
        run_dir = tmp_path / "game"
        result = run_agent_match(
            ReaIssacScenario(9002, 12, 3),
            run_dir,
            seed_harness(HARNESS),
            decision_server=f"http://127.0.0.1:{server.server_port}",
            policy_checksum="test",
        )
        assert result["tick"] == 12
        assert audit_agent_run(run_dir)["verified"]
        metadata_path = run_dir / "agent.json"
        metadata = json.loads(metadata_path.read_text())
        assert metadata["observation_profile"] == "two-map-tactics"
        metadata["served_model"]["metadata"]["weightsSha256"] = "replaced"
        metadata_path.write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match="agent metadata"):
            audit_agent_run(run_dir)
        metadata["served_model"]["metadata"]["weightsSha256"] = "test"
        metadata_path.write_text(json.dumps(metadata))
        decisions = run_dir / "decisions.jsonl"
        rows = [json.loads(line) for line in decisions.read_text().splitlines()]
        del rows[0]["response"]["agentProxy"]
        decisions.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with pytest.raises(ValueError, match="agent decision"):
            audit_agent_run(run_dir)
        Handler.revision = "changed"
        with pytest.raises(ValueError, match="expected Kev checkpoint"):
            run_agent_match(
                ReaIssacScenario(9003, 12, 3),
                tmp_path / "second-game",
                seed_harness(HARNESS),
                decision_server=f"http://127.0.0.1:{server.server_port}",
                policy_checksum="test",
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.unit
@pytest.mark.parametrize("coin", [False, True])
def test_pickup_never_changes_selected_exit(coin: bool) -> None:
    engine = Engine(1)
    engine.current = "-1,0"
    engine.room.update(visited=True, cleared=True, enemies=[], pickups=[])
    engine.player.update(x=585, y=184)
    if coin:
        engine._drop(engine.room, "coin", 594, 205)
    selected = {"move_x": 0, "move_y": -1, "shoot_x": 0, "shoot_y": 0, "bomb": False}
    controller = AgentController()
    assert {"north", "east"} <= {door["direction"] for door in engine.observe()["doors"] if door["open"]}
    for i in range(50):
        action, reason = controller.apply(engine.observe(), selected)
        if i == 0:
            assert reason == "model_selected_door_skill"
        engine.step(action, 3)
        if i == 0:
            assert engine.current == "-1,0"
        if engine.current != "-1,0":
            break
    assert engine.current == "-1,-1"


def _reply(request: dict[str, Any], **choices: str) -> dict[str, Any]:
    return {
        "id": request["id"],
        "stateText": request["parts"]["essential"][0],
        "trimmed": [],
        "tokenAudit": {},
        "answers": {
            name: {
                "choice": choices[name],
                "probabilities": {key: float(key == choices[name]) for key in q["criteria"]},
            }
            for name, q in request["questions"].items()
        },
    }


@pytest.mark.unit
@pytest.mark.parametrize("x,y", [(320, 50), (598, 208), (320, 366), (42, 208), (310, 204)])
def test_warden_tactics_keep_all_moves_and_apply_only_the_model_choice(x: int, y: int) -> None:
    from honing.backends.rea_issac.catalog import DIRECTIONS

    state = Engine(1002, 1800).observe()
    state["player"].update(x=x, y=y)
    state["room"].update(
        kind="boss",
        cleared=False,
        rocks=[],
        enemies=[{"id": "boss", "kind": "boss", "x": 430, "y": 208, "radius": 26, "health": 125}],
    )
    side = 1 if x < 320 else -1
    state["bullets"] = [
        {"x": x + side * 15, "y": y, "vx": -side * 125, "vy": 0, "life": 12, "radius": 4, "hostile": True},
        {"x": x - 24, "y": y, "vx": 0, "vy": 84, "life": 2, "radius": 4, "hostile": True},
    ]
    before = json.dumps(state)
    request = make_request(state, ReaIssacScenario(1002, 1800, 3), parse_harness(seed_harness(HARNESS)), [])
    session = agent_match_module.AgentSession(agent_match_module.TWO_MAP_TACTICS)
    model, plans = session.prepare(request, state)
    assert model and plans and len(plans) == 11
    assert {moves[0] for moves in plans.values()} == set(DIRECTIONS)
    assert model["id"] == "rea-issac-t0" and "seed" not in json.dumps(model)
    assert model["questions"]["shoot"] == request["questions"]["shoot"]
    assert model["questions"]["bomb"] == request["questions"]["bomb"]
    options = model["questions"]["tactic"]
    assert "NONE | 1 |" in options["instructions"]
    assert ("First 3 ticks: blocked" in str(options)) == (x != 310)
    for tactic, moves in plans.items():
        reply = _reply(model, tactic=tactic, shoot="NW", bomb="YES")
        proxy, record = session.apply(request, state, model, plans, reply)
        dx, dy = DIRECTIONS[moves[0]]
        assert (
            record["executed_action"]
            == record["selected_action"]
            == {"move_x": dx, "move_y": dy, "shoot_x": -1, "shoot_y": -1, "bomb": True}
        )
        assert record["model_response"] == reply
        assert "tactic" in record["model_response"]["answers"]
        assert proxy["agentProxy"] == "executed-action-only"
    assert before == json.dumps(state)


@pytest.mark.unit
def test_stall_only_adds_information_after_unproductive_stationary_shots() -> None:
    state = Engine(123, 1800).observe()
    state["player"].update(x=250, y=150)
    state["room"].update(
        kind="combat",
        cleared=False,
        rocks=[],
        enemies=[{"id": "enemy", "kind": "chaser", "x": 420, "y": 215, "radius": 13, "health": 10}],
    )
    session = agent_match_module.AgentSession(agent_match_module.TWO_MAP_TACTICS)
    harness = parse_harness(seed_harness(HARNESS))
    for tick in range(0, 25, 3):
        state["tick"] = tick
        state["metrics"]["shots"] = tick // 6
        request = make_request(state, ReaIssacScenario(123, 1800, 3), harness, [])
        observation = agent_match_module._observation(request)
        model, plans = session.prepare(request, observation)
        assert model and plans is None and model["questions"] == request["questions"]
        text = model["parts"]["essential"][0]
        assert ("Before this window" in text) == (tick >= 18)
        if tick >= 18:
            assert "S | 12 | E" in text
        _, record = session.apply(request, observation, model, plans, _reply(model, move="NONE", shoot="E", bomb="NO"))
        assert record["selected_action"] == record["executed_action"]


@pytest.mark.unit
def test_preflight_refuses_same_revision_with_wrong_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from honing.backends.rea_issac.model import DecisionClient

    monkeypatch.setattr(
        DecisionClient,
        "health",
        lambda self: {"metadata": {"revision": checkpoint_module.PORTABLE_REVISION, "weightsSha256": "b" * 64}},
    )
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="expected Kev checkpoint"):
        preflight_module.run_preflight("http://127.0.0.1", out, seeds=(123,))
    assert not out.exists()


@pytest.mark.functional
def test_bad_reply_is_preserved_without_a_fallback(tmp_path: Path) -> None:
    import urllib.error

    from honing.backends.rea_issac.model import DecisionClient

    class Invalid(DecisionClient):
        def health(self) -> dict[str, Any]:
            return {"ready": True, "metadata": {"revision": "test", "weightsSha256": "test"}}

        def _request(self, route: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
            return {"id": "wrong-id", "answers": {}}

    request = make_request(Engine(123).observe(), ReaIssacScenario(123), parse_harness(seed_harness(HARNESS)), [])
    path = tmp_path / "agent_decisions.jsonl"
    with (
        agent_match_module._agent_server(
            Invalid("http://localhost"), path, agent_match_module.TWO_MAP_TACTICS, "test"
        ) as (url, _),
        pytest.raises(urllib.error.HTTPError, match="502"),
    ):
        DecisionClient(url).decide(request)
    rejected = json.loads((tmp_path / "rejected.json").read_text())
    assert rejected["reply"]["id"] == "wrong-id" and rejected["model_request"]["id"] == "rea-issac-t0"
    assert rejected["request_id"] == request["id"] and "context" in rejected["reason"]
    assert not path.exists()
