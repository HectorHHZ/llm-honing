"""Lockstep native Spiders episodes with exact model inputs and executed actions."""

from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from honing.backends.griddly.harness import GriddlyHarness, load_harness, parse_harness, seed_harness, write_harness
from honing.backends.griddly.model import DecisionClient, baseline, make_request, validate_reply
from honing.backends.griddly.scenarios import GriddlyScenario
from honing.backends.griddly.source import adapter_sha256, source_files
from honing.backends.match_files import Lines, reports_errors, write_json
from honing.core import HarnessSpec
from integrations.griddly import engine as game_engine
from integrations.griddly.catalog import ACTIONS, GAME, GAME_SHA256, PROTOCOL
from integrations.griddly.engine import GriddlyEngine, canonical, runtime_versions

FORMAT = "griddly-match-v1"
POLICIES = ("random", "baseline", "teacher", "actions", "model")


def history_entry(action: str, frame: dict[str, Any]) -> dict[str, Any]:
    return {"action": action, "reward": frame["reward"], "status": frame["status"]}


#: How each controller's choice was drawn: (sampled_from, eligibility, eligibility_reason), by (policy, sample).
_DRAWS: dict[tuple[str, bool], tuple[str | None, str, str | None]] = {
    ("model", True): ("model", "behavior", None),
    ("model", False): ("greedy", "label", "greedy"),
    ("teacher", False): ("greedy", "label", "teacher"),
}


def decision_action(policy: str, sample: bool, forced: bool, action: str, after: dict[str, Any]) -> dict[str, Any]:
    """A row's action in the shape of Honing's report (``DecisionAction``, honing/backends/reef/records.py, #259).

    The engine applies the selected action as it is, so applied is the
    selected action, and the next frame's hash acknowledges it. A forced move
    has no model call: one legal action replaces the policy's choice. A model's
    sampled choice was drawn from the reply's probabilities renormalized by
    ``validate_reply``, which the sample builder applies to the same reply, so
    it is ``"model"``. A model's unsampled choice is greedy and, like a
    teacher's, trains as a label only; a scripted controller's is no policy's
    draw and never trains.
    """
    override = {"kind": "forced", "detail": "one legal action"} if forced else None
    sampled, eligibility, reason = (
        (None, "ineligible", "forced") if forced else _DRAWS.get((policy, sample), (None, "ineligible", "scripted"))
    )
    return {
        "sampled_from": sampled,
        "applied": {"options": {"action": action}, "controls": {"action": action}},
        "override": override,
        "ack": {"frame_hash": after["frame_hash"]},
        "eligibility": eligibility,
        "eligibility_reason": reason,
    }


def summary(frame: dict[str, Any], reward: float) -> dict[str, Any]:
    return {
        "status": frame["status"],
        "success": frame["status"] == "won",
        "steps": frame["step"],
        "reward": reward,
        "final_frame_hash": frame["frame_hash"],
    }


def run_kind(policy: str, sample: bool) -> str:
    """What the run is, as its manifest says: a rollout samples the model, an evaluation takes its top choice."""
    if sample:
        return "rollout"
    if policy == "model":
        return "evaluation"
    return "teacher-demonstration" if policy == "teacher" else "scripted"


def is_forced(frame: dict[str, Any]) -> bool:
    """Only one legal action, so nobody is asked."""
    return len(frame["legal_actions"]) == 1


def request_for(
    frame: dict[str, Any],
    policy: str,
    scenario: GriddlyScenario,
    harness: GriddlyHarness,
    history: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """The decision request at ``frame``: the model answers it, and a teacher run keeps it as the label's input."""
    if is_forced(frame) or policy not in ("model", "teacher"):
        return None
    return make_request(frame, scenario, harness, history)


def pick(
    frame: dict[str, Any],
    policy: str,
    rng: random.Random,
    *,
    request: dict[str, Any] | None = None,
    reply: dict[str, Any] | None = None,
    sample: bool = False,
    scripted: str | None = None,
) -> str:
    """The action the controller takes at ``frame``. The audit calls this again on the recorded replies."""
    if policy == "actions":
        assert scripted is not None
        return scripted
    if is_forced(frame):
        return frame["legal_actions"][0]
    if policy == "model":
        assert request is not None and reply is not None
        probabilities = validate_reply(request, reply)
        if sample:
            return rng.choices(list(probabilities), weights=list(probabilities.values()))[0]
        return reply["answers"]["action"]["choice"]
    if policy in ("baseline", "teacher"):
        return baseline(frame)
    return rng.choice(frame["legal_actions"])


def check_settings(
    scenario: GriddlyScenario,
    policy: str,
    policy_seed: int,
    decision_server: str | None,
    actions: tuple[str, ...],
    sample: bool,
) -> None:
    if policy not in POLICIES:
        raise ValueError("unknown policy")
    if (policy == "model") != (decision_server is not None) or (sample and policy != "model"):
        raise ValueError("only model play takes a server and can sample")
    if type(policy_seed) is not int or not 0 <= policy_seed < 2**32:
        raise ValueError("policy_seed must be uint32")
    if policy == "actions" and (len(actions) < scenario.max_steps or any(a not in ACTIONS for a in actions)):
        raise ValueError("prescribed actions must cover the budget and use native names")
    if policy != "actions" and actions:
        raise ValueError("prescribed actions require policy=actions")


def snapshot_source(directory: Path) -> None:
    """Copy the code that plays and audits the run next to it, so an audit can tell when that code changed."""
    directory.mkdir()
    for name, path in source_files().items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())


class Video:
    """``replay.mp4``: one frame after the reset and one after every step."""

    def __init__(self, path: Path, first: Any) -> None:
        imageio = importlib.import_module("imageio.v2")
        self._writer = imageio.get_writer(path, fps=10, codec="libx264", macro_block_size=1)
        self._writer.append_data(first)

    def add(self, pixels: Any) -> None:
        self._writer.append_data(pixels)

    def close(self) -> None:
        self._writer.close()


class Play:
    """One level played to its end, every frame into ``steps.jsonl`` and every decision into ``decisions.jsonl``."""

    def __init__(
        self,
        scenario: GriddlyScenario,
        harness: GriddlyHarness,
        policy: str,
        rng: random.Random,
        client: DecisionClient | None,
        sample: bool,
        actions: tuple[str, ...],
    ) -> None:
        self.scenario, self.harness, self.policy, self.rng = scenario, harness, policy, rng
        self.client, self.sample, self.actions = client, sample, actions
        self.history: list[dict[str, Any]] = []

    def through(self, engine: GriddlyEngine, out: Path, record_video: bool) -> tuple[dict[str, Any], float]:
        """The last frame and the total reward."""
        with Lines(out / "steps.jsonl", canonical) as steps, Lines(out / "decisions.jsonl", canonical) as decisions:
            frame, reward = engine.reset(), 0.0
            steps.write({"event": "reset", "frame": frame})
            video = Video(out / "replay.mp4", engine.pixels()) if record_video else None
            try:
                while frame["status"] == "running":
                    before, tick = frame, time.perf_counter()
                    action, request, reply = self.decide(frame)
                    latency_ms = (time.perf_counter() - tick) * 1000
                    frame = engine.step(action)
                    reward += frame["reward"]
                    decisions.write(
                        {
                            "step": before["step"],
                            "before_frame_hash": before["frame_hash"],
                            "request": request,
                            "response": reply,
                            "chosen": {"action": action},
                            "applied": action,
                            "forced_action": is_forced(before),
                            "decision_ms": latency_ms,
                            "action": decision_action(self.policy, self.sample, is_forced(before), action, frame),
                        }
                    )
                    steps.write({"event": "step", "action": action, "frame": frame})
                    self.history.append(history_entry(action, frame))
                    if video is not None:
                        video.add(engine.pixels())
            finally:
                if video is not None:
                    video.close()
        return frame, reward

    def decide(self, frame: dict[str, Any]) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
        """The action, with the request it answers and the model's reply when there was one."""
        request = request_for(frame, self.policy, self.scenario, self.harness, self.history)
        reply = self.client.decide(request) if self.client is not None and request is not None else None
        scripted = self.actions[frame["step"]] if self.policy == "actions" else None
        action = pick(
            frame, self.policy, self.rng, request=request, reply=reply, sample=self.sample, scripted=scripted
        )
        return action, request, reply


def run_match(
    scenario: GriddlyScenario,
    out: Path,
    spec: HarnessSpec,
    *,
    policy: str = "random",
    policy_seed: int = 1,
    decision_server: str | None = None,
    policy_checksum: str | None = None,
    actions: tuple[str, ...] = (),
    sample: bool = False,
    record_video: bool = False,
) -> dict[str, Any]:
    """Play one level into the new directory ``out``: its manifest, every frame and decision, then the result."""
    check_settings(scenario, policy, policy_seed, decision_server, actions, sample)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    with reports_errors(out):
        harness = parse_harness(spec)
        write_harness(spec, out / "harness")
        snapshot_source(out / "source")
        client = DecisionClient(decision_server) if decision_server is not None else None
        manifest = {
            "format": FORMAT,
            "adapter_sha256": adapter_sha256(),
            "protocol": PROTOCOL,
            "game": GAME,
            "game_sha256": GAME_SHA256,
            "scenario": scenario.record(),
            "runtime": runtime_versions(),
            "controller": policy,
            "kind": run_kind(policy, sample),
            "sample": sample,
            "policy_seed": policy_seed,
            "policy_checksum": policy_checksum,
            "model": client.health() if client else None,
            "spec_id": spec.spec_id,
            "harness": list(harness.files),
            "actions": ACTIONS,
            "record_video": record_video,
            "clock": "one native step per action; inference does not advance game time",
        }
        write_json(out / "manifest.json", manifest)
        play = Play(scenario, harness, policy, random.Random(policy_seed), client, sample, actions)
        with GriddlyEngine(scenario, render=record_video) as engine:
            frame, reward = play.through(engine, out, record_video)
            result = {**summary(frame, reward), "elapsed_seconds": time.perf_counter() - started}
            write_json(out / "result.json", result)
            return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--policy", choices=("random", "baseline", "teacher", "actions", "model"), default="random")
    parser.add_argument("--policy-seed", type=int, default=1)
    parser.add_argument("--actions", type=Path)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--decision-server")
    parser.add_argument("--policy-checksum")
    parser.add_argument("--harness-dir", type=Path)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    integration = Path(game_engine.__file__).resolve().parent
    actions = json.loads(args.actions.read_text(encoding="utf-8")) if args.actions else []
    if not isinstance(actions, list) or any(not isinstance(a, str) for a in actions):
        parser.error("actions must be a JSON list of native names")
    spec = load_harness(args.harness_dir) if args.harness_dir else seed_harness(integration)
    out = args.out or Path.cwd() / "runs" / "griddly" / f"spiders-{args.policy}-{uuid.uuid4().hex[:12]}"
    result = run_match(
        GriddlyScenario(args.seed, args.level, args.max_steps),
        out,
        spec,
        policy=args.policy,
        policy_seed=args.policy_seed,
        actions=tuple(actions),
        sample=args.sample,
        decision_server=args.decision_server,
        policy_checksum=args.policy_checksum,
        record_video=args.record_video,
    )
    print(json.dumps({"out": str(out), **result}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
