"""Explicit full-game runs with video, typed decisions, and verifiable trajectories."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from honing.backends.craftax.harness import CraftaxHarness, load_harness, parse_harness, seed_harness
from honing.backends.craftax.model import DecisionClient, make_request
from honing.backends.craftax.scenarios import CraftaxScenario
from honing.backends.match_files import Lines, progress, reports_errors, write_json
from honing.core import HarnessSpec
from integrations.craftax import engine as game_engine
from integrations.craftax.catalog import ACTIONS, DEFAULT_GOALS, PROTOCOL
from integrations.craftax.engine import CraftaxEngine, runtime_versions

FORMAT = "craftax-match-v1"


def summary(frame: dict[str, Any], reward: float) -> dict[str, Any]:
    return {
        "status": frame["status"],
        "success": frame["status"] == "goal_complete",
        "steps": frame["step"],
        "reward": reward,
        "health": frame["observation"]["player"]["health"],
        "achievements": frame["achievements"],
        "final_frame_hash": frame["frame_hash"],
    }


class Video:
    """Use the original renderer and preserve a playable partial video on interruption."""

    def __init__(self, out: Path, fps: int) -> None:
        import imageio.v2 as imageio

        self._imageio, self._out = imageio, out
        self._writer = imageio.get_writer(out / "replay.mp4", fps=fps, codec="libx264", quality=8, macro_block_size=1)
        self._last: Any = None

    def append(self, pixels: Any) -> None:
        if self._last is None:
            self._imageio.imwrite(self._out / "first-frame.png", pixels)
        self._writer.append_data(pixels)
        self._last = pixels

    def close(self) -> None:
        self._writer.close()
        if self._last is not None:
            self._imageio.imwrite(self._out / "last-frame.png", self._last)


def check_settings(
    scenario: CraftaxScenario,
    policy: str,
    policy_seed: int,
    decision_server: str | None,
    actions: tuple[str, ...],
    video_fps: int,
) -> None:
    if policy not in ("random", "actions", "model"):
        raise ValueError("unknown controller")
    if (policy == "model") != (decision_server is not None):
        raise ValueError("only policy=model requires decision-server")
    if type(policy_seed) is not int or not 0 <= policy_seed < 2**32:
        raise ValueError("policy_seed must be uint32")
    if type(video_fps) is not int or not 1 <= video_fps <= 60:
        raise ValueError("video_fps must be in 1..60")
    if policy == "actions" and (len(actions) < scenario.max_steps or any(a not in ACTIONS for a in actions)):
        raise ValueError("the action sequence must contain valid names and cover max_steps")
    if policy != "actions" and actions:
        raise ValueError("an action sequence requires policy=actions")


def history_entry(action: str, frame: dict[str, Any]) -> dict[str, Any]:
    return {
        "action": action,
        "reward": frame["reward"],
        "health": frame["observation"]["player"]["health"],
        "achievements": frame["achievements"],
    }


class Play:
    """One game played to its end, every frame into ``steps.jsonl`` and every decision into ``decisions.jsonl``."""

    def __init__(
        self,
        scenario: CraftaxScenario,
        harness: CraftaxHarness,
        policy: str,
        rng: random.Random,
        client: DecisionClient | None,
        actions: tuple[str, ...],
    ) -> None:
        self.scenario, self.harness, self.policy, self.rng = scenario, harness, policy, rng
        self.client, self.actions = client, actions
        self.history: list[dict[str, Any]] = []

    def through(
        self, engine: CraftaxEngine, out: Path, video_fps: int | None, started: float
    ) -> tuple[dict[str, Any], float]:
        """The last frame and the total reward. ``video_fps`` is None for a run without video."""
        with Lines(out / "steps.jsonl") as steps, Lines(out / "decisions.jsonl") as decisions:
            frame, reward = engine.reset(), 0.0
            steps.write({"event": "reset", "frame": frame})
            video = Video(out, video_fps) if video_fps is not None else None
            try:
                if video is not None:
                    video.append(engine.pixels())
                while frame["status"] == "running":
                    before, tick = frame, time.perf_counter()
                    action, request, response = self.decide(frame)
                    latency_ms = (time.perf_counter() - tick) * 1000
                    frame = engine.step(action)
                    reward += frame["reward"]
                    decisions.write(
                        {
                            "step": before["step"],
                            "before_frame_hash": before["frame_hash"],
                            "request": request,
                            "response": response,
                            "chosen": {"action": action},
                            "decision_ms": latency_ms,
                        }
                    )
                    steps.write({"event": "step", "action": action, "frame": frame})
                    self.history.append(history_entry(action, frame))
                    if video is not None:
                        video.append(engine.pixels())
                    if frame["step"] == 1 or frame["step"] % 50 == 0 or frame["status"] != "running":
                        elapsed = time.perf_counter() - started
                        progress(step=frame["step"], status=frame["status"], reward=reward, elapsed_seconds=elapsed)
            finally:
                if video is not None:
                    video.close()
        return frame, reward

    def decide(self, frame: dict[str, Any]) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
        """The action, with the model's request and reply when the model chose it."""
        if self.client is not None:
            request = make_request(frame, self.scenario, self.harness, self.history)
            action, response = self.client.decide(request)
            return action, request, response
        if self.policy == "actions":
            return self.actions[frame["step"]], None, None
        return self.rng.choices(("LEFT", "RIGHT", "UP", "DOWN", "DO"), weights=(1, 1, 1, 1, 3))[0], None, None


def run_match(
    scenario: CraftaxScenario,
    out: Path,
    spec: HarnessSpec,
    *,
    policy: str = "random",
    policy_seed: int = 1,
    decision_server: str | None = None,
    actions: tuple[str, ...] = (),
    record_video: bool = True,
    video_fps: int = 10,
    policy_checksum: str | None = None,
) -> dict[str, Any]:
    """No model failure substitutes a scripted action. Every run gets a new directory."""
    check_settings(scenario, policy, policy_seed, decision_server, actions, video_fps)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    with reports_errors(out):
        harness = parse_harness(spec)
        client = DecisionClient(decision_server) if decision_server is not None else None
        manifest = {
            "format": FORMAT,
            "protocol": PROTOCOL,
            "scenario": scenario.record(),
            "kind": "evaluation" if client else "scripted",
            "controller": policy,
            "policy_seed": policy_seed,
            "runtime": runtime_versions(),
            "actions": list(ACTIONS),
            "harness": list(harness.files),
            "spec_id": spec.spec_id,
            "policy_checksum": policy_checksum,
            "model": client.health() if client else None,
            "record_video": record_video,
            "video_fps": video_fps,
            "clock": "turn-based; exactly one engine step per action; no advancement during inference",
        }
        write_json(out / "manifest.json", manifest)
        play = Play(scenario, harness, policy, random.Random(policy_seed), client, actions)
        with CraftaxEngine(scenario) as engine:
            frame, reward = play.through(engine, out, video_fps if record_video else None, started)
            result = {**summary(frame, reward), "elapsed_seconds": time.perf_counter() - started}
            write_json(out / "result.json", result)
            return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--policy-seed", type=int, default=1)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--goals", default=",".join(DEFAULT_GOALS))
    parser.add_argument("--policy", choices=("random", "actions", "model"), default="random")
    parser.add_argument("--decision-server")
    parser.add_argument("--policy-checksum", help="Policy identity supplied by Honing's episode runner")
    parser.add_argument("--actions", type=Path, help="JSON list of action names; requires policy=actions")
    parser.add_argument("--harness-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--video-fps", type=int, default=10)
    args = parser.parse_args(argv)
    integration = Path(game_engine.__file__).resolve().parent
    actions = json.loads(args.actions.read_text()) if args.actions else []
    if not isinstance(actions, list) or any(not isinstance(a, str) for a in actions):
        parser.error("actions must be a JSON list of action names")
    if args.policy == "actions" and not args.actions:
        parser.error("policy=actions requires --actions")
    scenario = CraftaxScenario(
        args.seed,
        args.max_steps if args.max_steps is not None else len(actions) if actions else 300,
        tuple(args.goals.split(",")),
    )
    spec = load_harness(args.harness_dir) if args.harness_dir else seed_harness(integration)
    out = args.out or Path.cwd() / "runs" / "craftax" / f"full-s{args.seed}-{args.policy}-{uuid.uuid4().hex[:12]}"
    result = run_match(
        scenario,
        out,
        spec,
        policy=args.policy,
        policy_seed=args.policy_seed,
        decision_server=args.decision_server,
        actions=tuple(actions),
        record_video=not args.no_video,
        video_fps=args.video_fps,
        policy_checksum=args.policy_checksum,
    )
    print(json.dumps({"event": "saved", "out": str(out), **result}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
