"""Play a kitchen with one independent decision request per chef and tick."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from integrations.overcooked.decisions import DecisionClient, make_request
from integrations.overcooked.engine import Engine, Scenario, canonical
from integrations.overcooked.recording import Recorder, new_run, replay


class PairRecorder(Recorder):
    """Keep the pilot's per-call JSONL alongside the native joint-action replay."""

    def append_calls(self, calls: list[dict[str, Any]]) -> None:
        with (self.out / "model-calls.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("".join(canonical(call) + "\n" for call in calls))

    def snapshot(self) -> Path:
        destination = super().snapshot()
        calls = self.out / "model-calls.jsonl"
        if calls.exists():
            shutil.copyfile(calls, destination / calls.name)
        return destination


def choose_actions(
    clients: tuple[DecisionClient, DecisionClient],
    frame: dict[str, Any],
    history: list[dict[str, Any]],
    *,
    calls: list[dict[str, Any]] | None = None,
) -> list[str]:
    actions = []
    for chef, client in enumerate(clients):
        request = make_request(frame, chef, history=history[-4:])
        reply = client.decide(request)
        if calls is not None:
            calls.append({"request": request, "reply": reply})
        actions.append(reply["answers"]["action"]["choice"])
    return actions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision-server", required=True, help="Chef 0 decision endpoint")
    parser.add_argument("--partner-decision-server", required=True, help="Chef 1 decision endpoint")
    parser.add_argument("--layout", default="cramped_room")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--old-dynamics", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    clients = (DecisionClient(args.decision_server), DecisionClient(args.partner_decision_server))
    out = (args.out or new_run()).resolve()
    with Engine(Scenario(layout=args.layout, max_steps=args.max_steps, old_dynamics=args.old_dynamics)) as engine:
        recorder = PairRecorder(engine, out, {"controller": "actions", "kind": "model-pair"})
        try:
            frame = engine.observe()
            history: list[dict[str, Any]] = []
            while frame["status"] == "running":
                before = frame
                calls: list[dict[str, Any]] = []
                actions = choose_actions(clients, frame, history, calls=calls)
                frame = engine.step(actions)
                recorder.append(before, actions, frame, {"request": None, "response": None, "chosen": actions[0]})
                recorder.append_calls(calls)
                history.append({"actions": actions, "reward": frame["reward"]})
            result = {"out": str(out), **recorder.finish()}
        except Exception as error:
            recorder.abort(error)
            raise
    if args.verify:
        result["verified"] = replay(out)["verified"]
    print(json.dumps(result))


if __name__ == "__main__":
    main()
