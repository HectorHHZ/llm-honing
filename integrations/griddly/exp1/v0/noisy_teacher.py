"""One rule-teacher episode with random actions mixed in, every visited state labelled with the teacher's action.

C's SFT data was built this way (Exp0, plan B): at each decision the episode takes a uniformly random legal action
with probability ``--eps`` and the teacher's action otherwise, and the label is always the teacher's action. The
random actions reach off-route states, such as a spider close by, that a clean teacher never visits. Requests are
built as ``honing.backends.griddly.match`` builds them, under the given harness and with the same history, so a
label's input is what the model sees at play time.

Run it with the Griddly runtime. It writes ``decisions.jsonl``, one row per decision that had more than one legal
action, in the shape ``honing.backends.griddly.decisions.decision_samples`` reads, with the action actually taken
in ``applied``, and ``result.json`` with the episode's outcome.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from honing.backends.griddly.harness import load_harness, parse_harness, seed_harness
from honing.backends.griddly.match import history_entry, is_forced
from honing.backends.griddly.model import baseline, make_request
from honing.backends.griddly.scenarios import GriddlyScenario
from integrations.griddly.engine import GriddlyEngine


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--level", type=int, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--eps", type=float, required=True)
    parser.add_argument("--harness-dir", type=Path, help="the harness the requests are built under (default: seed)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 0.0 <= args.eps <= 1.0:
        parser.error("--eps is a probability")
    integration = Path(__file__).resolve().parents[2]
    spec = load_harness(args.harness_dir) if args.harness_dir else seed_harness(integration)
    harness = parse_harness(spec)
    scenario = GriddlyScenario(args.seed, args.level, args.max_steps)
    # The same stream C's collector used, so an episode is reproducible from its seed, layout and rate.
    rng = random.Random(f"{args.level}-{args.seed}-{args.eps}")
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    reward, random_actions = 0.0, 0
    with GriddlyEngine(scenario) as engine:
        frame = engine.reset()
        while frame["status"] == "running":
            if is_forced(frame):
                action = frame["legal_actions"][0]
            else:
                request = make_request(frame, scenario, harness, history)
                label = baseline(frame)
                action = label
                if rng.random() < args.eps:
                    action = rng.choice(frame["legal_actions"])
                    random_actions += action != label
                rows.append(
                    {
                        "step": frame["step"],
                        "request": request,
                        "chosen": {"action": label},
                        "applied": action,
                        "forced_action": False,
                    }
                )
            frame = engine.step(action)
            reward += frame["reward"]
            history.append(history_entry(action, frame))
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "decisions.jsonl").open("w", encoding="utf-8") as lines:
        for row in rows:
            lines.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    result = {
        "seed": args.seed,
        "level": args.level,
        "eps": args.eps,
        "spec_id": spec.spec_id,
        "status": frame["status"],
        "steps": frame["step"],
        "reward": reward,
        "decisions": len(rows),
        "off_teacher_actions": random_actions,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
