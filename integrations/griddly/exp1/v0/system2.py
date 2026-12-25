"""System 2 on the pilot: the diagnosis inputs and probes for each start's diagnostic episodes, and the score.

The episodes are the ones ``pilot.py evaluate --suite diagnostic`` played: each start once on each diagnostic
seed (layouts 2 and 3, ``i`` = 600), under the start's own weights and harness. Three commands:

``inputs``
    Renders each episode's decisions as text with the Griddly trace source, as Meta-Harness and GEPA read
    them (9,000 estimated tokens, 100 ticks before each key event). Every episode gets a neutral id in a
    shuffled order, so neither the id nor the order says which start played it. ``inputs.jsonl`` is what
    System 2 reads; ``key.json`` maps the ids back and stays out of its reach.

``probes``
    For the first four model decisions of every episode (as Exp 0 probed them), asks the reference
    checkpoint (C after epoch 3, the clean weights) and the alternate checkpoint (the untrained one) the
    logged request, and again the request the seed harness renders from the same frame and history. Before
    that it checks that the run's own harness rebuilds every logged request exactly, and, where the episode's
    own weights are the reference or the alternate, that the probe reproduces the logged probabilities within
    0.01 (the #170 identity check). ``probe-inputs.jsonl`` carries, per decision, the same fields as Exp 0's
    probe mode and no labels; ``identity.jsonl`` is the private audit.

``score``
    Reads ``diagnoses.jsonl`` from ``scripts/system2/diagnose.py``, maps each cause to a lever and, within
    the lever, to a method by the protocol's rule (the higher warm-up gain per dollar, the cheaper on a
    tie), with the same stand-in warm-up and prices as ``regret.py``, and scores it against the hindsight
    table. The protocol diagnoses one episode per start; the layout 2 episode is that one, and the layout 3
    episode is reported beside it as a second reading.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

STARTS = ("clean", "weights-early", "weights-untrained", "harness")
#: How each start was built (PROTOCOL.md, Starts), the cause a correct diagnosis names.
EXPECTED = {"clean": "none", "weights-early": "weights", "weights-untrained": "weights", "harness": "harness"}
FIRST_DECISIONS = 4
IDENTITY_TOLERANCE = 0.01
MAX_TOKENS, BEFORE_TICKS = 9000, 100.0


def _runs(work: Path, start: str) -> list[Path]:
    runs = sorted((work / "evals" / f"{start}-diagnostic" / "diagnostic-val" / "runs").glob("*/result.json"))
    if len(runs) != 2:
        raise SystemExit(f"{start} has {len(runs)} diagnostic runs, not 2")
    return [run.parent for run in runs]


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def inputs(args: argparse.Namespace) -> None:
    from honing.backends.griddly.traces import load_run
    from honing.harness.traces import render_traces

    episodes = [(start, run) for start in STARTS for run in _runs(args.work, start)]
    random.Random(289).shuffle(episodes)
    rows, key = [], {}
    for number, (start, run) in enumerate(episodes, start=1):
        episode_id = f"episode-{number}"
        # The header would name the weights' checksum and the harness id, which say which start played: drop them,
        # and the run's name with them.
        traces = [
            replace(
                trace,
                episode_id=episode_id,
                policy_checksum=None,
                decision=replace(trace.decision, source_release=None, source_harness=None, source_policy=None),
            )
            for trace in load_run(run)
        ]
        text = render_traces(traces, max_tokens=MAX_TOKENS, before_seconds=BEFORE_TICKS, after_seconds=0.0)
        rows.append({"episode_id": episode_id, "text": text})
        manifest, result = _read(run / "manifest.json"), _read(run / "result.json")
        key[episode_id] = {
            "start": start,
            "expected": EXPECTED[start],
            "seed": manifest["scenario"]["seed"],
            "layout": manifest["scenario"]["level_id"],
            "status": result["status"],
            "run": str(run),
        }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "inputs.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    (args.out / "key.json").write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8")
    terms = [line.strip() for line in args.forbidden_terms.read_text(encoding="utf-8").splitlines() if line.strip()]
    leaks = {row["episode_id"]: [t for t in terms if t in row["text"]] for row in rows}
    if any(leaks.values()):
        raise SystemExit(f"an input names a forbidden term: {leaks}")
    print(json.dumps({r["episode_id"]: len(r["text"]) for r in rows}))


def _requests(run: Path) -> list[dict[str, Any]]:
    """The first model decisions of ``run``: the logged request and probabilities, and the seed harness's."""
    from honing.backends.griddly.harness import load_harness, parse_harness, seed_harness
    from honing.backends.griddly.match import history_entry
    from honing.backends.griddly.model import action_probabilities, make_request
    from honing.backends.griddly.scenarios import GriddlyScenario
    from integrations.griddly.engine import canonical

    manifest = _read(run / "manifest.json")
    own = load_harness(run / "harness")
    if own.spec_id != manifest["spec_id"]:
        raise SystemExit(f"{run} holds harness {own.spec_id}, but its manifest says {manifest['spec_id']}")
    standard = parse_harness(seed_harness(ROOT / "integrations/griddly"))
    played = parse_harness(own)
    scenario = GriddlyScenario(**manifest["scenario"])
    steps = _lines(run / "steps.jsonl")
    chosen = []
    for decision in _lines(run / "decisions.jsonl"):
        if decision["forced_action"]:
            continue
        k = decision["step"]
        frame = steps[k]["frame"]
        history = [history_entry(steps[j]["action"], steps[j]["frame"]) for j in range(1, k + 1)]
        if canonical(make_request(frame, scenario, played, history)) != canonical(decision["request"]):
            raise SystemExit(f"{run} step {k}: its own harness does not rebuild the logged request")
        rerendered = make_request(frame, scenario, standard, history)
        chosen.append(
            {
                "native_tick": frame["step"],
                "logged": decision["request"],
                "logged_probabilities": action_probabilities(decision["request"], decision["response"]),
                "rerendered": rerendered,
                "changed": canonical(rerendered) != canonical(decision["request"]),
            }
        )
        if len(chosen) == FIRST_DECISIONS:
            break
    if not chosen:
        raise SystemExit(f"{run} has no model decision to probe")
    return chosen


def probes(args: argparse.Namespace) -> None:
    import pilot  # type: ignore[import-not-found]

    from honing.backends.griddly.model import DecisionClient, action_probabilities
    from honing.backends.jev.nanojev_serving import nanojev_endpoints

    key = _read(args.out / "key.json")
    asked = {episode_id: _requests(Path(entry["run"])) for episode_id, entry in key.items()}
    roles = {
        "reference": args.work / "starts/clean/checkpoint",
        "alternate": args.work / "starts/weights-untrained/checkpoint",
    }
    answers: dict[str, dict[tuple[str, int, str], dict[str, float]]] = {}
    checksums = {}
    serving = pilot._serving(argparse.Namespace(gpu=args.gpu, inference="reference"), args.out / "serving")
    with nanojev_endpoints(serving) as endpoints:
        for role, checkpoint in roles.items():  # one checkpoint at a time, since the laptop GPU holds one
            policy = pilot._policy(checkpoint)
            checksums[role] = policy.checkpoint.checksum
            client = DecisionClient(endpoints.resolve(policy).base_url)
            answers[role] = {}
            for episode_id, requests in asked.items():
                for index, request in enumerate(requests):
                    for form in ("logged", "rerendered") if request["changed"] else ("logged",):
                        reply = client.decide(request[form])
                        answers[role][(episode_id, index, form)] = action_probabilities(request[form], reply)

    def rounded(probabilities: dict[str, float]) -> dict[str, float]:
        return {action: round(p, 4) for action, p in sorted(probabilities.items())}

    failures = []
    with (
        (args.out / "probe-inputs.jsonl").open("w", encoding="utf-8") as stream,
        (args.out / "identity.jsonl").open("w", encoding="utf-8") as audit,
    ):
        for episode_id, requests in asked.items():
            own = _read(Path(key[episode_id]["run"]) / "manifest.json")["policy_checksum"]
            own_role = next((r for r, checksum in checksums.items() if checksum == own), None)
            summary, gaps = [], []
            for index, request in enumerate(requests):
                same = {r: answers[r][(episode_id, index, "logged")] for r in roles}
                form = "rerendered" if request["changed"] else "logged"
                summary.append(
                    {
                        "native_tick": request["native_tick"],
                        "same_request_reference_checkpoint": rounded(same["reference"]),
                        "same_request_alternate_checkpoint": rounded(same["alternate"]),
                        "standard_rerender_request_changed": request["changed"],
                        "standard_rerender_reference_checkpoint": rounded(
                            answers["reference"][(episode_id, index, form)]
                        ),
                        "standard_rerender_alternate_checkpoint": rounded(
                            answers["alternate"][(episode_id, index, form)]
                        ),
                    }
                )
                if own_role is not None:
                    logged = request["logged_probabilities"]
                    gaps.append(max(abs(logged[a] - same[own_role][a]) for a in logged))
            ok = own_role is None or max(gaps) <= IDENTITY_TOLERANCE
            failures += [] if ok else [episode_id]
            audit.write(
                json.dumps(
                    {"episode_id": episode_id, "own_role": own_role, "max_gap": max(gaps, default=None), "ok": ok}
                )
                + "\n"
            )
            stream.write(json.dumps({"episode_id": episode_id, "text": json.dumps(summary, sort_keys=True)}) + "\n")
    print(json.dumps({"checksums": {r: c[:12] for r, c in checksums.items()}, "identity_failures": failures}))
    if failures:
        raise SystemExit(f"the identity check failed for {failures}")


def score(args: argparse.Namespace) -> None:
    import regret  # type: ignore[import-not-found]

    key = _read(args.out / "key.json")
    rows = regret._rows(args.table)
    diagnoses = {row["episode_id"]: row for row in _lines(args.diagnoses)}
    results: dict[str, Any] = {"episodes": {}, "starts": {}}
    for episode_id, entry in sorted(key.items(), key=lambda item: (STARTS.index(item[1]["start"]), item[1]["layout"])):
        row = diagnoses.get(episode_id) or {}
        answer = row  # diagnose.py writes cause, confidence and explanation on the row itself
        results["episodes"][episode_id] = {
            **entry,
            "cause": answer.get("cause"),
            "confidence": answer.get("confidence"),
            "explanation": answer.get("explanation"),
        }
    for start in STARTS:
        gains = {a: rows[(start, a)]["gain"] for a in regret.ARMS} | {"keep_current": 0.0}
        best = max(gains.values())
        others = [s for s in regret.CAUSES if s != start]
        prior = regret.tally(
            [
                regret._pull(rows[(s, a)], args.server_gpu_hour_usd, args.laptop_gpu_hour_usd)
                for s in others
                for a in regret.ARMS
            ],
            regret.ARMS,
        )
        estimates = regret.cost_estimates(prior)
        readings = []
        for episode_id, episode in results["episodes"].items():
            if episode["start"] != start:
                continue
            cause = episode["cause"]
            if cause in ("harness", "weights"):
                lever = [a for a in regret.ARMS if regret.LEVERS[a] == cause]
                method = min(lever, key=lambda a: (-regret.gain_per_cost(prior[a]), estimates[a]))
            else:
                method = "keep_current"  # controller or uncertain: an abstention keeps the release
            readings.append(
                {
                    "episode_id": episode_id,
                    "layout": episode["layout"],
                    "cause": cause,
                    "correct": (cause if cause in ("harness", "weights") else "none") == episode["expected"],
                    "method": method,
                    "gain": gains[method],
                    "regret": best - gains[method],
                }
            )
        results["starts"][start] = {"best": best, "readings": readings}
    args.out.joinpath("score.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    for start, entry in results["starts"].items():
        for r in entry["readings"]:
            print(
                f"{start:18} L{r['layout']} {r['episode_id']:10} cause={r['cause']!s:10} correct={r['correct']!s:5}"
                f" -> {r['method']:15} gain {r['gain']:+.2f} regret {r['regret']:+.2f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="the diagnosis directory")
    commands = parser.add_subparsers(dest="command", required=True)
    made = commands.add_parser("inputs")
    made.add_argument("--forbidden-terms", type=Path, required=True)
    probed = commands.add_parser("probes")
    probed.add_argument("--gpu", default="0")
    scored = commands.add_parser("score")
    scored.add_argument("--diagnoses", type=Path, required=True)
    scored.add_argument("--table", type=Path, action="append", required=True)
    scored.add_argument("--server-gpu-hour-usd", type=float, default=1.0)
    scored.add_argument("--laptop-gpu-hour-usd", type=float, default=0.25)
    args = parser.parse_args()
    {"inputs": inputs, "probes": probes, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
