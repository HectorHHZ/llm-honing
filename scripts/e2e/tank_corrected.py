"""The GPU checks of #177 and #170 on #171's fault library: fix a weights fault, and put back a field a fault took.

    python scripts/e2e/tank_corrected.py --config configs/e2e/tank_faults_nanojev.json --work-dir runs/tank-corrected

It builds the library as ``tank_faults.py`` does, without the gate. Every check below is decided by a rule fixed
here before the run, and the run fails when one fails. The seed counts are ``--seeds`` (32).

Each kept weights fault plays 32 diagnosis seeds and 32 held-out seeds from both seats, and the planner teacher
labels every round. Each diagnosis round is diagnosed as weights (scripted until #172), and NanoJev sft on its
corrected decisions, from the fault's weights, makes the fix. A placebo is the same sft on the same rounds with
the fault's own choices as labels, so a gain the fix shows and the placebo does not comes from the teacher's labels.

- leak: the seed sets are disjoint and miss #171's gate seeds. A held-out decision whose state was trained on
  (rounds can open alike) is not probed, and at least half of them are left.
- probe: on the held-out decisions of the fault's questions, the fix raises the teacher's option. The 95%
  bootstrap interval of the mean shift, resampling whole rounds, lies above 0.
- score: on 64 fresh val seeds from both seats, #166's paired interval selector publishes the fix over the fault,
  and does not publish the placebo.

The fault that turns dodge assistance off plays 32 seeds.

- round trip: rendered again under the fault's own harness, every decision is its logged request byte for byte.
- restore: rendered under the clean harness, which puts the assist fields back, the clean weights move toward the
  teacher's option on the changed decisions, with the same interval above 0.

Writes ``results.json`` in the work directory and prints one line per check. Exits 1 when any check fails.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from honing.backends.tank.corrected import CorrectedDecisionProvider
from honing.backends.tank.faults import FAULTS, Library, Release, build
from honing.backends.tank.raw_states import TankRawStates, TankRenderer, teacher_target
from honing.backends.tank.scenarios import pool_tasks
from honing.backends.tank.traces import load_run
from honing.core import (
    DataContract,
    DecisionSample,
    DecisionTrace,
    EvaluationResult,
    TrainingBatch,
    TrainJobSpec,
    UpdateCandidate,
    run_graded,
)
from honing.harness.diagnosis import DiagnosedDecision, Diagnosis
from honing.harness.probe import (
    DecideClient,
    ProbeResult,
    SettingsVariant,
    WeightsVariant,
    decide_request,
    probe,
)
from honing.release import PairedIntervalSelector

WEIGHTS_FAULTS = ("weights-earlier-checkpoint", "weights-reverse-fire-edit", "weights-sft-flipped-weapon")
HARNESS_FAULT = "harness-disable-assistance"
GATE_SEEDS = range(100_000, 100_544)  # #171's gate
DIAGNOSIS, HELD_OUT, HARNESS = 101_000, 102_000, 104_000  # first seeds; validation starts at 103_000
CONFIDENCE, RESAMPLES = 0.95, 10_000


def _validation(fault_id: str, seeds: int) -> range:
    first = 103_000 + 200 * WEIGHTS_FAULTS.index(fault_id)
    return range(first, first + 2 * seeds)


def _play(context: Any, release: Release, seeds: range) -> list[Path]:
    """Both seats of every seed, labelled by the teacher. A round that failed to run fails the check."""
    runner, grader = context.component("runner"), context.component("grader")

    async def play() -> list[Any]:
        return await asyncio.gather(
            *(run_graded(runner, grader, release.harness, task, release.policy()) for task in pool_tasks("val", seeds))
        )

    records = asyncio.run(play())
    failed = [r.task_id for r in records if r.outcome.failure is not None]
    assert not failed, f"{len(failed)} rounds failed to run, the first {failed[0]}"
    runs = [Path(str(r.outcome.workspace_location)) for r in records]
    TankRawStates(context.integration_dir).label(runs)
    return runs


def _scores(context: Any, release: Release, seeds: range) -> list[float]:
    """Each seed's score: the mean of its two seats' grades."""
    runner, grader = context.component("runner"), context.component("grader")
    tasks = pool_tasks("val", seeds)

    async def play() -> list[Any]:
        return await asyncio.gather(
            *(run_graded(runner, grader, release.harness, task, release.policy()) for task in tasks)
        )

    records = asyncio.run(play())
    return [fmean(r.score for r in records[i : i + 2]) for i in range(0, len(records), 2)]


def _select(candidate: Release, parent: str, ours: list[float], theirs: list[float], seeds: range) -> dict[str, Any]:
    evaluation = EvaluationResult(
        task_ids=tuple(f"tank-val-s{seed}" for seed in seeds),
        candidate_scores=tuple(ours),
        incumbent_scores=tuple(theirs),
        evaluated_variant="master",
        records=(),
    )
    decision = PairedIntervalSelector(confidence=CONFIDENCE).decide(
        UpdateCandidate("train", parent, candidate.weights, harness=candidate.harness), evaluation
    )
    low, high = decision.metrics["difference_low"], decision.metrics["difference_high"]
    return {"mean": fmean(ours), "against": fmean(theirs), "interval": [low, high], "published": decision.selected}


def _client(context: Any, release: Release) -> DecideClient:
    client = DecideClient(context.component("endpoints").resolve(release.policy()).base_url)
    assert client.checksum, f"the server at {client.url} reports no weightsSha256"
    return client


def _traces(runs: Sequence[Path], checksum: str, questions: Sequence[str]) -> list[DecisionTrace]:
    traces = [trace for run in runs for trace in load_run(run, policy_checksum=checksum)]
    return [t for t in traces if any(key in questions for key, _ in t.decision.questions)]


def scenario_seeds(runs: Sequence[Path]) -> dict[str, int]:
    """Each round's scenario seed, by its episode id (the run directory's name), from its ``manifest.json``."""
    return {run.name: int(json.loads((run / "manifest.json").read_text(encoding="utf-8"))["seed"]) for run in runs}


def shift(result: ProbeResult, seeds: Mapping[str, int], *, changed_only: bool) -> dict[str, Any]:
    """The mean shift toward the target, and its bootstrap interval with whole scenario seeds resampled.

    Both seats of a seed play the same scenario, so they are one resampling unit, not two (#271 review).
    """
    rows = [row for row in result.rows if row.changed or not changed_only]
    by_seed: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        by_seed[seeds[row.episode_id]].append(row.shift)
    blocks = list(by_seed.values())
    assert blocks, f"{result.variant}: no probed row to measure"
    rng = random.Random(170)
    means = sorted(fmean(s for pick in rng.choices(blocks, k=len(blocks)) for s in pick) for _ in range(RESAMPLES))
    tail = int(RESAMPLES * (1 - CONFIDENCE) / 2)
    return {
        **result.summary(),
        "rows_measured": len(rows),
        "rounds": len({row.episode_id for row in rows}),
        "seeds": len(blocks),
        "mean_before": fmean(row.before for row in rows),
        "mean_after": fmean(row.after for row in rows),
        "agree_before": sum(row.top_before == row.target for row in rows),
        "agree_after": sum(row.top_after == row.target for row in rows),
        "mean_shift": fmean(row.shift for row in rows),
        "interval": [means[tail], means[-tail - 1]],
        "identity": None if result.identity is None else result.identity.to_json(),
    }


def first_choices(decisions: Sequence[DecisionSample]) -> tuple[DecisionSample, ...]:
    """The first decision made on each state, so that the trainer gets one label per model input.

    The fault samples its choices, and rounds of different seeds can reach the same state and choose differently
    there. At 32 seeds such a state fell in both the training and the validation episodes, and the trainer refused
    the batch (#177).
    """
    first: dict[Any, DecisionSample] = {}
    for decision in decisions:
        first.setdefault((decision.parts, decision.questions), decision)
    return tuple(first.values())


def _batch(diagnosed: Sequence[Path], fault_id: str, harness_id: str, *, placebo: bool) -> TrainingBatch:
    """The teacher's corrections of the diagnosis rounds, or with ``placebo`` the fault's own choices on them."""
    diagnoses = []
    for run in diagnosed:
        rows = [json.loads(line) for line in (run / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
        own = tuple(
            DiagnosedDecision(step, key, row["chosen"][key])
            for step, row in enumerate(rows)
            for key in row["questions"]
        )
        diagnoses.append(
            Diagnosis(
                run.name,
                "weights",
                1.0,
                f"scripted: {fault_id}",
                release_id=fault_id,
                harness_id=harness_id,
                decisions=own if placebo else (),
            )
        )
    provider = CorrectedDecisionProvider(
        diagnoses,
        {run.name: run for run in diagnosed},
        labels="system2" if placebo else "teacher",
        batch_id="tank-placebo" if placebo else "tank-corrected-decisions",
    )
    batch = provider.next_batch(DataContract("typed_decisions"))
    assert batch is not None, f"{fault_id}: nothing to train on"
    return replace(batch, decisions=first_choices(batch.decisions)) if placebo else batch


def fix_weights(context: Any, library: Library, fault_id: str, *, steps: int, seeds: int) -> dict[str, Any]:
    fault, clean = library.releases[fault_id], library.clean
    questions = next(f.questions for f in FAULTS if f.fault_id == fault_id)
    trainer = context.component("trainer")
    diagnosed, held_out = _play(context, fault, range(DIAGNOSIS, DIAGNOSIS + seeds)), _play(
        context, fault, range(HELD_OUT, HELD_OUT + seeds)
    )

    def train(batch: TrainingBatch) -> Release:
        job = TrainJobSpec("sft", steps=steps, contract="typed_decisions")
        return Release(fault.harness, trainer.train(job, fault.weights, batch).snapshot)

    corrected = _batch(diagnosed, fault_id, fault.harness.spec_id, placebo=False)
    placebo_batch = _batch(diagnosed, fault_id, fault.harness.spec_id, placebo=True)
    fix, placebo = train(corrected), train(placebo_batch)
    server, fixed, sham = (_client(context, r) for r in (fault, fix, placebo))
    seen = {(d.parts, d.questions) for d in corrected.decisions}
    # Rounds of different seeds can open on the same state. Those decisions were trained on, so none is probed.
    every = _traces(held_out, str(server.checksum), questions)
    traces = [t for t in every if (t.decision.parts, t.decision.questions) not in seen]
    leaked = len(every) - len(traces)
    target = teacher_target({run.name: run for run in held_out})
    probed = {
        name: shift(
            probe(traces, WeightsVariant(name, client, str(client.checksum)), server=server, target=target),
            scenario_seeds(held_out),
            changed_only=False,
        )
        for name, client in (("fix", fixed), ("placebo", sham))
    }
    validation = _validation(fault_id, seeds)
    scores = {
        name: _scores(context, release, validation)
        for name, release in (("fault", fault), ("fix", fix), ("placebo", placebo), ("clean", clean))
    }
    fix_vs_fault = _select(fix, fault_id, scores["fix"], scores["fault"], validation)
    placebo_vs_fault = _select(placebo, fault_id, scores["placebo"], scores["fault"], validation)
    drop = fmean(scores["clean"]) - fmean(scores["fault"])
    checks = {
        "leak": len(traces) >= len(every) / 2,
        "probe": probed["fix"]["interval"][0] > 0,
        "score": fix_vs_fault["published"] and not placebo_vs_fault["published"],
    }
    return {
        "fault": fault_id,
        "questions": list(questions),
        "rounds": {"diagnosis": len(diagnosed), "held_out": len(held_out), "validation_seeds": len(validation)},
        "corrected_decisions": len(corrected.decisions),
        "placebo_decisions": len(placebo_batch.decisions),
        "sft_steps": steps,
        "checksums": {"fault": server.checksum, "fix": fixed.checksum, "placebo": sham.checksum},
        "held_out_states_in_training": leaked,
        "probe": probed,
        "score": {
            "fix_vs_fault": fix_vs_fault,
            "placebo_vs_fault": placebo_vs_fault,
            "clean": fmean(scores["clean"]),
            "recovered": (fmean(scores["fix"]) - fmean(scores["fault"])) / drop if drop > 0 else None,
            "per_seed": scores,
        },
        "checks": checks,
    }


def restore_field(context: Any, library: Library, *, seeds: int) -> dict[str, Any]:
    fault, clean = library.releases[HARNESS_FAULT], library.clean
    runs = _play(context, fault, range(HARNESS, HARNESS + seeds))
    by_name = {run.name: run for run in runs}
    server = _client(context, clean)
    traces = _traces(runs, str(server.checksum), ("motion", "weapon"))
    tool = TankRawStates(context.integration_dir)
    same = TankRenderer(tool, fault.harness, by_name).render(traces)
    exact = sum(request == decide_request(trace) for request, trace in zip(same, traces, strict=True))
    restored = shift(
        probe(
            traces,
            SettingsVariant("clean harness", TankRenderer(tool, clean.harness, by_name)),
            server=server,
            target=teacher_target(by_name),
        ),
        scenario_seeds(runs),
        changed_only=True,
    )
    checks = {"round_trip": exact == len(traces), "restore": restored["interval"][0] > 0}
    return {
        "fault": HARNESS_FAULT,
        "rounds": len(runs),
        "decisions": len(traces),
        "byte_exact": exact,
        "probe": restored,
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1, help="sft steps of each fix and placebo")
    parser.add_argument("--concurrency", type=int, help="rounds played at once (default: the config's)")
    parser.add_argument("--seeds", type=int, default=32, help="seeds per set, at most 100 (default 32)")
    parser.add_argument("--fault", action="append", choices=WEIGHTS_FAULTS, help="only these weights faults")
    args = parser.parse_args(argv)
    if not 1 <= args.seeds <= 100:
        parser.error("--seeds is between 1 and 100")
    n = args.seeds
    sets = [GATE_SEEDS, *(range(first, first + n) for first in (DIAGNOSIS, HELD_OUT, HARNESS))]
    sets += [_validation(fault_id, n) for fault_id in WEIGHTS_FAULTS]
    assert all(not set(a) & set(b) for i, a in enumerate(sets) for b in sets[i + 1 :]), "two seed sets overlap"
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config.pop("gate", None)
    if args.concurrency:
        config["components"]["runner"].setdefault("args", {})["concurrency"] = args.concurrency
    library, context = build(config, args.root, args.work_dir)
    results: dict[str, Any] = {"restore": restore_field(context, library, seeds=n), "fixes": []}
    out = args.work_dir / "results.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    r = results["restore"]
    print(
        f"{HARNESS_FAULT}: {r['byte_exact']}/{r['decisions']} byte exact, shift {r['probe']['mean_shift']:+.4f}"
        f" {r['probe']['interval']} on {r['probe']['rows_measured']} changed rows, checks {r['checks']}"
    )
    for fault_id in args.fault or WEIGHTS_FAULTS:
        fixed = fix_weights(context, library, fault_id, steps=args.steps, seeds=n)
        results["fixes"].append(fixed)
        out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        p, s = fixed["probe"]["fix"], fixed["score"]
        print(
            f"{fault_id}: p(teacher) {p['mean_before']:.3f} -> {p['mean_after']:.3f} {p['interval']},"
            f" score {s['fix_vs_fault']['against']:.3f} -> {s['fix_vs_fault']['mean']:.3f}"
            f" {s['fix_vs_fault']['interval']}, placebo {s['placebo_vs_fault']['mean']:.3f}, checks {fixed['checks']}"
        )
    failed = [
        name for part in (results["restore"], *results["fixes"]) for name, ok in part["checks"].items() if not ok
    ]
    print("all checks pass" if not failed else f"FAILED: {failed}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
