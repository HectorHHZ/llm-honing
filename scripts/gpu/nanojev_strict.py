"""The NanoJev part of the GPU check: serving, replay, two GPUs, raw states, sft and the direction edit, strictly.

    python scripts/gpu/nanojev_strict.py --work-dir OUT --gpus 0,1,2

on the pinned NanoJev release, from the repository root, after sourcing the env.sh scripts/gpu/setup.sh wrote.
The first two GPUs serve the base and each trained checkpoint side by side. The third serves the base once more,
for the second-GPU check, and then trains, since a GPU with a server on it is locked. Every check is a rule fixed
here, and the script exits 1 when one fails.

- serve: every server reports the checksum of the weights it serves.
- replay: four rounds (two val seeds, both seats) played one at a time, then played again, make the same choice at
  every decision and reach the same states, and every probability agrees within 1e-4.
- gpus: the server on the second GPU answers every logged request within 0.01 of the first, the bound the probe's
  identity check uses, and picks the same option wherever the logged choice was not a near tie.
- raw states: every decision re-renders to its logged request and every round replays from its seed (#204).
- sft: one epoch on the planner teacher's labels of those rounds, run twice, gives one checksum, not the base's.
  On those rows the trained weights raise the teacher's option on average, and agree with it more often.
- edit: one unit of the fire-minus-hold direction raises p(fire) on the weapon rows on average, and no weapon row
  that fired holds after it.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from honing.backends.jev import e2e as jev  # noqa: E402
from honing.backends.tank import e2e as tank  # noqa: E402
from honing.backends.tank.corrected import CorrectedDecisionProvider  # noqa: E402
from honing.backends.tank.faults import FIRE_EDIT, Release  # noqa: E402
from honing.backends.tank.harness import seed_harness  # noqa: E402
from honing.backends.tank.raw_states import TankRawStates, teacher_target  # noqa: E402
from honing.backends.tank.scenarios import load_suite, pool_tasks  # noqa: E402
from honing.backends.tank.traces import load_run  # noqa: E402
from honing.core import DataContract, DecisionTrace, ModelSnapshot, TrainJobSpec, run_graded  # noqa: E402
from honing.harness.diagnosis import Diagnosis  # noqa: E402
from honing.harness.probe import (  # noqa: E402
    DecideClient,
    ProbeResult,
    WeightsVariant,
    decide_request,
    identity_report,
    probe,
)

_spec = importlib.util.spec_from_file_location("check_raw_states", ROOT / "scripts/e2e/check_raw_states.py")
assert _spec is not None and _spec.loader is not None
_raw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_raw)
check_raw_states: Callable[..., dict[str, Any]] = _raw.check

SEEDS = range(105_000, 105_002)  # val seeds no other check plays
REPLAY_TOLERANCE, GPU_TOLERANCE = 1e-4, 0.01


def _play(context: Any, release: Release) -> list[Path]:
    """Both seats of every seed, one round at a time, so no two requests share a batch on the server."""
    runner, grader = context.component("runner"), context.component("grader")

    async def play() -> list[Any]:
        return [
            await run_graded(runner, grader, release.harness, task, release.policy())
            for task in pool_tasks("val", SEEDS)
        ]

    records = asyncio.run(play())
    failed = [r.task_id for r in records if r.outcome.failure is not None]
    if failed:
        raise RuntimeError(f"{len(failed)} rounds failed to run, the first {failed[0]}")
    return [Path(str(r.outcome.workspace_location)) for r in records]


def _rows(run: Path, name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run / name).read_text(encoding="utf-8").splitlines()]


def replay(first: Sequence[Path], second: Sequence[Path]) -> dict[str, Any]:
    decisions, chosen, states, worst = 0, 0, 0, 0.0
    for a, b in zip(first, second, strict=True):
        rows_a, rows_b = _rows(a, "decisions.jsonl"), _rows(b, "decisions.jsonl")
        decisions += max(len(rows_a), len(rows_b))
        chosen += sum(x["chosen"] == y["chosen"] for x, y in zip(rows_a, rows_b, strict=False))
        states += (a / "states.jsonl").read_bytes() == (b / "states.jsonl").read_bytes()
        for x, y in zip(rows_a, rows_b, strict=False):
            for key, answer in x["answers"].items():
                other = y["answers"].get(key, {}).get("probabilities", {})
                for option, p in answer.get("probabilities", {}).items():
                    worst = max(worst, abs(p - other.get(option, -1.0)))
    ok = chosen == decisions and states == len(first) and worst <= REPLAY_TOLERANCE
    return {
        "decisions": decisions,
        "same_choice": chosen,
        "same_states": states,
        "rounds": len(first),
        "largest_difference": worst,
        "ok": ok,
    }


def _client(endpoints: Any, snapshot: ModelSnapshot, harness: Any) -> DecideClient:
    client = DecideClient(endpoints.resolve(Release(harness, snapshot).policy()).base_url)
    if client.checksum != snapshot.checkpoint.checksum:
        raise RuntimeError(f"{client.url} serves {client.checksum}, not {snapshot.checkpoint.checksum}")
    return client


def _traces(runs: Sequence[Path], checksum: str) -> list[DecisionTrace]:
    return [trace for run in runs for trace in load_run(run, policy_checksum=checksum)]


def _measure(result: ProbeResult, rows: Callable[[Any], bool] = lambda row: True) -> dict[str, Any]:
    picked = [row for row in result.rows if rows(row)]
    if not picked:
        raise RuntimeError(f"{result.variant}: no row to measure")
    return {
        "rows": len(picked),
        "mean_before": fmean(row.before for row in picked),
        "mean_after": fmean(row.after for row in picked),
        "mean_shift": fmean(row.shift for row in picked),
        "largest_difference": max(row.max_difference for row in picked),
        "agree_before": sum(row.top_before == row.target for row in picked),
        "agree_after": sum(row.top_after == row.target for row in picked),
    }


def _context(work: Path, integration: Path, serving: str) -> Any:
    """A tank campaign context in ``work``: the pinned NanoJev served on ``serving``, and tank's runner and grader."""
    work.mkdir(parents=True, exist_ok=False)
    context = tank.E2EContext(
        root=ROOT,
        integration_dir=integration,
        work_dir=work,
        suite=load_suite(integration / tank.DEFAULT_SUITE),
        validation_tasks=(),
        harness_tasks=(),
    )
    context.components["model_source"] = jev.model_source(context)
    context.components["endpoints"] = jev.endpoints(context, gpus=serving)
    context.components["runner"] = tank.episode_runner(context, concurrency=1)
    context.components["grader"] = tank.grader(context)
    return context


def _teacher_batch(runs: Sequence[Path], harness: Any) -> Any:
    """Every run diagnosed as a weights fault, so the batch is each decision with the teacher's label."""
    diagnoses = [
        Diagnosis(run.name, "weights", 1.0, "strict check", release_id="clean", harness_id=harness.spec_id)
        for run in runs
    ]
    batch = CorrectedDecisionProvider(diagnoses, {run.name: run for run in runs}, labels="teacher").next_batch(
        DataContract("typed_decisions")
    )
    if batch is None:
        raise RuntimeError("the teacher labelled nothing to train on")
    return batch


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--gpus", required=True, help="three GPUs: two to serve, one to serve again and then train")
    args = parser.parse_args(argv)
    first, second, third = args.gpus.split(",")
    integration = ROOT / tank.DEFAULT_INTEGRATION
    work = args.work_dir.resolve()
    context = _context(work, integration, serving=f"{first},{second}")
    other = jev.endpoints(context, gpus=third)
    # Seeds that end in 0 or 5 are held out to validate the sft, as in configs/e2e/tank_faults_nanojev.json:
    # here that is 105000's two rounds, and 105001's train.
    trainer = jev.nanojev_trainer(
        context, gpu=third, max_length=4096, deterministic=True, validation_groups=r"^tank:\d*[05]:"
    )
    editor = jev.direction_edit_trainer(context, gpu=third)
    harness = seed_harness(integration)
    base = context.component("model_source").materialize(work / "model")
    served = _client(context.component("endpoints"), base, harness)
    results: dict[str, Any] = {"checksum": base.checkpoint.checksum}
    clock = time.monotonic()

    def done(name: str, report: dict[str, Any], ok: bool) -> None:
        results[name] = {**report, "ok": ok, "seconds": round(time.monotonic() - clock)}
        print(f"{name}: {'pass' if ok else 'FAIL'} {json.dumps(report)}", flush=True)

    runs = _play(context, Release(harness, base))
    again = _play(context, Release(harness, base))
    report = replay(runs, again)
    done("replay", report, report.pop("ok"))

    traces = _traces(runs, base.checkpoint.checksum)
    twin = _client(other, base, harness)
    on_other = identity_report(traces, twin.answer([decide_request(t) for t in traces]), tolerance=GPU_TOLERANCE)
    done("gpus", on_other.to_json(), on_other.ok)
    other.close()  # frees the third GPU to train on

    states = check_raw_states(runs, TankRawStates(integration))
    agreement = states["teacher_agreement"]
    done(
        "raw_states",
        {**states["totals"], "teacher_agreement": agreement},
        agreement["compared"] == agreement["matched"],
    )

    batch = _teacher_batch(runs, harness)
    job = TrainJobSpec("sft", steps=1, contract="typed_decisions")
    trained, twice = (trainer.train(job, base, batch).snapshot for _ in range(2))
    target = teacher_target({run.name: run for run in runs})
    sft = _measure(
        probe(
            traces,
            WeightsVariant(
                "sft", _client(context.component("endpoints"), trained, harness), trained.checkpoint.checksum
            ),
            server=served,
            target=target,
        )
    )
    sums = {
        "base": base.checkpoint.checksum,
        "sft": trained.checkpoint.checksum,
        "sft_again": twice.checkpoint.checksum,
    }
    done(
        "sft",
        {**sft, "checksums": sums},
        sums["sft"] == sums["sft_again"] != sums["base"]
        and sft["mean_shift"] > 0
        and sft["agree_after"] > sft["agree_before"],
    )

    edit = TrainJobSpec("direction_edit", contract="typed_decisions", direction_edit=FIRE_EDIT)
    edited = editor.train(edit, base, batch).snapshot
    # Two serving GPUs hold one server each, and a third checkpoint stops the least recently used one: the base's.
    # Asking for the base again after the edit restarts it in place of the sft's.
    fire = _client(context.component("endpoints"), edited, harness)
    served = _client(context.component("endpoints"), base, harness)
    result = probe(
        traces, WeightsVariant("fire edit", fire, edited.checkpoint.checksum), server=served, target={"weapon": "fire"}
    )
    weapon = _measure(result, lambda row: row.question == "weapon")
    stopped = sum(row.top_before == "fire" != row.top_after for row in result.rows if row.question == "weapon")
    done("edit", {**weapon, "fired_then_held": stopped}, weapon["mean_shift"] > 0 and stopped == 0)

    (work / "strict.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    failed = [name for name, part in results.items() if isinstance(part, dict) and not part["ok"]]
    print("all checks pass" if not failed else f"FAILED: {failed}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
