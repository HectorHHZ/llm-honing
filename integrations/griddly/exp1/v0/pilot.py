"""Run the bounded Griddly Spiders Exp 1 pilot (#289, #180 step 8) one stage at a time on one GPU.

Each command is one stage and writes under ``--work``. At most one decision server runs at a time, and none while
a trainer holds the GPU: the NanoJev trainer refuses a GPU that any other process uses. So a gate is not played
with both sides served at once. Each side is evaluated on its own, on the same tasks, and the gate pairs the two
by task with Honing's ``WinLossSelector``. A candidate passes when it wins more tasks than it loses. Argmax play
on a seeded level makes the two evaluations a matched pair.

The scored run uses the same stages, one work directory per group and harness: ``plan --group`` first fixes the
group's seeds (see ``group_plan``), and every later stage reads them from the directory's ``plan.json``. A work
directory without one is the pilot's.

Commands, in the order the pilot uses them:

- ``plan`` (scored run only) writes the group's ``plan.json``: its seed ranges in every block and its suites.
- ``suites`` writes the suites, from the pilot seed block or from the group's plan (see ``USES`` and ``SUITES``).
- ``starts`` gives each start a directory whose ``checkpoint.json`` names it, so it is served, trained and
  edited exactly as a checkpoint a trainer wrote. The weights must match the manifest's ``weights_sha256``.
- ``teacher`` plays the rule teacher on the optimization tasks, the SFT and direction_edit data. No GPU.
- ``evaluate`` plays a start or a candidate on one split of a suite with one decision server.
- ``train`` runs SFT, GRPO or direction_edit from a start. GRPO serves the start for its rollouts first, then
  stops the server and trains.
- ``gate`` decides a candidate against its start from the two evaluations on the gate split.
- ``import-harness`` takes a harness method's result from the pipeline run that made it on the owner's machine,
  so its candidate is gated and reported here like every other.
- ``prune`` deletes a candidate's weights once its gate and reports no longer need them, keeping their hash.
- ``table`` gathers what the stages wrote into ``table.json`` and ``table.md``.

Nothing is overwritten. A stage that finds its output complete refuses to run again, and an incomplete earlier
attempt is kept beside the new one under a ``.failed-<time>`` name, so every attempt stays in the record.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from honing.backends.griddly.grader import GriddlyGrader  # noqa: E402
from honing.backends.griddly.harness import load_harness, seed_harness, write_harness  # noqa: E402
from honing.backends.griddly.runner import GriddlyEpisodeRunner, runtime_python  # noqa: E402
from honing.backends.griddly.scenarios import GriddlyScenario, GriddlySuite, load_suite  # noqa: E402
from honing.backends.griddly.source import adapter_sha256  # noqa: E402
from honing.core import (  # noqa: E402
    ContractError,
    DataContract,
    EvaluationResult,
    HarnessFile,
    HarnessSpec,
    PolicyRef,
    Task,
    TrainingBatch,
    TrainJobSpec,
    run_graded,
)
from honing.release import WinLossSelector  # noqa: E402

INTEGRATION = ROOT / "integrations/griddly"
PINS = ROOT / "integrations/ra2/pins.json"
#: The pinned NanoJev checkout, as the NanoJev factories name it.
NANOJEV_SOURCE = Path(os.environ.get("HONING_NANOJEV_SOURCE", str(ROOT / "integrations/ra2/deps/nanojev")))
MANIFEST = HERE / "comparison-manifest.json"
PROMPT = "Reach the gem while avoiding spiders, using the global object observation."
PILOT_BASE = 100_000
#: A use of a seed block: the block's base, its layouts, and its range of ``i`` in ``seed = base + 1000 * layout + i``.
Use = tuple[int, tuple[int, ...], range]
#: Each use of the pilot block. The ranges never meet, so no seed has two uses.
USES: dict[str, Use] = {
    "optimization": (PILOT_BASE, (0, 1, 2, 3), range(0, 25)),  # SFT, GRPO and direction_edit data; GEPA's minibatches
    "development": (PILOT_BASE, (2, 3), range(100, 110)),  # GEPA's own validation
    "gate": (PILOT_BASE, (2, 3), range(500, 525)),
    "diagnostic": (
        PILOT_BASE,
        (2, 3),
        range(600, 601),
    ),  # the one episode of each start System 2 diagnoses, per layout
    "report": (PILOT_BASE, (4,), range(0, 100)),
}
#: Each suite's splits and the use each split plays. Only optimization seeds reach a method: weights methods
#: train on the pilot suite's train split, and the harness methods develop on the development suite.
SUITES: dict[str, tuple[tuple[str, str], ...]] = {
    "pilot": (("train", "optimization"), ("val", "gate"), ("heldout", "report")),
    "development": (("train", "optimization"), ("val", "development")),
    "diagnostic": (("val", "diagnostic"),),
}
#: The bases of the scored run's seed blocks (comparison-manifest.json, ``seeds.blocks``).
BLOCKS = {"warmup": 60_000, "optimization": 70_000, "diagnostic": 76_000, "gate": 80_000, "report": 90_000}
GROUPS = 8  # independent groups of every scored start (#289, comment 7828876910)
#: A scored group's suites. Layouts 2 and 3 are both gated and reported on, and a suite's heldout layouts may be
#: in no other split, so the report and the layout 4 transfer column are suites of their own.
GROUP_SUITES: dict[str, tuple[tuple[str, str], ...]] = {
    "pilot": (("train", "optimization"), ("val", "gate")),  # the name the stages read; in a group, its main suite
    "development": (("train", "optimization"), ("val", "development")),
    "meta-harness": (("train", "search"), ("val", "development")),
    "diagnostic": (("val", "diagnostic"),),
    "report": (("heldout", "report"),),
    "transfer": (("heldout", "transfer"),),
}
#: SFT's own validation split: the optimization groups whose seed ends in 0 or 5, as C's recipe used.
VALIDATION_GROUPS = r"-s\d*[05]$"
ROLLOUT_ROUND = 8  # GRPO collects its rollouts eight tasks at a time, so its allowance can cut them short
STATUSES = ("won", "lost", "step_limit", "native_terminal")


# ---------------------------------------------------------------- shared helpers


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes((json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    temporary.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _fresh(directory: Path, done: str) -> Path:
    """``directory`` empty and ready, after keeping an incomplete earlier attempt; refuse a complete one."""
    if (directory / done).exists():
        raise SystemExit(f"{directory / done} exists: this stage is complete, and nothing is overwritten")
    if directory.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        directory.rename(directory.with_name(f"{directory.name}.failed-{stamp}"))
    directory.mkdir(parents=True)
    return directory


def _revision() -> dict[str, object]:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False).stdout

    dirty = sorted(line[3:] for line in git("status", "--porcelain", "--untracked-files=all").splitlines())
    digest = hashlib.sha256()
    for name in dirty:
        path = ROOT / name
        digest.update(name.encode("utf-8") + b"\0" + (path.read_bytes() if path.is_file() else b""))
    return {"commit": git("rev-parse", "HEAD").strip(), "dirty": dirty, "dirty_sha256": digest.hexdigest()}


def _suite_path(work: Path, name: str) -> Path:
    return work / "suites" / f"{name}.jsonl"


def _report_dir(work: Path) -> str:
    """The evaluation directory name of a report: a group's report suite, or the pilot's layout 4 heldout split."""
    return "report-heldout" if (work / "plan.json").exists() else "pilot-heldout"


def _tasks(suite: GriddlySuite, split: str) -> tuple[Task, ...]:
    return suite.tasks(split)  # type: ignore[arg-type]


def _interleaved(tasks: Sequence[Task]) -> list[Task]:
    """The tasks layout by layout in turn (the first of each layout, then the second...), so that a run of
    rollouts cut short by its allowance still covers every layout evenly."""
    by_layout: dict[str, list[Task]] = {}
    for task in tasks:
        by_layout.setdefault(re.search(r"-l(\d+)-", task.task_id).group(1), []).append(task)  # type: ignore[union-attr]
    columns = [by_layout[layout] for layout in sorted(by_layout, key=int)]
    return [column[i] for i in range(max(map(len, columns))) for column in columns if i < len(column)]


def _start_names() -> list[str]:
    return [start["id"] for start in _read_json(MANIFEST)["starts"] if start.get("status") != "pending"]


def _start_spec(work: Path, start: str | None) -> HarnessSpec:
    """The harness a start plays under: its own, copied in by ``starts``, or else the seed harness."""
    if start is not None and (work / "starts" / start / "harness").is_dir():
        return load_harness(work / "starts" / start / "harness")
    return seed_harness(INTEGRATION)


def _policy(checkpoint: Path) -> PolicyRef:
    from honing.backends.jev.nanojev_serving import TrainedNanoJevSource

    snapshot = TrainedNanoJevSource(checkpoint).materialize(checkpoint.parent)
    return PolicyRef(snapshot.checkpoint, snapshot.architecture, "master")


def _serving(args: argparse.Namespace, log_dir: Path) -> Any:
    from honing.backends.jev.nanojev_serving import NanoJevServing

    return NanoJevServing(
        pins_path=PINS,
        source_dir=NANOJEV_SOURCE,
        gpus=(args.gpu,),
        max_length=8192,
        inference=args.inference,
        log_dir=log_dir,
    )


def _runtime(args: argparse.Namespace) -> str:
    return args.griddly_python or runtime_python(INTEGRATION)


def _runner(args: argparse.Namespace, suite: GriddlySuite, endpoints: Any, runs: Path) -> GriddlyEpisodeRunner:
    return GriddlyEpisodeRunner(
        suite=suite,
        endpoints=endpoints,
        integration_dir=INTEGRATION,
        runs_dir=runs,
        concurrency=args.concurrency,
        command=[_runtime(args), str(INTEGRATION / "scripts/match.py")],
    )


def _grader(args: argparse.Namespace, suite: GriddlySuite) -> GriddlyGrader:
    return GriddlyGrader(
        suite=suite,
        integration_dir=INTEGRATION,
        command=[_runtime(args), str(INTEGRATION / "scripts/verify_replay.py")],
    )


def _wait_for_free_gpu(gpus: Sequence[str], seconds: float = 120.0) -> str:
    """The first of ``gpus`` with no compute process, waiting up to ``seconds`` for one: a stopped server can take
    a moment to leave its GPU, and on a shared machine another user's job can take a GPU between two stages."""
    uuids = {
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", gpu], text=True
        ).strip(): gpu
        for gpu in gpus
    }
    deadline = time.monotonic() + seconds
    while True:
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], text=True
        )
        busy = {row.split(",")[-1].strip() for row in apps.splitlines() if row.strip()}
        for uuid, gpu in uuids.items():
            if uuid not in busy:
                return gpu
        if time.monotonic() > deadline:
            raise SystemExit(f"GPUs {', '.join(gpus)} still have compute processes after {seconds:.0f} s")
        time.sleep(5)


# ---------------------------------------------------------------- suites and starts


def group_plan(group: str) -> dict[str, Use]:
    """The seeds of one group of the scored run: ``warmup`` for the warm-up group, or ``1`` to ``GROUPS``.

    A scored group takes its own range of ``i`` in every block, so no two groups share a seed. The warm-up group
    plays only on the warm-up block, layouts 0 to 3. ``search`` is the start of the optimization seeds on layouts 2
    and 3, the tasks whose trajectories Meta-Harness reads, as in the pilot.
    """
    if group == "warmup":
        base = BLOCKS["warmup"]
        return {
            "optimization": (base, (0, 1, 2, 3), range(0, 25)),
            "search": (base, (2, 3), range(0, 6)),
            "development": (base, (2, 3), range(100, 110)),
            "gate": (base, (2, 3), range(200, 225)),
            "report": (base, (2, 3), range(300, 325)),
            "diagnostic": (base, (2, 3), range(400, 401)),
        }
    if not group.isdigit() or not 1 <= int(group) <= GROUPS:
        raise SystemExit(f"a group is warmup or 1 to {GROUPS}, not {group!r}")
    k = int(group) - 1
    return {
        "optimization": (BLOCKS["optimization"], (0, 1, 2, 3), range(25 * k, 25 * k + 25)),
        "search": (BLOCKS["optimization"], (2, 3), range(25 * k, 25 * k + 6)),
        "development": (BLOCKS["optimization"], (2, 3), range(500 + 10 * k, 510 + 10 * k)),
        "diagnostic": (BLOCKS["diagnostic"], (2, 3), range(k, k + 1)),
        "gate": (BLOCKS["gate"], (2, 3), range(25 * k, 25 * k + 25)),
        "report": (BLOCKS["report"], (2, 3), range(25 * k, 25 * k + 25)),
        "transfer": (BLOCKS["report"], (4,), range(50 * k, 50 * k + 50)),
    }


def _seeds(use: Use) -> set[int]:
    base, layouts, numbers = use
    return {base + 1000 * layout + i for layout in layouts for i in numbers}


def check_plans() -> None:
    """Refuse a set of group plans in which two groups, or two uses other than ``search``, share a seed, or one
    reuses a pilot seed or a seed spent before Exp 1."""
    manifest = _read_json(MANIFEST)
    spent = {seed for low, high in manifest["seeds"]["used_before_exp1"] for seed in range(low, high + 1)}
    spent |= {seed for use in USES.values() for seed in _seeds(use)}
    owner: dict[int, str] = {}
    for group in ["warmup", *map(str, range(1, GROUPS + 1))]:
        for name, use in group_plan(group).items():
            if name == "search":  # a subset of the group's optimization seeds, by design
                if not _seeds(use) <= _seeds(group_plan(group)["optimization"]):
                    raise SystemExit(f"group {group}'s search seeds are not optimization seeds")
                continue
            if use[2].stop > 1000:  # i would run into the next layout's seeds
                raise SystemExit(f"group {group}'s {name} seeds leave their layout")
            for seed in _seeds(use):
                if seed in spent:
                    raise SystemExit(f"group {group}'s {name} seed {seed} was spent before")
                if seed in owner:
                    raise SystemExit(f"seed {seed} is both {owner[seed]} and group {group}'s {name}")
                owner[seed] = f"group {group}'s {name}"


def _plan(work: Path) -> tuple[dict[str, Use], dict[str, tuple[tuple[str, str], ...]]]:
    """The seed uses and suites of a work directory: its group's, from ``plan.json``, or else the pilot's."""
    path = work / "plan.json"
    if not path.exists():
        return USES, SUITES
    record = _read_json(path)
    uses = {name: (use["base"], tuple(use["layouts"]), range(*use["i"])) for name, use in record["uses"].items()}
    suites = {name: tuple((split, use) for split, use in pairs) for name, pairs in record["suites"].items()}
    return uses, suites


def plan(args: argparse.Namespace) -> None:
    """Fix the work directory's group: its seed ranges and the suites made from them."""
    check_plans()
    uses = group_plan(args.group)
    suites = {name: pairs for name, pairs in GROUP_SUITES.items() if all(use in uses for _, use in pairs)}
    record = {
        "group": args.group,
        "uses": {
            name: {"base": base, "layouts": list(layouts), "i": [numbers.start, numbers.stop]}
            for name, (base, layouts, numbers) in uses.items()
        },
        "suites": {name: [list(pair) for pair in pairs] for name, pairs in suites.items()},
    }
    path = args.work / "plan.json"
    if path.exists() and _read_json(path) != record:
        raise SystemExit(f"{path} already holds another plan")
    _write_json(path, record)
    print(json.dumps({"group": args.group, "suites": sorted(suites)}))


def suite_records(
    name: str, uses: Mapping[str, Use] = USES, suites: Mapping[str, tuple[tuple[str, str], ...]] = SUITES
) -> list[dict[str, object]]:
    """The records of suite ``name``, in a fixed order: by split, then layout, then seed."""
    records: list[dict[str, object]] = []
    for split, use in suites[name]:
        base, layouts, numbers = uses[use]
        for layout in layouts:
            for i in numbers:
                scenario = GriddlyScenario(seed=base + 1000 * layout + i, level_id=layout)
                records.append(
                    {
                        "task_id": f"spiders-{split}-l{layout}-s{scenario.seed}",
                        "split": split,
                        "prompt": PROMPT,
                        "griddly": scenario.record(),
                    }
                )
    return records


def suites(args: argparse.Namespace) -> None:
    """Write the work directory's suites, or check that the ones written before are still the same."""
    uses, named = _plan(args.work)
    for name in named:
        records = suite_records(name, uses, named)
        GriddlySuite(tuple(records))
        text = "".join(json.dumps(record) + "\n" for record in records).encode("utf-8")
        path = _suite_path(args.work, name)
        if path.exists() and path.read_bytes() != text:
            raise SystemExit(f"{path} differs from the suite the seed uses define")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text)  # the same bytes, so the same hash, on every system
        counts = Counter(str(record["split"]) for record in records)
        print(json.dumps({"suite": str(path), "sha256": _sha256(path), "tasks": dict(counts)}))


def starts(args: argparse.Namespace) -> None:
    """Link each start's checkpoint under ``work/starts/<id>`` beside a manifest that names the link."""
    expected = {
        start["id"]: start["weights_sha256"] for start in _read_json(MANIFEST)["starts"] if "weights_sha256" in start
    }
    for item in args.start:
        name, _, source = item.partition("=")
        if name not in expected:
            raise SystemExit(f"{name!r} is not a start in {MANIFEST.name}")
        record = _read_json(Path(source).expanduser())
        if record.get("kind") != "trained-nanojev":
            raise SystemExit(f"{source} is not a trained-nanojev manifest")
        real = Path(record["path"])
        weights = _sha256(real / "best.safetensors")
        if weights != record["weightsSha256"] or weights != expected[name]:
            raise SystemExit(f"{real} holds weights {weights[:12]}, not the {expected[name][:12]} start {name} names")
        directory = args.work / "starts" / name
        directory.mkdir(parents=True, exist_ok=True)
        link = directory / "checkpoint"
        if link.is_symlink() or link.exists():
            if link.resolve() != real.resolve():
                raise SystemExit(f"{link} already links another checkpoint")
        else:
            link.symlink_to(real, target_is_directory=True)
        _write_json(directory / "checkpoint.json", {**record, "path": str(link), "linkedFrom": str(Path(source))})
        entry = next(start for start in _read_json(MANIFEST)["starts"] if start["id"] == name)
        if "harness" in entry and entry["harness"] != "seed":
            # A harness start plays its own harness, a directory beside this script that the manifest names.
            spec = load_harness(MANIFEST.parent / entry["harness"])
            if spec.spec_id != entry["harness_spec_id"]:
                raise SystemExit(f"{entry['harness']} is {spec.spec_id}, not the {entry['harness_spec_id']} it names")
            copy = directory / "harness"
            if not copy.exists():
                write_harness(spec, copy)
            if load_harness(copy).spec_id != spec.spec_id:
                raise SystemExit(f"{copy} already holds another harness")
        print(
            json.dumps(
                {
                    "start": name,
                    "weights": weights,
                    "checkpoint": str(link),
                    "harness": _start_spec(args.work, name).spec_id,
                }
            )
        )


# ---------------------------------------------------------------- teacher runs


def teacher(args: argparse.Namespace) -> None:
    """Rule-teacher runs on every optimization task, under ``--start``'s harness (the seed harness by default)."""
    suite = load_suite(_suite_path(args.work, "pilot"))
    out = _fresh(args.work / "teacher", "teacher.json")
    spec = _start_spec(args.work, args.start)
    harness = out / "harness"
    write_harness(spec, harness)
    tasks = _tasks(suite, "train")
    started = time.monotonic()

    def play(task: Task) -> dict[str, object]:
        scenario = suite.scenario(task.task_id)
        run = out / "runs" / task.task_id
        command = [
            _runtime(args), str(INTEGRATION / "scripts/match.py"), "--policy", "teacher",
            "--seed", str(scenario.seed), "--level", str(scenario.level_id), "--max-steps", str(scenario.max_steps),
            "--harness-dir", str(harness), "--out", str(run),
        ]  # fmt: skip
        done = subprocess.run(command, capture_output=True, text=True, cwd=INTEGRATION, check=False)
        result = _read_json(run / "result.json") if (run / "result.json").exists() else {}
        return {"task_id": task.task_id, "exit": done.returncode, "status": result.get("status"), "run": str(run)}

    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(pool.map(play, tasks))
    failed = [row for row in rows if row["exit"] != 0]
    _write_json(
        out / ("teacher.json" if not failed else "teacher-incomplete.json"),
        {
            "runs": rows,
            "statuses": dict(Counter(str(row["status"]) for row in rows)),
            "start": args.start,
            "spec_id": spec.spec_id,
            "wall_seconds": time.monotonic() - started,
            "adapter_sha256": adapter_sha256(),
            "revision": _revision(),
        },
    )
    print(json.dumps({"teacher_runs": len(rows), "failed": len(failed)}))
    if failed:
        raise SystemExit(f"{len(failed)} teacher runs failed; see {out}")


NOISY = "noisy-teacher"


def _input_key(request: Mapping[str, Any]) -> str:
    """What a trained model reads of a request: its parts and questions, not its id."""
    return json.dumps([request["parts"], request["questions"]], sort_keys=True, separators=(",", ":"))


def _decision_rows(run: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]


def noisy_teacher(args: argparse.Namespace) -> None:
    """Rule-teacher episodes with random actions mixed in, on the optimization tasks of the given layouts: one
    episode per task and rate, every visited state labelled with the teacher's action (noisy_teacher.py)."""
    suite = load_suite(_suite_path(args.work, "pilot"))
    out = _fresh(args.work / NOISY, f"{NOISY}.json")
    spec = _start_spec(args.work, args.start)
    harness = out / "harness"
    write_harness(spec, harness)
    tasks = [task for task in _tasks(suite, "train") if suite.scenario(task.task_id).level_id in args.layouts]
    jobs = [(task, rate) for task in tasks for rate in args.rates]
    started = time.monotonic()

    def play(job: tuple[Task, float]) -> dict[str, Any]:
        task, rate = job
        scenario = suite.scenario(task.task_id)
        run = out / "runs" / f"{task.task_id}-e{rate}"
        command = [
            _runtime(args), str(Path(__file__).with_name("noisy_teacher.py")),
            "--seed", str(scenario.seed), "--level", str(scenario.level_id), "--max-steps", str(scenario.max_steps),
            "--eps", str(rate), "--harness-dir", str(harness), "--out", str(run),
        ]  # fmt: skip
        done = subprocess.run(command, capture_output=True, text=True, cwd=INTEGRATION, check=False)
        result = _read_json(run / "result.json") if (run / "result.json").exists() else {}
        return {"task_id": task.task_id, "eps": rate, "exit": done.returncode, "run": str(run), **result}

    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(pool.map(play, jobs))
    failed = [row for row in rows if row["exit"] != 0]
    # The trainer refuses one model input with two labels; the teacher should never give two, so check now.
    labels: dict[str, set[str]] = {}
    clean = [Path(str(row["run"])) for row in _read_json(args.work / "teacher" / "teacher.json")["runs"]]
    noisy = [Path(str(row["run"])) for row in rows if row["exit"] == 0]
    for run in clean + noisy:
        for row in _decision_rows(run):
            if not row["forced_action"]:
                labels.setdefault(_input_key(row["request"]), set()).add(row["chosen"]["action"])
    by_rate = {
        str(rate): {
            "episodes": sum(row["eps"] == rate for row in rows),
            "statuses": dict(Counter(str(row.get("status")) for row in rows if row["eps"] == rate)),
            "decisions": sum(int(row.get("decisions") or 0) for row in rows if row["eps"] == rate),
            "off_teacher_actions": sum(int(row.get("off_teacher_actions") or 0) for row in rows if row["eps"] == rate),
        }
        for rate in args.rates
    }
    _write_json(
        out / (f"{NOISY}.json" if not failed else f"{NOISY}-incomplete.json"),
        {
            "layouts": args.layouts,
            "rates": args.rates,
            "start": args.start,
            "spec_id": spec.spec_id,
            "runs": rows,
            "by_rate": by_rate,
            "distinct_inputs_with_clean_teacher": len(labels),
            "inputs_with_two_labels": sum(len(seen) > 1 for seen in labels.values()),
            "wall_seconds": time.monotonic() - started,
            "adapter_sha256": adapter_sha256(),
            "revision": _revision(),
        },
    )
    print(json.dumps({"episodes": len(rows), "failed": len(failed), "by_rate": by_rate}))
    if failed:
        raise SystemExit(f"{len(failed)} noisy teacher episodes failed; see {out}")


def _demonstrations(args: argparse.Namespace, suite: GriddlySuite) -> tuple[Any, dict[str, object]]:
    """The clean teacher runs, verified by replay; for SFT with ``--sft-data noisy`` also the noisy episodes.

    Every run must have been played under the start's harness, so that a label's input is what the start sees.
    A model input the teacher labels two ways is dropped: under a harness that hides part of the state (the
    harness start hides the spiders), two states the teacher tells apart can look the same, and nothing the model
    sees decides between the labels. Under the seed harness the teacher never does this.
    """
    from honing.backends.griddly.decisions import decision_samples
    from honing.backends.griddly.demonstrations import GriddlyDemonstrationProvider

    record = _read_json(args.work / "teacher" / "teacher.json")
    expected = _start_spec(args.work, args.start).spec_id
    # The first teacher record predates the field and was played under the seed harness.
    if record.get("spec_id", seed_harness(INTEGRATION).spec_id) != expected:
        raise SystemExit(f"the teacher runs used harness {record.get('spec_id')}, not {args.start}'s {expected}")
    provider = GriddlyDemonstrationProvider(
        [Path(str(row["run"])) for row in record["runs"]],
        suite=suite,
        integration_dir=INTEGRATION,
        command=[_runtime(args), str(INTEGRATION / "scripts/verify_replay.py")],
    )
    batch = provider.next_batch(DataContract("typed_decisions"))
    if batch is None:
        raise SystemExit("the teacher runs gave no decisions")
    extra: list[Any] = []
    if args.method == "sft" and args.sft_data == "noisy":
        noisy = _read_json(args.work / NOISY / f"{NOISY}.json")
        if noisy.get("spec_id", expected) != expected or any(row["spec_id"] != expected for row in noisy["runs"]):
            raise SystemExit(f"the noisy-teacher episodes were not all played under {args.start}'s {expected}")
        extra = [
            sample
            for row in noisy["runs"]
            for sample in decision_samples(
                _decision_rows(Path(str(row["run"]))), group=str(row["task_id"]), harness_id=str(row["spec_id"])
            )
        ]
    decisions = batch.decisions + tuple(extra)
    labels: dict[str, set[str]] = {}
    for sample in decisions:
        labels.setdefault(repr((sample.parts, sample.questions)), set()).add(dict(sample.chosen)["action"])
    kept = tuple(sample for sample in decisions if len(labels[repr((sample.parts, sample.questions))]) == 1)
    data: dict[str, object] = {
        "teacher_spec_id": expected,
        "clean_decisions": len(batch.decisions),
        "noisy_decisions": len(extra),
        "inputs_with_two_labels": sum(len(seen) > 1 for seen in labels.values()),
        "dropped_decisions": len(decisions) - len(kept),
    }
    return replace(batch, decisions=kept), data


# ---------------------------------------------------------------- evaluation


def _spec(harness: Path | None) -> HarnessSpec:
    return load_harness(harness) if harness is not None else seed_harness(INTEGRATION)


async def _play(
    runner: GriddlyEpisodeRunner, grader: GriddlyGrader, spec: HarnessSpec, tasks: Sequence[Task], policy: PolicyRef
) -> list[dict[str, object]]:
    async def one(task: Task) -> dict[str, object]:
        scenario = runner.suite.scenario(task.task_id)
        row: dict[str, object] = {"task_id": task.task_id, "level": scenario.level_id, "seed": scenario.seed}
        try:
            record = await run_graded(runner, grader, spec, task, policy)
        except Exception as error:  # an episode that fails is recorded, and the stage fails
            return {**row, "score": None, "status": "error", "error": f"{type(error).__name__}: {error}"}
        run = Path(record.outcome.workspace_location or "")
        result = _read_json(run / "result.json") if (run / "result.json").exists() else {}
        return {
            **row,
            "score": record.score,
            "status": result.get("status", "error"),
            "steps": result.get("steps"),
            "reward": result.get("reward"),
            "run": run.name,
        }

    return list(await asyncio.gather(*(one(task) for task in tasks)))


def summarize(rows: Iterable[dict[str, object]]) -> dict[str, object]:
    """Wins, and each ending by layout, of an evaluation's rows."""
    rows = list(rows)
    layouts: dict[str, dict[str, int]] = {}
    for row in rows:
        counts = layouts.setdefault(str(row["level"]), dict.fromkeys((*STATUSES, "error"), 0))
        counts[str(row["status"]) if row["status"] in counts else "error"] += 1
    return {
        "tasks": len(rows),
        "wins": sum(1 for row in rows if row["score"] == 1.0),
        "errors": sum(1 for row in rows if row["status"] == "error"),
        "by_layout": layouts,
    }


def evaluate(args: argparse.Namespace) -> None:
    """Play ``--checkpoint`` under ``--harness`` (the seed harness by default) on one split of a suite."""
    from honing.backends.jev.nanojev_serving import nanojev_endpoints

    suite_file = _suite_path(args.work, args.suite)
    suite = load_suite(suite_file)
    tasks = _tasks(suite, args.split)
    if args.limit:
        tasks = tasks[: args.limit]
    out = _fresh(args.work / "evals" / args.label / f"{args.suite}-{args.split}", "evaluation.json")
    policy = _policy(args.checkpoint)
    spec = _spec(args.harness)
    started, clock = _now(), time.monotonic()
    with nanojev_endpoints(_serving(args, out / "serving")) as endpoints:
        rows = asyncio.run(
            _play(_runner(args, suite, endpoints, out / "runs"), _grader(args, suite), spec, tasks, policy)
        )
    gpu_seconds = time.monotonic() - clock
    with (out / "results.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    summary = summarize(rows)
    record = {
        "label": args.label,
        "suite": {"name": args.suite, "path": str(suite_file), "sha256": _sha256(suite_file), "split": args.split},
        "checkpoint": str(args.checkpoint),
        "weights_sha256": policy.checkpoint.checksum,
        "harness_id": spec.spec_id,
        "harness": str(args.harness) if args.harness else "seed",
        "adapter_sha256": adapter_sha256(),
        "gpu": args.gpu,
        "gpu_seconds": gpu_seconds,
        "concurrency": args.concurrency,
        "inference": args.inference,
        "limit": args.limit,
        "started": started,
        "finished": _now(),
        "revision": _revision(),
        **summary,
    }
    _write_json(out / ("evaluation.json" if not summary["errors"] else "evaluation-incomplete.json"), record)
    print(json.dumps({key: record[key] for key in ("label", "tasks", "wins", "errors", "gpu_seconds", "by_layout")}))
    if summary["errors"]:
        taken = [
            log.name
            for log in sorted((out / "serving").glob("*.log"))
            if "already has a compute process" in log.read_text(encoding="utf-8", errors="replace")
        ]
        if taken:  # another user's job took the GPU before the decision server locked it: run-pilot.sh retries
            raise SystemExit(f"GPU {args.gpu} already has a compute process (see {', '.join(taken)})")
        raise SystemExit(f"{summary['errors']} episodes failed; see {out / 'results.jsonl'}")


# ---------------------------------------------------------------- training


def _trainer_settings(args: argparse.Namespace, work_dir: Path) -> dict[str, object]:
    return {
        "pins_path": PINS,
        "source_dir": NANOJEV_SOURCE,
        "work_dir": work_dir,
        "gpu": args.gpu,
        "max_length": 2048,
    }


def train(args: argparse.Namespace) -> None:
    """One candidate from ``--start`` by ``--method``; a method that fails keeps its error and its cost."""
    from honing.backends.jev.direction_edit import DirectionEditSettings, NanoJevDirectionEditTrainer
    from honing.backends.jev.nanojev_serving import TrainedNanoJevSource, nanojev_endpoints
    from honing.backends.jev.nanojev_trainer import NanoJevTrainer, NanoJevTrainerSettings

    cell = _fresh(args.work / "cells" / args.start / args.method, "cell.json")
    suite = load_suite(_suite_path(args.work, "pilot"))
    checkpoint = args.work / "starts" / args.start / "checkpoint"
    base = TrainedNanoJevSource(checkpoint).materialize(cell)
    record: dict[str, object] = {
        "start": args.start,
        "method": args.method,
        "inference": args.inference,
        "base_weights_sha256": base.checkpoint.checksum,
        "started": _now(),
        "revision": _revision(),
    }
    clock = time.monotonic()
    try:
        if args.method == "grpo":
            spec = _start_spec(args.work, args.start)
            record["harness_id"] = spec.spec_id
            tasks = _tasks(suite, "train")
            from honing.backends.griddly.rollouts import GriddlyRolloutProvider

            # Rollouts take at most half the allowance, a round of tasks at a time; training gets the rest.
            share = None if args.max_gpu_seconds is None else args.max_gpu_seconds / 2
            rollout_clock = time.monotonic()
            rounds: list[TrainingBatch] = []
            played = 0
            with nanojev_endpoints(_serving(args, cell / "serving")) as endpoints:
                provider = GriddlyRolloutProvider(
                    _runner(args, suite, endpoints, cell / "rollouts"), _grader(args, suite), args.grpo_reward
                )
                order = _interleaved(tasks)
                for first in range(0, len(order), ROLLOUT_ROUND):
                    if rounds and share is not None and time.monotonic() - rollout_clock >= share:
                        break
                    chunk = order[first : first + ROLLOUT_ROUND]
                    rounds.append(provider.collect(chunk, _policy(checkpoint), spec, None, args.samples_per_task))
                    played += len(chunk)
            collected = tuple(d for one in rounds for d in one.decisions)
            rollout_seconds = time.monotonic() - rollout_clock
            # A task whose rollouts all ended the same way gives GRPO nothing to learn from, so its group is
            # skipped; the rounds go on drawing new tasks until the rollouts' share of the allowance is spent.
            returns: dict[str, set[float]] = {}
            for decision in collected:
                returns.setdefault(str(decision.group), set()).add(float(decision.reward or 0.0))
            differing = {group for group, values in returns.items() if len(values) > 1}
            kept = tuple(d for d in collected if str(d.group) in differing)
            rewards = Counter(str(decision.reward) for decision in collected)
            record["rollouts"] = {
                "reward": args.grpo_reward,
                "tasks": played,
                "of_tasks": len(tasks),
                "samples_per_task": args.samples_per_task,
                "episodes": played * args.samples_per_task,
                "decisions": len(collected),
                "decision_rewards": dict(rewards),
                "groups": len(returns),
                "groups_with_differing_returns": len(differing),
                "decisions_kept": len(kept),
                "gpu_seconds": rollout_seconds,
            }
            if not differing:
                raise ContractError(f"no group's {args.samples_per_task} rollouts ended differently in {played} tasks")
            batch = replace(rounds[0], decisions=kept)  # an empty batch is refused, so only after the check
            if args.max_gpu_seconds is not None:
                args.train_seconds = max(args.max_gpu_seconds - rollout_seconds, 0.0)
            # Training locks a GPU of its own; on a shared machine the rollout GPU may be taken meanwhile.
            args.gpu = _wait_for_free_gpu([args.gpu, *args.train_gpu], seconds=3600.0)
            record["train_gpu"] = args.gpu
        else:
            batch, record["data"] = _demonstrations(args, suite)
            if args.method == "sft":
                record["sft_data"] = args.sft_data
            # Checking the demonstrations takes the CPU about 25 minutes before the trainer locks a GPU; on a busy
            # machine the GPU picked at the start is often taken by then, so pick again just before training.
            args.gpu = _wait_for_free_gpu([args.gpu, *args.train_gpu], seconds=3600.0)
            record["train_gpu"] = args.gpu
        record["batch"] = {"batch_id": batch.batch_id, "decisions": len(batch.decisions)}
        if args.method == "direction_edit":
            editor = NanoJevDirectionEditTrainer(
                DirectionEditSettings(
                    **_trainer_settings(args, cell / "edit"),  # type: ignore[arg-type]
                    target="label",
                    strength=args.strength,
                )
            )
            result = editor.train(TrainJobSpec("direction_edit", steps=1, contract="typed_decisions"), base, batch)
        else:
            trainer = NanoJevTrainer(
                NanoJevTrainerSettings(
                    **_trainer_settings(args, cell / "train"),  # type: ignore[arg-type]
                    validation_groups=VALIDATION_GROUPS,
                    max_gpu_seconds=args.train_seconds,
                    sft_patience=args.patience if args.method == "sft" else None,
                )
            )
            record["allowance"] = {
                "max_gpu_seconds": args.max_gpu_seconds,
                "train_seconds": args.train_seconds,
                **({"patience": args.patience} if args.method == "sft" else {}),
            }
            job = TrainJobSpec(args.method, steps=args.epochs, contract="typed_decisions")
            result = trainer.train(job, base, batch)
        location = Path(result.snapshot.checkpoint.location)
        record.update(
            status="candidate",
            checkpoint=str(location),
            weights_sha256=result.snapshot.checkpoint.checksum,
            train={"gpu_seconds": result.gpu_seconds, "metrics": dict(result.metrics), "job": asdict(job_of(args))},
        )
    except Exception as error:  # a failed method stays in the table with its cost
        if "already has a compute process" in str(error):
            # Another user's job took the GPU before this run locked it: not the method's failure. Exit without a
            # cell.json, so run-pilot.sh retries on another GPU and the retry keeps this directory as .failed-<time>.
            raise SystemExit(f"{args.start}-{args.method}: {error}") from error
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
    if args.method in ("sft", "grpo") and args.max_gpu_seconds is not None:
        # What the method spent of its allowance, and what it left: SFT stops early on its patience, and GRPO stops
        # after its rollouts when no group's returns differ (#289, comment 7812990901).
        parts: list[dict[str, Any]] = [record.get(key) or {} for key in ("rollouts", "train")]  # type: ignore[misc]
        used = sum(float(part.get("gpu_seconds") or 0.0) for part in parts)
        allowance: dict[str, Any] = record.setdefault(  # type: ignore[assignment]
            "allowance", {"max_gpu_seconds": args.max_gpu_seconds}
        )
        allowance.update(used_gpu_seconds=used, unused_gpu_seconds=max(args.max_gpu_seconds - used, 0.0))
    record.update(wall_seconds=time.monotonic() - clock, finished=_now())
    _write_json(cell / "cell.json", record)
    print(json.dumps({key: record.get(key) for key in ("start", "method", "status", "weights_sha256", "error")}))


def job_of(args: argparse.Namespace) -> TrainJobSpec:
    """The job ``train`` runs, for the record."""
    if args.method == "direction_edit":
        return TrainJobSpec("direction_edit", steps=1, contract="typed_decisions")
    return TrainJobSpec(args.method, steps=args.epochs, contract="typed_decisions")


# ---------------------------------------------------------------- gate and table


def _evaluation(work: Path, label: str, suite: str, split: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    directory = work / "evals" / label / f"{suite}-{split}"
    if not (directory / "evaluation.json").exists():
        raise SystemExit(f"{label} has no complete {suite} {split} evaluation")
    rows = [json.loads(line) for line in (directory / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    return _read_json(directory / "evaluation.json"), rows


def decide(start_rows: Sequence[dict[str, Any]], candidate_rows: Sequence[dict[str, Any]]) -> dict[str, object]:
    """The gate verdict from two evaluations of the same tasks, paired by task."""
    incumbent = {row["task_id"]: float(row["score"]) for row in start_rows}
    candidate = {row["task_id"]: float(row["score"]) for row in candidate_rows}
    if set(incumbent) != set(candidate):
        raise ContractError("the two evaluations played different tasks")
    task_ids = tuple(sorted(incumbent))
    evaluation = EvaluationResult(
        task_ids=task_ids,
        candidate_scores=tuple(candidate[task] for task in task_ids),
        incumbent_scores=tuple(incumbent[task] for task in task_ids),
        evaluated_variant="master",
    )
    decision = WinLossSelector().decide(None, evaluation)  # type: ignore[arg-type]
    return {
        "outcome": decision.outcome,
        "reason": decision.reason,
        "metrics": dict(decision.metrics),
        "candidate_wins": sum(evaluation.candidate_scores),
        "start_wins": sum(evaluation.incumbent_scores),
        "tasks": len(task_ids),
    }


def gate(args: argparse.Namespace) -> None:
    start, start_rows = _evaluation(args.work, args.start, "pilot", "val")
    candidate, candidate_rows = _evaluation(args.work, args.candidate, "pilot", "val")
    if start["suite"]["sha256"] != candidate["suite"]["sha256"]:
        raise SystemExit("the two evaluations used different suites")
    verdict = {
        "start": args.start,
        "candidate": args.candidate,
        "start_weights_sha256": start["weights_sha256"],
        "candidate_weights_sha256": candidate["weights_sha256"],
        "candidate_harness_id": candidate["harness_id"],
        **decide(start_rows, candidate_rows),
    }
    _write_json(args.work / "gates" / f"{args.candidate}.json", verdict)
    print(json.dumps(verdict))


def _attempt(run: Path) -> dict[str, object]:
    """One pipeline run of a harness cell: its moves and what they cost.

    A run stopped before it wrote ``summary.json`` is read from the chain records it did write; each holds the
    cost of one finished move, so a move cut off midway is missing from the cost.
    """
    from honing.core import MoveCost

    if (run / "summary.json").exists():
        summary = _read_json(run / "summary.json")
        moves = [{"result": step.get("result"), "reason": step.get("reason")} for step in summary["steps"]]
        return {"run": str(run), "steps": moves, "cost": summary["cost_total"], "finished": True}
    steps: list[dict[str, object]] = []
    total = MoveCost()
    for line in (run / "releases" / "commits.jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("cost") is None:
            continue
        steps.append({"result": entry.get("op"), "reason": entry.get("reason")})
        total = total.plus(MoveCost.from_record(entry["cost"]))
    return {"run": str(run), "steps": steps, "cost": total.to_record(), "finished": False}


def _first_and_head(record_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Release 0's candidate and the head's, from a pipeline run's commit record."""
    from honing.release.chain import read_record

    published: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    head: str | None = None
    for line in read_record(record_path):
        if line.get("op") == "publish":
            release_id = str(line["release_id"])
            published[release_id] = cast(dict[str, Any], line["candidate"])
            order.append(release_id)
            head = release_id
        elif line.get("op") == "rollback":
            head = str(line["to"])
    if head is None:
        raise SystemExit(f"{record_path} publishes no release")
    return published[order[0]], published[head]


def _harness_from_record(record: Mapping[str, Any]) -> HarnessSpec:
    """The harness a commit record holds, as ``dataclasses.asdict`` wrote it."""
    files = tuple(
        (str(path), HarnessFile(kind=file["kind"], content=file["content"])) for path, file in record["files"]
    )
    return HarnessSpec(agent=str(record["agent"]), files=files)


def _proposer_sessions(run: Path) -> list[dict[str, object]]:
    """Each Claude Code proposer session a run logged (Meta-Harness), with the CLI's own cost and token counts.

    Honing does not meter these sessions, so this is the only record of their spend. ``total_cost_usd`` is the
    CLI's estimate at API list prices, whatever the login is billed.
    """
    sessions: list[dict[str, object]] = []
    for log in sorted((run / "proposer-logs").glob("session-*.jsonl")):
        result: dict[str, Any] = {}
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "result":
                result = event
        usage = result.get("usage") or {}
        sessions.append(
            {
                "log": log.name,
                "usd_estimate": float(result.get("total_cost_usd") or 0.0),
                "input_tokens": int(usage.get("input_tokens") or 0)
                + int(usage.get("cache_creation_input_tokens") or 0)
                + int(usage.get("cache_read_input_tokens") or 0),
                "output_tokens": int(usage.get("output_tokens") or 0),
                "turns": result.get("num_turns"),
                "seconds": (result.get("duration_ms") or 0) / 1000,
                "finished": bool(result) and not result.get("is_error", False),
            }
        )
    return sessions


def import_harness(args: argparse.Namespace) -> None:
    """A harness method's result, from the pipeline run that made it, as a cell beside the weights methods.

    The run's head release holds the harness the method ended with. A head with the harness the run started from
    (release 0's, which must be the start's own) means that no candidate passed the method's own gate, so the
    start stays in place. The cell keeps the run's whole cost.
    """
    summary = _read_json(args.run / "summary.json")
    first, head = _first_and_head(args.run / "releases" / "commits.jsonl")
    start_weights = _read_json(args.work / "starts" / args.start / "checkpoint.json")["weightsSha256"]
    for release in (first, head):
        if release["master"]["checkpoint"]["checksum"] != start_weights:
            raise SystemExit(f"{args.run} did not run from start {args.start}")
    seed, ended = _harness_from_record(first["harness"]), _harness_from_record(head["harness"])
    if seed.spec_id != _start_spec(args.work, args.start).spec_id:
        raise SystemExit(f"{args.run} started from harness {seed.spec_id}, not start {args.start}'s")
    cell = _fresh(args.work / "cells" / args.start / args.method, "cell.json")
    shutil.copy2(args.run / "summary.json", cell / "summary.json")
    from honing.core import MoveCost

    attempts = [_attempt(run) for run in [*args.earlier_run, args.run]]
    for number, run in enumerate([*args.earlier_run, args.run], start=1):
        shutil.copy2(run / "releases" / "commits.jsonl", cell / f"commits-{number}.jsonl")
    spent = MoveCost()
    for attempt in attempts:
        spent = spent.plus(MoveCost.from_record(cast(Mapping[str, object], attempt["cost"])))
    proposer = [session for run in [*args.earlier_run, args.run] for session in _proposer_sessions(run)]
    proposer_usd = sum(float(cast(float, session["usd_estimate"])) for session in proposer)
    record: dict[str, object] = {
        "start": args.start,
        "method": args.method,
        "run": str(args.run),
        "steps": [step.get("result") for step in summary.get("steps", [])],
        "failures": summary.get("failures", []),
        "cost": spent.to_record(),
        "attempts": attempts,
        # GEPA's reflection calls are metered in the moves' cost; Meta-Harness's proposer sessions are not.
        "llm_usd": (spent.api_usd or 0.0) + proposer_usd,
        "llm_usd_is_estimate": True,
        "proposer_sessions": proposer,
        "seed_harness_id": seed.spec_id,
        "harness_id": ended.spec_id,
        "imported": _now(),
    }
    if ended.spec_id == seed.spec_id:
        record["status"] = "no_candidate"
    else:
        write_harness(ended, cell / "harness")
        record.update(status="candidate", harness=str(cell / "harness"))
    _write_json(cell / "cell.json", record)
    print(json.dumps({key: record[key] for key in ("start", "method", "status", "harness_id", "llm_usd")}))


def _optional(path: Path) -> Any:
    return _read_json(path) if path.exists() else None


def _report_tasks(work: Path, label: str, directory: str | None = None) -> list[str]:
    results = work / "evals" / label / (directory or _report_dir(work)) / "results.jsonl"
    return sorted(json.loads(line)["task_id"] for line in results.read_text(encoding="utf-8").splitlines())


def prune(args: argparse.Namespace) -> None:
    """Delete a weights candidate's weights once nothing left in the run plays them, keeping their hash.

    A candidate the gate rejected is never played again. One it selected is played on the report seeds and, in a
    scored group, on the transfer seeds; after both, it is done. The server's disk holds a few candidates at a time,
    not a whole group's, so the queue prunes each as soon as it may. The cell records what it deleted.
    """
    label = f"{args.start}-{args.method}"
    cell_path = args.work / "cells" / args.start / args.method / "cell.json"
    cell = _read_json(cell_path)
    if cell.get("pruned"):
        print(json.dumps({"cell": label, "pruned": "already"}))
        return
    if not cell.get("checkpoint"):
        raise SystemExit(f"{label} has no weights to prune")
    verdict = _optional(args.work / "gates" / f"{label}.json")
    if verdict is None:
        raise SystemExit(f"{label} has not been gated")
    if verdict["outcome"] == "select":
        needed = [_report_dir(args.work)]
        if _suite_path(args.work, "transfer").exists():
            needed.append("transfer-heldout")
        for directory in needed:
            if not (args.work / "evals" / label / directory / "evaluation.json").exists():
                raise SystemExit(f"{label} passed its gate and still needs its {directory} evaluation")
    cell_dir = cell_path.parent
    deleted = []
    for weights in sorted(cell_dir.rglob("*.safetensors")):
        if weights.is_symlink():
            continue
        deleted.append(
            {"path": str(weights.relative_to(cell_dir)), "bytes": weights.stat().st_size, "sha256": _sha256(weights)}
        )
    if not any(item["sha256"] == cell["weights_sha256"] for item in deleted):
        raise SystemExit(f"{label}'s weights {cell['weights_sha256'][:12]} are not under {cell_dir}")
    cell["pruned"] = {"at": _now(), "gate": verdict["outcome"], "files": deleted}
    _write_json(cell_path, cell)  # the record first, so a stop midway leaves it saying what was meant to go
    for item in deleted:
        (cell_dir / str(item["path"])).unlink()
    print(json.dumps({"cell": label, "pruned": len(deleted), "bytes": sum(int(item["bytes"]) for item in deleted)}))


def table(args: argparse.Namespace) -> None:
    """Every start and method the stages reached, with what each cost and gained."""
    work = args.work
    rows: list[dict[str, Any]] = []
    for start in _start_names():
        baseline = _optional(work / "evals" / start / _report_dir(work) / "evaluation.json")
        transfer_base = _optional(work / "evals" / start / "transfer-heldout" / "evaluation.json")
        gate_base = _optional(work / "evals" / start / "pilot-val" / "evaluation.json")
        methods = (
            # A kept earlier attempt (``sft.failed-<time>``, ``sft.first-recipe``) is not a method of its own.
            sorted(path.name for path in (work / "cells" / start).glob("*") if path.is_dir() and "." not in path.name)
            if (work / "cells" / start).exists()
            else []
        )
        for method in ["keep_current", *methods]:
            label = f"{start}-{method}"
            cell = _optional(work / "cells" / start / method / "cell.json") if method != "keep_current" else None
            verdict = _optional(work / "gates" / f"{label}.json")
            report = _optional(work / "evals" / label / _report_dir(work) / "evaluation.json")
            transfer = _optional(work / "evals" / label / "transfer-heldout" / "evaluation.json")
            gate_eval = _optional(work / "evals" / label / "pilot-val" / "evaluation.json")
            passed = verdict is not None and verdict["outcome"] == "select"
            gain = None
            no_candidate = cell is not None and cell.get("status") in ("failed", "no_candidate")
            if method == "keep_current" or no_candidate or (verdict is not None and not passed):
                gain = 0.0  # the start stays in place
            elif passed and report is not None and baseline is not None:
                played = _report_tasks(work, label), _report_tasks(work, start)
                if played[0] != played[1]:
                    raise SystemExit(f"{label} and {start} were reported on different tasks")
                gain = (report["wins"] - baseline["wins"]) / baseline["tasks"]
            transfer_gain = None  # layout 4, beside the gain and never in it
            if method == "keep_current" or gain == 0.0:
                transfer_gain = 0.0 if transfer_base is not None else None
            elif passed and transfer is not None and transfer_base is not None:
                played = _report_tasks(work, label, "transfer-heldout"), _report_tasks(work, start, "transfer-heldout")
                if played[0] != played[1]:
                    raise SystemExit(f"{label} and {start} played different transfer tasks")
                transfer_gain = (transfer["wins"] - transfer_base["wins"]) / transfer_base["tasks"]
            rows.append(
                {
                    "start": start,
                    "method": method,
                    "status": "kept" if method == "keep_current" else (cell or {}).get("status", "missing"),
                    "error": (cell or {}).get("error"),
                    "gate": (
                        None
                        if verdict is None
                        else {k: verdict[k] for k in ("outcome", "reason", "candidate_wins", "start_wins", "tasks")}
                    ),
                    "report_wins": None if report is None else report["wins"],
                    "baseline_report_wins": None if baseline is None else baseline["wins"],
                    "baseline_gate_wins": None if gate_base is None else gate_base["wins"],
                    "gain": gain,
                    "transfer_wins": None if transfer is None else transfer["wins"],
                    "baseline_transfer_wins": None if transfer_base is None else transfer_base["wins"],
                    "transfer_gain": transfer_gain,
                    "cost": {
                        "train_gpu_seconds": ((cell or {}).get("train") or {}).get("gpu_seconds"),
                        "rollout_gpu_seconds": ((cell or {}).get("rollouts") or {}).get("gpu_seconds"),
                        "harness_method_gpu_seconds": ((cell or {}).get("cost") or {}).get("gpu_seconds"),
                        "gate_gpu_seconds": None if gate_eval is None else gate_eval["gpu_seconds"],
                        "llm_usd": (cell or {}).get("llm_usd"),
                    },
                }
            )
    group = (_optional(work / "plan.json") or {}).get("group")
    _write_json(work / "table.json", {"generated": _now(), "group": group, "rows": rows})
    lines = [
        "| Start | Method | Status | Gate (candidate / start wins) | Report wins (start) | Gain | Transfer gain |",
        "| --- | --- | --- | --- | --- | ---: | ---: |",
    ]
    for row in rows:
        verdict, gate_text = row["gate"], ""
        if verdict is not None:
            wins = f"{verdict['candidate_wins']:g} / {verdict['start_wins']:g} of {verdict['tasks']}"
            gate_text = f"{verdict['outcome']} ({wins})"
        report_text = "" if row["report_wins"] is None else f"{row['report_wins']} ({row['baseline_report_wins']})"
        gain_text = "" if row["gain"] is None else f"{row['gain']:+.2f}"
        transfer_text = "" if row["transfer_gain"] is None else f"{row['transfer_gain']:+.2f}"
        lines.append(
            f"| {row['start']} | {row['method']} | {row['status']} | {gate_text} | {report_text} | {gain_text}"
            f" | {transfer_text} |"
        )
    (work / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- entry point


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work", type=Path, required=True, help="the pilot's directory")
    commands = parser.add_subparsers(dest="command", required=True)

    planned = commands.add_parser("plan")
    planned.add_argument("--group", required=True, help=f"warmup, or a scored group from 1 to {GROUPS}")
    commands.add_parser("suites")
    linked = commands.add_parser("starts")
    linked.add_argument("--start", action="append", required=True, help="<id>=<trained-nanojev manifest>")

    def gpu_options(command: argparse.ArgumentParser) -> None:
        command.add_argument("--gpu", required=True, help="the one GPU this stage may use")
        command.add_argument(
            "--train-gpu",
            action="append",
            default=[],
            help="train: another GPU its training may take once its data is ready (grpo: its rollouts), if --gpu is "
            "taken by then",
        )
        command.add_argument("--concurrency", type=int, default=4)
        command.add_argument("--griddly-python", help="the native Griddly interpreter (default: the integration's)")
        command.add_argument(
            "--inference",
            choices=("reference", "tree"),
            default="reference",
            help="the decision server's NanoJev inference; tree answers concurrent requests in one forward",
        )

    taught = commands.add_parser("teacher")
    taught.add_argument("--concurrency", type=int, default=8)
    taught.add_argument("--griddly-python")
    taught.add_argument("--start", help="play under this start's harness (default: the seed harness)")
    noisy = commands.add_parser(NOISY)
    noisy.add_argument("--layouts", type=int, nargs="+", default=[2, 3])
    noisy.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5])
    noisy.add_argument("--concurrency", type=int, default=8)
    noisy.add_argument("--griddly-python")
    noisy.add_argument("--start", help="play under this start's harness (default: the seed harness)")
    played = commands.add_parser("evaluate")
    gpu_options(played)
    played.add_argument("--label", required=True)
    played.add_argument("--checkpoint", type=Path, required=True)
    played.add_argument("--harness", type=Path)
    played.add_argument("--suite", choices=tuple(dict.fromkeys([*SUITES, *GROUP_SUITES])), default="pilot")
    played.add_argument("--split", choices=("train", "val", "heldout"), required=True)
    played.add_argument("--limit", type=int)
    trained = commands.add_parser("train")
    gpu_options(trained)
    trained.add_argument("--start", required=True)
    trained.add_argument("--method", choices=("sft", "grpo", "direction_edit"), required=True)
    trained.add_argument(
        "--epochs",
        type=int,
        help="the most passes over the data; by default 20 for sft, which keeps its best validation, and 2 for grpo",
    )
    trained.add_argument(
        "--max-gpu-seconds",
        type=float,
        help="sft and grpo: the method's GPU allowance, by default 4 hours for both (the pilot's grpo had 1); "
        "grpo's rollouts take at most half, and training stops at it",
    )
    trained.add_argument(
        "--patience",
        type=int,
        default=2,
        help="sft: stop after this many epochs in a row without a new best validation loss",
    )
    trained.add_argument(
        "--samples-per-task", type=int, default=8, help="grpo: the rollouts of each task, one group (4 in the pilot)"
    )
    trained.add_argument(
        "--sft-data",
        choices=("noisy", "clean"),
        default="noisy",
        help="sft: the clean teacher runs plus the noisy-teacher episodes, as C was trained, or the clean runs alone",
    )
    trained.add_argument(
        "--grpo-reward",
        choices=("native", "grade"),
        default="native",
        help="grpo: each episode's native Spiders return (agreed on #289 before any GRPO run), or the grade",
    )
    trained.add_argument("--strength", type=float, default=1.0)
    gated = commands.add_parser("gate")
    gated.add_argument("--start", required=True)
    gated.add_argument("--candidate", required=True)
    imported = commands.add_parser("import-harness")
    imported.add_argument("--start", required=True)
    imported.add_argument("--method", choices=("gepa", "meta_harness"), required=True)
    imported.add_argument("--run", type=Path, required=True, help="the pipeline run's work directory")
    imported.add_argument(
        "--earlier-run", type=Path, action="append", default=[], help="an earlier attempt of the same cell, kept"
    )
    pruned = commands.add_parser("prune")
    pruned.add_argument("--start", required=True)
    pruned.add_argument("--method", choices=("sft", "grpo", "direction_edit"), required=True)
    commands.add_parser("table")

    args = parser.parse_args(argv)
    args.work = args.work.expanduser().resolve()
    if args.command in ("train", "gate", "import-harness", "prune") and args.start not in _start_names():
        raise SystemExit(f"{args.start!r} is not a start in {MANIFEST.name}")
    if args.command == "train":
        args.epochs = args.epochs or (20 if args.method == "sft" else 2)
        if args.max_gpu_seconds is None:  # every method gets the same allowance from a start (#180; #289, 7812990901)
            args.max_gpu_seconds = 14400.0
        args.train_seconds = args.max_gpu_seconds  # grpo's rollouts take their share of it first
    {
        "suites": suites,
        "starts": starts,
        "teacher": teacher,
        NOISY: noisy_teacher,
        "evaluate": evaluate,
        "train": train,
        "gate": gate,
        "import-harness": import_harness,
        "plan": plan,
        "prune": prune,
        "table": table,
    }[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
