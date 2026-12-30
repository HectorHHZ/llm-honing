"""Probe a decision model on logged tank decisions: ask again with the text edited or under other weights.

    python scripts/system2/probe.py RUN... --server URL [--policy-checksum SHA]

With no variant it runs the identity probe: every logged request asked again
unchanged, which must reproduce the logged probabilities. A variant is one of:

    --strip TEXT ...                   remove TEXT from every rendered state
    --replace OLD NEW ...              replace OLD with NEW in every rendered state
    --in-questions                     apply --strip and --replace to the question and option text too
    --weights-server URL --weights-checksum SHA
                                       answer the logged requests with other weights
    --harness DIR                      render every decision again from its raw state under
                                       the harness in DIR (index.json and its files)

RUN is a tank run directory written by ``integrations/tank-war/scripts/match.mjs``.
``--policy-checksum`` names the weights that played the runs, which the
server's ``weightsSha256`` must match. ``--question`` keeps only the decisions
that ask that question. ``--target QUESTION=OPTION`` probes that option, and
``--target teacher`` the planner teacher's label of each decision. Without it
the target is the teacher's label when every run is labelled (``labels.jsonl``),
and otherwise each question's most probable logged option.

Prints one JSON summary. ``--rows FILE`` also writes every probed question as a
JSON line. Exits 1 when a check fails: a server holding other weights than it
should, or an identity probe that does not reproduce the logged probabilities.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from honing.backends.tank.harness import read_harness
from honing.backends.tank.raw_states import LABELS_FILE, TankRawStates, TankRenderer, teacher_target
from honing.backends.tank.traces import load_run
from honing.core import ContractError, DecisionTrace
from honing.harness.probe import (
    DEFAULT_TIE,
    DEFAULT_TOLERANCE,
    IDENTITY,
    DecideClient,
    IdentityError,
    SettingsVariant,
    Target,
    TextEdit,
    TextVariant,
    Variant,
    WeightsVariant,
    probe,
)

INTEGRATION = Path(__file__).resolve().parents[2] / "integrations/tank-war"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="tank run directories")
    parser.add_argument("--server", required=True, help="the decision server holding the weights that played the runs")
    parser.add_argument("--policy-checksum", help="the checksum of those weights, when the runs do not carry it")
    parser.add_argument("--name", help="a name for the variant in the summary")
    parser.add_argument("--strip", action="append", default=[], metavar="TEXT")
    parser.add_argument("--replace", action="append", nargs=2, default=[], metavar=("OLD", "NEW"))
    parser.add_argument("--in-questions", action="store_true")
    parser.add_argument("--weights-server")
    parser.add_argument("--weights-checksum")
    parser.add_argument("--harness", type=Path, help="render the decisions again under the harness in this directory")
    parser.add_argument("--integration", type=Path, default=INTEGRATION, help="the tank-war integration directory")
    parser.add_argument("--question", action="append", default=[], help="probe only decisions asking this question")
    parser.add_argument("--target", action="append", default=[], metavar="QUESTION=OPTION")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--tie", type=float, default=DEFAULT_TIE)
    parser.add_argument("--no-identity", action="store_true", help="skip the identity check before a variant")
    parser.add_argument(
        "--batch", type=int, help="requests per /v1/decide call (default: as many as the server takes)"
    )
    parser.add_argument("--rows", type=Path, help="write every probed question here as JSON lines")
    return parser


def _variant(args: argparse.Namespace, parser: argparse.ArgumentParser, runs: dict[str, Path]) -> Variant:
    edits = tuple(TextEdit(text) for text in args.strip) + tuple(TextEdit(old, new) for old, new in args.replace)
    weights = args.weights_server is not None or args.weights_checksum is not None
    if sum((bool(edits), weights, args.harness is not None)) > 1:
        parser.error("a probe changes one thing: the text, the harness or the weights")
    if weights:
        if not (args.weights_server and args.weights_checksum):
            parser.error("a weights variant needs --weights-server and --weights-checksum")
        client = DecideClient(args.weights_server, batch=args.batch)
        return WeightsVariant(args.name or f"weights {args.weights_checksum[:12]}", client, args.weights_checksum)
    if args.harness is not None:
        renderer = TankRenderer(TankRawStates(args.integration), read_harness(args.harness), runs)
        return SettingsVariant(args.name or f"harness {args.harness.name}", renderer)
    if edits:
        return TextVariant(args.name or "text", edits, questions=args.in_questions)
    return IDENTITY


def _target(args: argparse.Namespace, parser: argparse.ArgumentParser, runs: dict[str, Path]) -> tuple[Target, object]:
    """The probe's target, and how the summary names it."""
    if args.target == ["teacher"] or (not args.target and all((run / LABELS_FILE).exists() for run in runs.values())):
        return teacher_target(runs), "teacher"
    if not args.target:
        return None, "logged top"
    pairs = [item.split("=", 1) for item in args.target]
    if any(len(pair) != 2 or not all(pair) for pair in pairs):
        parser.error("--target takes QUESTION=OPTION or teacher")
    target: dict[str, str] = dict(pairs)
    return target, target


def _traces(runs: Sequence[Path], checksum: str | None, questions: Sequence[str]) -> list[DecisionTrace]:
    traces = [trace for run in runs for trace in load_run(run, policy_checksum=checksum)]
    if questions:
        traces = [t for t in traces if any(key in questions for key, _ in t.decision.questions)]
    return traces


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    runs = {run.name: run for run in args.runs}
    if len(runs) != len(args.runs):
        parser.error("two runs share a directory name, and a run's name is its episode id")
    try:
        variant = _variant(args, parser, runs)
        target, named = _target(args, parser, runs)
        traces = _traces(args.runs, args.policy_checksum, args.question)
        if not traces:
            raise ContractError("the runs hold no decision asking the questions named")
        result = probe(
            traces,
            variant,
            server=DecideClient(args.server, batch=args.batch),
            target=target,
            policy_checksum=args.policy_checksum,
            check_identity=not args.no_identity or variant is IDENTITY,
            tolerance=args.tolerance,
            tie=args.tie,
        )
    except IdentityError as error:
        print(json.dumps({"identity": error.report.to_json()}, indent=2))
        print(f"probe refused: {error}", file=sys.stderr)
        return 1
    except ContractError as error:
        print(f"probe refused: {error}", file=sys.stderr)
        return 1
    if args.rows is not None:
        args.rows.write_text("".join(json.dumps(row.to_json()) + "\n" for row in result.rows), encoding="utf-8")
    print(json.dumps({"runs": [str(run) for run in args.runs], "target": named, **result.to_json()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
