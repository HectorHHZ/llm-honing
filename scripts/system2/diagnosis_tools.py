"""System 2's tools for an agent diagnosing one episode, served over MCP on stdin and stdout.

    python scripts/system2/diagnosis_tools.py --episode-id ID --schema FILE --answer FILE --workdir DIR \\
        [--forbidden-terms FILE] [--run DIR --server URL --policy-checksum SHA \\
        [--reference-server URL --reference-checksum SHA]]

Claude Code starts this process itself, outside its Bash sandbox, from the MCP
configuration :class:`~honing.harness.proposers.claude_code.ClaudeCodeDiagnoser`
writes. The agent sees only the tools' answers, never these arguments.

``submit_answer`` checks an answer against the answer schema with
:class:`~honing.harness.diagnosis.AnswerSchema` and writes the last accepted one
to ``--answer``. A refused answer comes back with the reason, so the agent can
fix it.

``probe``, offered with ``--run``, asks the decision model again on the
episode's logged decisions through ``scripts/system2/probe.py``: unchanged (the
identity probe), with text stripped or replaced, or answered by the reference
weights. Every probed row goes to ``probes/probe-<n>.jsonl`` in ``--workdir`` and
the summary comes back. Before anything reaches the agent, the run's name becomes
the episode id, the run's path and every checksum are replaced by placeholders,
and the text is searched for the forbidden terms; a hit withholds it.

The protocol is newline-delimited JSON-RPC 2.0, and only the requests a tool
server needs are answered: ``initialize``, ``ping``, ``tools/list`` and
``tools/call``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from honing.harness.diagnosis import AnswerSchema, canonical

PROBE = Path(__file__).resolve().with_name("probe.py")
PROBE_TIMEOUT_SECONDS = 600
HEX64 = re.compile(r"\b[0-9a-f]{64}\b")
PROTOCOL_VERSION = "2025-06-18"
PROBE_SCHEMA = {
    "type": "object",
    "properties": {
        "strip": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Remove each of these texts from every rendered state, then ask again.",
        },
        "replace": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
            "description": "Replace each [old, new] pair in every rendered state, then ask again.",
        },
        "in_questions": {
            "type": "boolean",
            "description": "Apply strip and replace to the question and option text too.",
        },
        "weights": {
            "type": "string",
            "enum": ["reference"],
            "description": "Ask the reference weights instead of the weights that played the episode.",
        },
        "question": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Probe only the decisions that ask these questions.",
        },
        "target": {
            "type": "array",
            "items": {"type": "string"},
            "description": "QUESTION=OPTION: the option whose probability is reported for that question.",
        },
    },
    "additionalProperties": False,
}
PROBE_DESCRIPTION = (
    "Ask the decision model again on every logged decision of this episode and compare its answers with the "
    "logged ones. With no arguments it asks unchanged (the identity probe). Change one thing per call: the text "
    "(strip or replace) or the weights. Returns a summary; every probed decision and question is written as a "
    "JSON line to the file named in rows_file, with the target option's probability before and after."
)


class Tools:
    """The tools of one episode, and the sanitizing every probe answer passes through."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.schema = AnswerSchema(Path(args.schema).read_bytes().decode("utf-8"))
        self.terms = (
            tuple(line.strip().lower() for line in Path(args.forbidden_terms).read_text().splitlines() if line.strip())
            if args.forbidden_terms
            else ()
        )
        self.probes = 0

    def listing(self) -> list[dict[str, Any]]:
        answer_schema = {key: value for key, value in self.schema.schema.items() if key != "$schema"}
        tools = [
            {
                "name": "submit_answer",
                "description": "Submit the diagnosis. A refused answer comes back with the reason; the last "
                "accepted answer counts, so you may submit again to revise it.",
                "inputSchema": answer_schema,
            }
        ]
        if self.args.run:
            tools.append({"name": "probe", "description": PROBE_DESCRIPTION, "inputSchema": PROBE_SCHEMA})
        return tools

    def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """The text the agent sees, and whether it reports an error."""
        if name == "submit_answer":
            return self.submit(arguments)
        if name == "probe" and self.args.run:
            return self.probe(arguments)
        return f"there is no tool named {name!r}", True

    def submit(self, answer: dict[str, Any]) -> tuple[str, bool]:
        diagnosis, problem = self.schema.parse(canonical(answer), self.args.episode_id)
        if diagnosis is None:
            return f"answer refused: {problem}", True
        Path(self.args.answer).write_text(canonical(answer) + "\n", encoding="utf-8")
        return "answer accepted; the last accepted answer counts", False

    def probe(self, arguments: dict[str, Any]) -> tuple[str, bool]:
        args = self.args
        unknown = set(arguments) - set(PROBE_SCHEMA["properties"])  # type: ignore[arg-type]
        if unknown:
            return f"unknown probe arguments: {sorted(unknown)}", True
        if arguments.get("weights") == "reference" and not args.reference_server:
            return "no reference weights are available for this episode", True
        self.probes += 1
        rows_name = f"probes/probe-{self.probes}.jsonl"
        rows = Path(args.workdir) / rows_name
        rows.parent.mkdir(exist_ok=True)
        hidden = rows.with_suffix(".raw")
        command = [sys.executable, str(PROBE), args.run, "--server", args.server, "--rows", str(hidden)]
        command += ["--policy-checksum", args.policy_checksum, "--name", _name(arguments)]
        command += [part for text in arguments.get("strip", []) for part in ("--strip", text)]
        command += [part for pair in arguments.get("replace", []) for part in ("--replace", *pair)]
        command += ["--in-questions"] if arguments.get("in_questions") else []
        command += [part for key in arguments.get("question", []) for part in ("--question", key)]
        command += [part for pair in arguments.get("target", []) for part in ("--target", pair)]
        if arguments.get("weights") == "reference":
            command += ["--weights-server", args.reference_server, "--weights-checksum", args.reference_checksum]
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=PROBE_TIMEOUT_SECONDS, check=False)
        except subprocess.TimeoutExpired:
            return f"the probe took longer than {PROBE_TIMEOUT_SECONDS} s and was stopped", True
        try:
            if done.returncode:
                return self.clean(done.stderr.strip() or "the probe failed"), True
            summary = json.loads(done.stdout)
            summary.pop("runs", None)
            summary.pop("policy_checksum", None)
            lines = []
            for line in hidden.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                row["episode_id"] = args.episode_id
                lines.append(canonical(row))
            text = self.clean("\n".join(lines) + "\n")
            rows.write_text(text, encoding="utf-8")
            return self.clean(canonical({**summary, "rows_file": rows_name})), False
        except WithheldError as error:
            rows.unlink(missing_ok=True)
            return str(error), True
        finally:
            hidden.unlink(missing_ok=True)

    def clean(self, text: str) -> str:
        """``text`` with the run's name, path and checksums replaced; refuses text holding a forbidden term."""
        args = self.args
        replacements = [(args.run, "<run>"), (Path(args.run).name, args.episode_id)]
        replacements += [(args.policy_checksum, "<episode weights>")]
        if args.reference_checksum:
            replacements.append((args.reference_checksum, "<reference weights>"))
        for old, new in replacements:
            text = text.replace(old, new)
        text = HEX64.sub("<digest>", text)
        hits = [term for term in self.terms if term in text.lower()]
        if hits:
            raise WithheldError(f"the probe's answer was withheld: it holds a forbidden term ({len(hits)} found)")
        return text


class WithheldError(Exception):
    """A tool's answer held a forbidden term, so the agent does not see it."""


def _name(arguments: dict[str, Any]) -> str:
    if arguments.get("weights") == "reference":
        return "reference weights"
    return "text" if arguments.get("strip") or arguments.get("replace") else "identity"


def serve(tools: Tools, read: Callable[[], str], write: Callable[[str], None]) -> None:
    """Answer requests until the input ends."""
    while line := read():
        if not line.strip():
            continue
        message = json.loads(line)
        if "id" not in message:
            continue  # a notification, such as notifications/initialized
        method, params = message.get("method"), message.get("params") or {}
        if method == "initialize":
            version = params.get("protocolVersion", PROTOCOL_VERSION)
            result: Any = {
                "protocolVersion": version,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "diagnosis", "version": "1"},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": tools.listing()}
        elif method == "tools/call":
            text, error = tools.call(params.get("name", ""), params.get("arguments") or {})
            result = {"content": [{"type": "text", "text": text}], "isError": error}
        else:
            write(canonical({"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32601, "message": method}}))
            continue
        write(canonical({"jsonrpc": "2.0", "id": message["id"], "result": result}))


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The server's arguments, refused when they cannot work together."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--answer", required=True, help="where the last accepted answer is written")
    parser.add_argument("--workdir", required=True, help="the agent's working directory, for probe rows")
    parser.add_argument("--forbidden-terms", help="terms no answer the agent sees may hold, one per line")
    parser.add_argument("--run", help="the episode's tank run directory; without it there is no probe tool")
    parser.add_argument("--server", help="the decision server holding the weights that played the run")
    parser.add_argument("--policy-checksum", help="the checksum of those weights")
    parser.add_argument("--reference-server", help="a decision server holding the reference weights")
    parser.add_argument("--reference-checksum", help="the checksum of the reference weights")
    args = parser.parse_args(argv)
    if args.run and not (args.server and args.policy_checksum):
        parser.error("--run needs --server and --policy-checksum")
    if bool(args.reference_server) != bool(args.reference_checksum):
        parser.error("--reference-server and --reference-checksum go together")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    def write(text: str) -> None:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()

    serve(Tools(parse(argv)), sys.stdin.readline, write)
    return 0


if __name__ == "__main__":
    sys.exit(main())
