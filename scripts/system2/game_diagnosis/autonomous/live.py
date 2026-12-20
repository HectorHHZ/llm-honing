"""Optional live run with the local Codex CLI. Each turn uses Codex quota."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

from ..benchmark import Record, encode, require
from .audit import digest
from .pipeline import batches, diagnose, load


def invoke(prompt: str, schema: Record, model: str) -> tuple[Record, Record]:
    keep = {"HOME", "USER", "PATH", "LANG", "TMPDIR", "LC_ALL", "SHELL", "SSL_CERT_FILE"}
    env = {k: v for k, v in os.environ.items() if k in keep}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        (path / "schema.json").write_text(encode(schema), encoding="utf8")
        cmd = [
            "codex",
            "exec",
            "-m",
            model,
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "-c",
            'model_reasoning_effort="low"',
            "-c",
            "features.shell_tool=false",
            "-c",
            "features.plugins=false",
            "-c",
            "features.apps=false",
            "-c",
            'web_search="disabled"',
            "--json",
            "--output-schema",
            "schema.json",
            "-o",
            "response.json",
            "-",
        ]
        run = subprocess.run(
            cmd, cwd=folder, env=env, input=prompt, capture_output=True, text=True, check=True, timeout=200
        )
        events = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
        for event in events:
            item = event.get("item", {})
            require(
                item.get("type") in (None, "agent_message", "reasoning")
                or (item.get("type") == "error" and item.get("severity") == "warning"),
                "Unexpected Codex action",
            )
        usage = next(e["usage"] for e in reversed(events) if "usage" in e)
        return json.loads((path / "response.json").read_text(encoding="utf8")), usage


def run(method: str, model: str, out: Path, limit: int, *, schedule: bool = False) -> None:
    from .schedule import replay

    require(1 <= limit <= 96, "Expected 1 to 96 batches")
    policies = load("scheduler.json.gz") if schedule else {}
    catalog = load("catalog.json")
    with out.open("x", encoding="utf8") as stream:

        def judge(prompt: str, schema: Record) -> Record:
            answer, usage = invoke(prompt, schema, model)
            call = {"model": model, "sha": digest(prompt, schema, model), "answer": answer, "usage": usage}
            print(encode(call), file=stream, flush=True)
            return answer

        for number, batch in enumerate(batches()):
            if number == limit:
                break
            result = diagnose(method, number, batch, catalog, judge)
            if schedule:
                for row in result:
                    policy = policies[batch[row["game"]]["profile"]]
                    row["scheduler"] = replay(row["pred"], policy)
            print(encode({"decisions": result}), file=stream, flush=True)
