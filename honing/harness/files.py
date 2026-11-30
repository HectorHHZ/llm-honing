"""A harness as a directory: every file at its path, and ``index.json`` listing each path with its kind.

A runner writes it before an episode, and the episode's process reads it back.
"""

from __future__ import annotations

import json
from pathlib import Path

from honing.core import CampaignRuleError, HarnessFile, HarnessSpec


def write_harness(spec: HarnessSpec, directory: Path) -> None:
    """Write ``spec`` into ``directory``, which must not exist yet."""
    directory.mkdir(parents=True)
    for path, file in spec.files:
        target = directory / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(file.content, encoding="utf-8")
    index = [{"path": path, "kind": file.kind} for path, file in spec.files]
    (directory / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def read_harness(directory: Path, agent: str) -> HarnessSpec:
    """The harness ``write_harness`` wrote into ``directory``, for ``agent``. A path that leaves it is refused."""
    root = directory.resolve()
    files = []
    for entry in json.loads((directory / "index.json").read_text(encoding="utf-8")):
        target = (root / entry["path"]).resolve()
        if not target.is_relative_to(root):
            raise CampaignRuleError("harness_readable", "a harness file path leaves the harness directory")
        files.append((entry["path"], HarnessFile(entry["kind"], target.read_text(encoding="utf-8"))))
    return HarnessSpec(agent, tuple(files))
