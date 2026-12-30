"""File delivery for a Griddly agent; tasks fix rules and action options.

The controller settings choose how much recent history a request carries and, optionally, which of the game's
objects its observation lists: ``observed_objects`` names them, and without it every object is listed. What
the model is shown is a harness choice, so a harness can hide an object kind the model needs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from honing.core import CampaignRuleError, HarnessFile, HarnessSpec
from honing.harness import files

AGENT = "griddly_decision"
CONTROLLER_PATH = "griddly/controller.json"
QUESTIONS_PATH = "griddly/questions.json"
#: Spiders' object kinds, as its native state names them.
OBJECTS = frozenset({"gem", "gnome", "spider", "wall"})


@dataclass(frozen=True)
class GriddlyHarness:
    history_steps: int
    instructions: str
    notes: str
    files: tuple[dict[str, str], ...]
    #: The object kinds the observation lists; ``None`` lists every object.
    observed_objects: frozenset[str] | None = None


def seed_harness(integration_dir: Path) -> HarnessSpec:
    return HarnessSpec(
        AGENT,
        (
            (
                CONTROLLER_PATH,
                HarnessFile("settings", (integration_dir / "config/controller.json").read_text(encoding="utf-8")),
            ),
            (
                QUESTIONS_PATH,
                HarnessFile("instructions", (integration_dir / "config/questions.json").read_text(encoding="utf-8")),
            ),
        ),
    )


def parse_harness(spec: HarnessSpec) -> GriddlyHarness:
    try:
        if spec.agent != AGENT or not spec.kinds <= {"settings", "instructions"}:
            raise ValueError("Griddly accepts its own agent and settings/instructions files")
        controller, questions = spec.get(CONTROLLER_PATH), spec.get(QUESTIONS_PATH)
        if (
            controller is None
            or questions is None
            or controller.kind != "settings"
            or questions.kind != "instructions"
        ):
            raise ValueError("controller settings and question instructions are required")
        config, text = json.loads(controller.content), json.loads(questions.content)
        if not isinstance(config, dict) or not {"history_steps"} <= set(config) <= {
            "history_steps",
            "observed_objects",
        }:
            raise ValueError("controller must define history_steps and may define observed_objects, nothing else")
        history = config["history_steps"]
        if type(history) is not int or not 0 <= history <= 8:
            raise ValueError("history_steps must be in 0..8")
        observed = config.get("observed_objects")
        if observed is not None and (
            not isinstance(observed, list)
            or not all(isinstance(name, str) for name in observed)
            or len(set(observed)) != len(observed)
            or not set(observed) <= OBJECTS
        ):
            raise ValueError(f"observed_objects must list distinct object kinds from {sorted(OBJECTS)}")
        if (
            not isinstance(text, dict)
            or set(text) != {"action"}
            or not isinstance(text["action"], str)
            or not text["action"].strip()
        ):
            raise ValueError("questions must define nonempty action instructions")
        notes = "\n\n".join(
            f"Operating notes ({path}):\n{file.content}"
            for path, file in spec.files
            if path not in (CONTROLLER_PATH, QUESTIONS_PATH)
        )
        files = tuple(
            {"path": path, "kind": file.kind, "sha256": hashlib.sha256(file.content.encode("utf-8")).hexdigest()}
            for path, file in spec.files
        )
        return GriddlyHarness(history, text["action"], notes, files, None if observed is None else frozenset(observed))
    except (ValueError, TypeError) as error:
        raise CampaignRuleError("harness_readable", str(error)) from error


def write_harness(spec: HarnessSpec, directory: Path) -> None:
    """Check ``spec``, then write it into the new ``directory``."""
    parse_harness(spec)
    files.write_harness(spec, directory)


def load_harness(directory: Path) -> HarnessSpec:
    """The harness the runner wrote into ``directory``, checked."""
    spec = files.read_harness(directory, AGENT)
    parse_harness(spec)
    return spec
