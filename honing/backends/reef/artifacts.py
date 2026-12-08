"""The files an episode leaves in its run directory, as the artifact refs of its report (#259).

A run whose ``manifest.json`` lists ``outputs`` (a tank round's match writes
the SHA-256 of ``decisions.jsonl``, ``events.jsonl``, ``result.json`` and
``states.jsonl`` there when the round ends) is named by one ref per output
Honing has a kind for, and one for the manifest itself, which holds what the
round was played with: the game's sources, the harness files, the model and
the controller settings. An output whose file no longer has the SHA-256 the
manifest recorded is refused, so a report never names a file that changed
after the round. A run whose manifest lists no outputs (an RA2 run's) is named
by none, and its report stays version 2.

A ref's location is relative to the run directory, so a reader checks the
files wherever the run is kept (:func:`check_artifacts`).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable
from pathlib import Path

from honing.backends.reef.records import ArtifactRef
from honing.core import ContractError

logger = logging.getLogger(__name__)

MANIFEST = "manifest.json"
#: Each output a manifest lists, by file name: its kind, and the version of its format when the file does not say.
#: ``states.jsonl`` says its own in its header line (``tank-raw-states``, integrations/tank-war/scripts/match.mjs).
OUTPUT_KINDS = {
    "decisions.jsonl": ("decisions", 1),
    "events.jsonl": ("events", 1),
    "result.json": ("result", 1),
    "states.jsonl": ("raw_states", None),
}
_CHUNK = 1 << 20


def file_sha256(path: Path) -> str:
    """The SHA-256 of ``path``'s bytes, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_artifacts(run: Path) -> tuple[ArtifactRef, ...]:
    """The refs of the files run directory ``run`` left: its manifest, then each output it lists, in its order.

    Refuses (``ContractError``) an output whose file is missing or no longer has the SHA-256 the manifest
    recorded. An output with no kind in :data:`OUTPUT_KINDS` is left out and logged.
    """
    manifest_path = run / MANIFEST
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ContractError(f"{manifest_path}: {error}") from None
    outputs = manifest.get("outputs") if isinstance(manifest, dict) else None
    if not outputs:
        return ()
    if not isinstance(outputs, dict):
        raise ContractError(f"{manifest_path}: outputs is not an object")
    refs = [ArtifactRef("manifest", MANIFEST, 1, file_sha256(manifest_path))]
    for name, recorded in outputs.items():
        if name not in OUTPUT_KINDS:
            logger.info("%s lists output %s, which has no artifact kind; left out of the report", manifest_path, name)
            continue
        kind, version = OUTPUT_KINDS[name]
        path = run / name
        try:
            actual = file_sha256(path)
        except OSError as error:
            raise ContractError(f"{path}: {error}") from None
        if actual != recorded:
            raise ContractError(f"{path} changed after the round: SHA-256 {actual}, the manifest recorded {recorded}")
        refs.append(ArtifactRef(kind, name, version or _header_version(path), actual))
    return tuple(refs)


def check_artifacts(artifacts: Iterable[ArtifactRef], run: Path) -> None:
    """Refuse (``ContractError``) any artifact whose file under ``run`` is missing, lies outside it, or has
    another SHA-256 than its ref."""
    root = run.resolve()
    for artifact in artifacts:
        path = (root / artifact.location).resolve()
        if not path.is_relative_to(root):
            raise ContractError(f"artifact {artifact.location} leaves the run directory {run}")
        try:
            actual = file_sha256(path)
        except OSError as error:
            raise ContractError(f"artifact {artifact.location}: {error}") from None
        if actual != artifact.sha256:
            raise ContractError(f"artifact {artifact.location} has SHA-256 {actual}, its ref says {artifact.sha256}")


def _header_version(path: Path) -> int:
    """The ``version`` a JSON-lines file's header line gives its format."""
    with path.open(encoding="utf-8") as handle:
        first = handle.readline()
    try:
        version = json.loads(first).get("version")
    except (ValueError, AttributeError):
        version = None
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ContractError(f"{path}'s header line gives no format version")
    return version


__all__ = ["MANIFEST", "OUTPUT_KINDS", "check_artifacts", "file_sha256", "run_artifacts"]
