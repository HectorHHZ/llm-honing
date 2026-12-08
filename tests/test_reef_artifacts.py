"""The files an episode leaves, as its report names them (#259 point 3): refs from a run's manifest, checked."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from honing.backends.reef import ArtifactRef, check_artifacts, run_artifacts
from honing.core import ContractError


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tank_run(run: Path, **extra_outputs: str) -> Path:
    """A run directory as a tank round's match leaves it: the outputs, then the manifest with their SHA-256."""
    run.mkdir()
    files = {
        "decisions.jsonl": '{"request_id": "d1"}\n',
        "events.jsonl": '{"type": "fire"}\n',
        "result.json": '{"outcome": {"red": 1}}',
        "states.jsonl": '{"format": "tank-raw-states", "version": 1}\n{"decision": 1}\n',
        **extra_outputs,
    }
    for name, text in files.items():
        (run / name).write_text(text, encoding="utf-8")
    manifest = {"seat": "red", "outputs": {name: sha256(text) for name, text in files.items()}}
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return run


@pytest.mark.unit
def test_a_tank_run_is_named_by_its_manifest_and_each_output_with_its_format_version(tmp_path: Path) -> None:
    run = tank_run(tmp_path / "run")
    refs = run_artifacts(run)
    assert [(r.kind, r.location, r.format_version) for r in refs] == [
        ("manifest", "manifest.json", 1),
        ("decisions", "decisions.jsonl", 1),
        ("events", "events.jsonl", 1),
        ("result", "result.json", 1),
        ("raw_states", "states.jsonl", 1),
    ]
    assert refs[0].sha256 == hashlib.sha256((run / "manifest.json").read_bytes()).hexdigest()
    check_artifacts(refs, run)


@pytest.mark.unit
def test_raw_states_take_the_version_their_header_line_gives(tmp_path: Path) -> None:
    states = '{"format": "tank-raw-states", "version": 2}\n'
    refs = run_artifacts(tank_run(tmp_path / "run", **{"states.jsonl": states}))
    assert {r.kind: r.format_version for r in refs}["raw_states"] == 2
    with pytest.raises(ContractError, match="gives no format version"):
        run_artifacts(tank_run(tmp_path / "bad", **{"states.jsonl": '{"format": "tank-raw-states"}\n'}))


@pytest.mark.unit
def test_a_run_without_outputs_names_nothing_and_an_unknown_output_is_left_out(tmp_path: Path) -> None:
    bare = tmp_path / "ra2"
    bare.mkdir()
    (bare / "manifest.json").write_text(json.dumps({"reef_tags": {"episode": "e"}}))
    assert run_artifacts(bare) == ()
    refs = run_artifacts(tank_run(tmp_path / "run", **{"replay.mp4": "frames"}))
    assert "replay.mp4" not in {r.location for r in refs}
    with pytest.raises(ContractError, match=r"manifest\.json"):
        run_artifacts(tmp_path / "nowhere")


@pytest.mark.unit
def test_an_output_missing_or_changed_after_the_round_is_refused(tmp_path: Path) -> None:
    run = tank_run(tmp_path / "run")
    (run / "result.json").write_text('{"outcome": {"red": -1}}')
    with pytest.raises(ContractError, match=r"result\.json changed after the round"):
        run_artifacts(run)
    (run / "result.json").unlink()
    with pytest.raises(ContractError, match=r"result\.json"):
        run_artifacts(run)


@pytest.mark.unit
def test_a_check_refuses_a_file_that_changed_is_missing_or_leaves_the_run(tmp_path: Path) -> None:
    run = tank_run(tmp_path / "run")
    refs = run_artifacts(run)
    moved = tmp_path / "moved"
    run.rename(moved)
    check_artifacts(refs, moved)  # A ref is relative to wherever the run is kept.
    (moved / "events.jsonl").write_text('{"type": "edited"}\n')
    with pytest.raises(ContractError, match=r"events\.jsonl has SHA-256"):
        check_artifacts(refs, moved)
    (moved / "events.jsonl").unlink()
    with pytest.raises(ContractError, match=r"events\.jsonl"):
        check_artifacts(refs, moved)
    (tmp_path / "secret.txt").write_text("outside")
    (moved / "link.txt").symlink_to(tmp_path / "secret.txt")
    escaping = ArtifactRef("result", "link.txt", 1, sha256("outside"))
    with pytest.raises(ContractError, match="leaves the run directory"):
        check_artifacts([escaping], moved)
