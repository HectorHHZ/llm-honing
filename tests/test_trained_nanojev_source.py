"""A trained NanoJev checkpoint as a campaign's first model: what it returns and what it refuses."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

import pytest

from honing.backends.jev.e2e import trained_model_source
from honing.backends.jev.nanojev_serving import TrainedNanoJevSource
from honing.core import ContractError, ModelSource
from honing.e2e.components import PipelineContext, build_component


def _checkpoint(root: Path, name: str = "checkpoint") -> Path:
    """NanoJev's layout with a two-number weights file, enough for ``nanojev_snapshot``."""
    checkpoint = root / name
    (checkpoint / "backbone_config").mkdir(parents=True)
    (checkpoint / "backbone_config" / "config.json").write_text(
        json.dumps({"hidden_size": 8, "num_attention_heads": 2, "intermediate_size": 16, "num_hidden_layers": 3})
    )
    header = json.dumps({"scalar.weight": {"dtype": "F32", "shape": [1, 2], "data_offsets": [0, 8]}}).encode()
    (checkpoint / "best.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(8))
    return checkpoint


def _manifest(checkpoint: Path, *, path: Path | None = None, weights: str | None = None) -> str:
    checksum = hashlib.sha256((checkpoint / "best.safetensors").read_bytes()).hexdigest()
    record = {"kind": "trained-nanojev", "path": str(path or checkpoint), "weightsSha256": weights or checksum}
    (checkpoint.parent / "checkpoint.json").write_text(json.dumps(record))
    return checksum


@pytest.mark.unit
def test_materialize_returns_the_checkpoint_its_manifest_names(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    checksum = _manifest(checkpoint)

    snapshot = TrainedNanoJevSource(checkpoint).materialize(tmp_path / "work")

    assert snapshot.checkpoint.location == str(checkpoint)
    assert snapshot.checkpoint.checksum == checksum
    assert snapshot.checkpoint.weight_format == "hf_safetensors"
    assert (snapshot.parameters, len(snapshot.architecture.layers)) == (2, 3)


@pytest.mark.unit
def test_materialize_refuses_a_checkpoint_without_its_own_manifest(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    with pytest.raises(ContractError, match=r"no trained-nanojev checkpoint\.json"):
        TrainedNanoJevSource(checkpoint).materialize(tmp_path)

    _manifest(checkpoint, path=tmp_path / "elsewhere")
    with pytest.raises(ContractError, match=r"no trained-nanojev checkpoint\.json"):
        TrainedNanoJevSource(checkpoint).materialize(tmp_path)


@pytest.mark.unit
def test_materialize_refuses_weights_the_manifest_does_not_name(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    _manifest(checkpoint, weights="f" * 64)

    with pytest.raises(ContractError, match="does not hold the weights ffffffffffff"):
        TrainedNanoJevSource(checkpoint).materialize(tmp_path)


@pytest.mark.unit
def test_factory_builds_a_model_source_from_a_path_under_the_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = _checkpoint(tmp_path / "starts" / "clean")
    checksum = _manifest(checkpoint)
    monkeypatch.setenv("EXP1_START", "starts/clean/checkpoint")
    context = PipelineContext(tmp_path, tmp_path / "work")

    source = build_component(
        {"factory": "honing.backends.jev.e2e:trained_model_source", "args": {"checkpoint": "$EXP1_START"}},
        context,
        "model_source",
        ModelSource,
    )

    assert source.materialize(tmp_path / "work").checkpoint.checksum == checksum  # type: ignore[attr-defined]


@pytest.mark.unit
@pytest.mark.skipif(os.name == "nt", reason="creating a symbolic link needs a privilege on Windows")
def test_factory_keeps_a_linked_checkpoint_beside_its_own_manifest(tmp_path: Path) -> None:
    real = _checkpoint(tmp_path / "copy")
    _manifest(real, path=Path("/server/path/checkpoint"))  # the copy's manifest names where it was trained
    start = tmp_path / "starts" / "clean"
    start.mkdir(parents=True)
    (start / "checkpoint").symlink_to(real, target_is_directory=True)
    checksum = _manifest(start / "checkpoint")

    source = trained_model_source(PipelineContext(tmp_path, tmp_path / "work"), str(start / "checkpoint"))

    assert source.materialize(tmp_path).checkpoint == source.materialize(tmp_path).checkpoint
    assert source.materialize(tmp_path).checkpoint.location == str(start / "checkpoint")
    assert source.materialize(tmp_path).checkpoint.checksum == checksum
