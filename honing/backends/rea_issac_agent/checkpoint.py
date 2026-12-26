"""Verify the selected Kev-4B baseline and write a local serving manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from honing.backends.jev.kev import weights_checksum

REVISION = "6f7043d0702a16292d5f6de947eb7b5237faa17d40fb0cf9900125effcebb8eb"
# The export omits two training-machine paths from head.pt. All tensor values are identical.
PORTABLE_REVISION = "3ef8535cb872d256cfb60fc08f13e4e865efe7f8487d1411d48c8f4d68e7221e"
PORTABLE_HEAD = "8973f5d534eeabc879c8d40f73cf4d62091770da04e127551d3b2fbac6151592"
SOURCE_REVISION = "45923b7a3460b6d36358e2e143455902c1eb856b"
PARENT_REVISION = "139fdd94f1b6a6ad80cc15e08fcb99cac885a101"
FILES = {
    "adapter_model.safetensors": "2266a53aa9a62d793530706496d58ed99b3e49ff6366dfa2d70964b48c259db4",
    "head.pt": "f34feb9a50f1614521bd6d2c037fc45bff3f84225d1a3818011f8501fb7d8535",
    "adapter_config.json": "b364a584dd38e8031824bfc642cf205806271dc9b49decb712b54210a7428fe6",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "tokenizer.json": "a5cd9732badce41de57e6efce8302930ded1c1188c5f81feb2bd6c24c4a1941f",
    "tokenizer_config.json": "feff6d976ea146cbf7a8570d636478dea2708a64375a35ad6ee470a8b593b656",
}


def verify_checkpoint(checkpoint_dir: Path) -> str:
    revision = REVISION
    for name, expected in FILES.items():
        digest = hashlib.sha256()
        with (checkpoint_dir / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if name == "head.pt" and digest.hexdigest() == PORTABLE_HEAD:
            revision = PORTABLE_REVISION
        elif digest.hexdigest() != expected:
            raise ValueError(f"checkpoint file has the wrong SHA-256: {name}")
    if weights_checksum(checkpoint_dir) != revision:
        raise ValueError("Kev adapter and head checksum mismatch")
    return revision


def write_manifest(checkpoint_dir: Path, manifest_out: Path) -> None:
    revision = verify_checkpoint(checkpoint_dir)
    manifest = {
        "kind": "trained-kev",
        "repo": "local:rea-issac-kev-4b-baseline",
        "revision": revision,
        "path": str(checkpoint_dir.resolve()),
        "weightsSha256": revision,
        "parent": {"repo": "jaredpalmer/kev-4b", "revision": PARENT_REVISION},
        "sourceRevision": SOURCE_REVISION,
    }
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def verify_serving_manifest(manifest_path: Path) -> dict[str, str]:
    """Check the on-disk checkpoint immediately before the model server loads it."""
    manifest = json.loads(manifest_path.read_text())
    revision = manifest.get("revision")
    if revision not in (REVISION, PORTABLE_REVISION) or manifest.get("weightsSha256") != revision:
        raise ValueError("serving manifest does not name the selected Kev baseline")
    checkpoint_dir = Path(manifest["path"])
    if verify_checkpoint(checkpoint_dir) != revision:
        raise ValueError("serving manifest differs from checkpoint")
    return {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "adapter_config_sha256": FILES["adapter_config.json"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    args = parser.parse_args()
    write_manifest(args.checkpoint_dir, args.manifest_out)
    print(f"Verified checkpoint and wrote {args.manifest_out}")


if __name__ == "__main__":
    main()
