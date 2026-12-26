"""Start the pinned Kev baseline only after checking every checkpoint file."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from honing.backends.jev.kev import KevDecisionModel, KevSettings
from honing.backends.jev.server import DecisionServer
from honing.backends.rea_issac_agent.checkpoint import verify_serving_manifest


class VerifiedKev(KevDecisionModel):
    @property
    def metadata(self) -> dict[str, object]:
        """Verify the adapter where it lives. The client needs no access to the server filesystem."""
        info = dict(super().metadata)
        config = Path(str(info.pop("path"))) / "adapter_config.json"
        info["adapterConfigSha256"] = hashlib.sha256(config.read_bytes()).hexdigest()
        return info


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-manifest", type=Path, required=True)
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--kev-source", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args(argv)
    verified = verify_serving_manifest(args.checkpoint_manifest)
    print(f"Verified Kev checkpoint at load: {verified}", flush=True)

    settings = KevSettings(
        pins_path=args.pins,
        source_dir=args.kev_source,
        model="kev-4b",
        dtype=args.dtype,
        gpu=args.gpu,
        checkpoint_manifest=args.checkpoint_manifest,
    )
    with VerifiedKev.load(settings) as model:
        info = model.metadata
        if (
            info["adapterConfigSha256"] != verified["adapter_config_sha256"]
            or info["trainingManifestSha256"] != verified["manifest_sha256"]
        ):
            raise ValueError("Kev configuration changed while loading")
        with DecisionServer(("127.0.0.1", args.port), model) as server:
            print(json.dumps({"ready": True, "url": server.url, "metadata": info}), flush=True)
            server.serve()


if __name__ == "__main__":
    main()
