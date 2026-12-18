"""Start the pinned Kev baseline only after checking every checkpoint file."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from honing.backends.rea_issac_agent.checkpoint import verify_serving_manifest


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

    from honing.backends.jev.server import main as serve

    serve(
        [
            "--family",
            "kev",
            "--model",
            "kev-4b",
            "--dtype",
            args.dtype,
            "--pins",
            str(args.pins),
            "--kev-source",
            str(args.kev_source),
            "--checkpoint-manifest",
            str(args.checkpoint_manifest),
            "--gpu",
            args.gpu,
            "--port",
            str(args.port),
        ]
    )


if __name__ == "__main__":
    main()
