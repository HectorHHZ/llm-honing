"""Optional live judgments with Honing's ChatModel. This command can incur model charges."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from honing.core import ChatMessage, ChatModel
from honing.harness.models import LiteLLMChatModel

from .benchmark import Record, encode, records, requests, require
from .pipeline import validate_answer


def judge(client: ChatModel, model: str, requests: Iterable[Record], out: Path) -> None:
    """Resume at a batch boundary only if all earlier requests and the model match."""
    prior = records(out) if out.exists() else []
    jobs = list(requests)
    keys = [hashlib.sha256(encode([model, r]).encode()).hexdigest() for r in jobs]
    require([r["request"] for r in prior] == keys[: len(prior)], "Previous run has different model or requests")
    with out.open("a", encoding="utf8") as stream:
        for row, key in zip(jobs[len(prior) :], keys[len(prior) :], strict=True):
            schema = "Return only JSON matching this schema. " + encode(row["schema"])
            reply = client.complete(
                [ChatMessage("system", schema), ChatMessage("user", row["prompt"])], max_tokens=4096, temperature=0.0
            )
            answer = json.loads(reply.text)
            validate_answer(answer)
            record = {
                "batch": row["batch"],
                "sha256": row["sha256"],
                "request": key,
                "answer": answer,
                "input_tokens": reply.input_tokens,
                "output_tokens": reply.output_tokens,
                "cost_usd": reply.cost_usd,
            }
            print(encode(record), file=stream, flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    client = LiteLLMChatModel(args.model, api_key_env=args.api_key_env, max_attempts=1)
    judge(client, args.model, requests(), args.out)


if __name__ == "__main__":
    main()
