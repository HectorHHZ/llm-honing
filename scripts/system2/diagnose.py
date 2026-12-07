"""Diagnose episodes with System 2 through an API model; see honing/harness/diagnosis.py.

Inputs and probe results are JSONL files of ``{"episode_id", "text"}`` rows,
as ``integrations/_shared/exp0/diagnosis_inputs.py`` and ``probes.py`` write
them. Examples are JSONL rows of ``episode_id``, ``text``, ``answer`` and
optionally ``probes``. Forbidden terms are a text file with one term per line.
The run writes ``diagnoses.jsonl``, which ``integrations/_shared/exp0/score.py``
scores, and ``summary.json`` under ``--out``.

The model is a litellm model string, whose key is read from the environment
variable ``--api-key-env`` names and is never written, or a factory named
``package.module:function``, called with ``--chat-args``, for a scripted model.

Run from the repository root:
    python scripts/system2/diagnose.py --model bedrock/converse/qwen.qwen3-coder-30b-a3b-v1:0 \\
        --prompt integrations/_shared/exp0/diagnosis_prompt.txt \\
        --schema integrations/_shared/exp0/diagnosis_schema.json \\
        --inputs read-inputs.jsonl --probes probes/probe-inputs.jsonl --mode probe --out diagnosis-probe

It exits 0 when every episode is diagnosed and 1 when the run stopped first.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

# A scripted model is a fake under tests/, which imports from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from honing.core import ChatModel, ContractError
from honing.e2e.components import build_component
from honing.harness.diagnosis import (
    MODES,
    AnswerSchema,
    DiagnosisRun,
    Episode,
    Example,
    is_fewshot_mode,
    is_probe_mode,
)
from honing.harness.models import LiteLLMChatModel


def read_text(path: Path) -> str:
    """The file's text exactly, so its checksum is the file's."""
    return path.read_bytes().decode("utf-8")


def jsonl(path: Path, fields: set[str], optional: frozenset[str] = frozenset()) -> list[dict]:
    rows = []
    for number, line in enumerate(read_text(path).splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not fields <= set(row) <= fields | optional:
            raise ContractError(
                f"{path}:{number} must have the fields {sorted(fields)} and optionally {sorted(optional)}"
            )
        rows.append(row)
    return rows


def texts_by_id(path: Path) -> dict[str, str]:
    texts: dict[str, str] = {}
    for row in jsonl(path, {"episode_id", "text"}):
        if row["episode_id"] in texts:
            raise ContractError(f"{path} lists episode {row['episode_id']} twice")
        texts[row["episode_id"]] = row["text"]
    return texts


def load_examples(path: Path) -> tuple[Example, ...]:
    rows = jsonl(path, {"episode_id", "text", "answer"}, frozenset({"probes"}))
    return tuple(Example(row["episode_id"], row["text"], row["answer"], row.get("probes")) for row in rows)


def chat_model(args: argparse.Namespace) -> tuple[ChatModel, dict[str, object]]:
    if args.chat_factory is not None:
        spec = {"factory": args.chat_factory, "args": json.loads(args.chat_args)}
        chat = build_component(spec, None, "chat", ChatModel)
        return chat, {"client": "factory", **spec}  # type: ignore[return-value]
    litellm_chat = LiteLLMChatModel(
        args.model,
        api_base=args.api_base,
        api_key_env=args.api_key_env,
        timeout_seconds=args.timeout_seconds,
        seed=args.seed,
    )
    return litellm_chat, dict(litellm_chat.settings())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True, help="episode texts as JSONL")
    parser.add_argument("--probes", type=Path, help="probe results as JSONL, probe modes only")
    parser.add_argument("--examples", type=Path, help="examples as JSONL, few-shot modes only")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True, help="the JSON Schema of the model's answer")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--forbidden-terms", type=Path, help="terms no request may contain, one per line")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model", help="a litellm model string")
    model.add_argument("--chat-factory", help="package.module:function returning a ChatModel")
    parser.add_argument("--chat-args", default="{}", help="the factory's arguments as a JSON object")
    parser.add_argument("--api-base")
    parser.add_argument("--api-key-env", help="the environment variable holding the API key")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048, help="the token limit of each reply")
    parser.add_argument("--max-total-tokens", type=int, help="stop once the run's input and output tokens reach this")
    parser.add_argument("--max-usd", type=float, help="stop once the run's cost reaches this many dollars")
    args = parser.parse_args(argv)

    if (args.probes is not None) != is_probe_mode(args.mode):
        parser.error("--probes is given in the probe modes and only there")
    if (args.examples is not None) != is_fewshot_mode(args.mode):
        parser.error("--examples is given in the few-shot modes and only there")
    texts = texts_by_id(args.inputs)
    probes = texts_by_id(args.probes) if args.probes else {}
    unmatched = sorted(set(probes) - set(texts))
    if unmatched:
        raise ContractError(f"probe results for no input: {unmatched}")
    chat, settings = chat_model(args)
    run = DiagnosisRun(
        chat=chat,
        model_settings=settings,
        prompt=read_text(args.prompt),
        schema=AnswerSchema(read_text(args.schema)),
        mode=args.mode,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        examples=load_examples(args.examples) if args.examples else (),
        forbidden_terms=(
            tuple(line.strip() for line in read_text(args.forbidden_terms).splitlines() if line.strip())
            if args.forbidden_terms
            else ()
        ),
        max_total_tokens=args.max_total_tokens,
        max_usd=args.max_usd,
    )
    episodes = [Episode(episode_id, text, probes.get(episode_id)) for episode_id, text in texts.items()]
    summary = run.run(episodes, args.out)
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
