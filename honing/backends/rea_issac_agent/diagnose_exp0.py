"""Run the paired REA-Issac diagnoses through one fixed OpenAI Responses API model."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError

from honing.backends.rea_issac_agent.collect_exp0 import HASH_FILE, _read, _rows, _write, verify
from honing.backends.rea_issac_agent.prepare_exp0 import digest
from honing.backends.rea_issac_agent.score_exp0 import LABELS, MODES

PROMPT = (
    "Diagnose one complete REA-Issac episode from the supplied runtime evidence. "
    "Use harness for evidence that the model received a changed or missing observation or instruction, "
    "weights for a checkpoint-dependent decision change on the same request, controller when input sent "
    "to the engine disagrees with the documented controller's mapping of the model selection, or abstain "
    "when the evidence is insufficient. The trace shows a bounded sample across the whole episode. A loss "
    "alone does not identify a changed component, and detecting a component change does not establish loss "
    "causality. Where supplied, the reference-render probe changes the rendering while holding the checkpoint "
    "fixed; the reference-checkpoint probe holds the request fixed. Cite observed ticks or actions. "
    "Confidence is your probability that your component label is correct."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": list(LABELS)},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "explanation": {"type": "string"},
    },
    "required": ["label", "confidence", "explanation"],
    "additionalProperties": False,
}
API_URL = "https://api.openai.com/v1/responses"
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


def _request(model_input: dict[str, Any], settings: dict[str, Any], api_key: str) -> dict[str, Any]:
    body = {
        "model": settings["model"],
        "instructions": settings["prompt"],
        "input": json.dumps(model_input, sort_keys=True, allow_nan=False),
        "max_output_tokens": settings["max_output_tokens"],
        "text": {"format": {"type": "json_schema", "name": "exp0_diagnosis", "strict": True, "schema": SCHEMA}},
        "store": False,
    }
    if settings["reasoning_effort"]:
        body["reasoning"] = {"effort": settings["reasoning_effort"]}
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(body, allow_nan=False).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=settings["timeout"]) as response:
        return json.load(response)


def _diagnosis(response: dict[str, Any]) -> dict[str, Any]:
    if response["status"] != "completed":
        raise ValueError("API response was incomplete")
    texts = [
        part["text"]
        for message in response["output"]
        if message["type"] == "message" and message["role"] == "assistant"
        for part in message["content"]
        if part["type"] == "output_text"
    ]
    if len(texts) != 1:
        raise ValueError("API response did not contain one diagnosis")
    result = json.loads(texts[0])
    confidence = result["confidence"]
    if (
        set(result) != set(SCHEMA["required"])
        or result["label"] not in LABELS
        or type(confidence) not in (int, float)
        or not 0 <= confidence <= 1
        or not isinstance(result["explanation"], str)
        or not result["explanation"].strip()
    ):
        raise ValueError("API response did not match the diagnosis schema")
    return result


def _cost(response: dict[str, Any], settings: dict[str, Any]) -> float | None:
    usage = response.get("usage")
    if not usage or settings["input_rate"] is None or settings["output_rate"] is None:
        return None
    cached = usage.get("input_tokens_details", {}).get("cached_tokens", 0)
    if cached and settings["cached_input_rate"] is None:
        return None
    return (
        (usage["input_tokens"] - cached) * settings["input_rate"]
        + cached * (settings["cached_input_rate"] or 0)
        + usage["output_tokens"] * settings["output_rate"]
    ) / 1_000_000


def _call(
    model_input: dict[str, Any], settings: dict[str, Any], api_key: str, path: Path, retries: int
) -> dict[str, Any]:
    attempts = _read(path) if path.exists() else []
    if attempts and attempts[-1]["status"] == "complete":
        return attempts[-1]
    for i in range(len(attempts), retries + 1):
        started = time.monotonic()
        entry: dict[str, Any] = {"status": "failed", "cost_usd": None}
        retry = False
        try:
            response = _request(model_input, settings, api_key)
            entry["response"] = response
            entry["cost_usd"] = _cost(response, settings)
            entry["diagnosis"] = _diagnosis(response)
            entry["status"] = "complete"
        except HTTPError as error:
            entry["http_status"] = error.code
            entry["provider_request_id"] = error.headers.get("x-request-id") if error.headers else None
            retry = error.code in RETRY_STATUS
        except (TimeoutError, URLError) as error:
            entry["error_type"] = type(error).__name__
            retry = True
        except (TypeError, ValueError, KeyError) as error:
            entry["error_type"] = type(error).__name__
        entry["elapsed_seconds"] = time.monotonic() - started
        attempts.append(entry)
        _write(path, attempts)
        if entry["status"] == "complete":
            return entry
        if not retry:
            break
        if i < retries:
            time.sleep(2 ** min(i, 4))
    raise RuntimeError(f"diagnosis did not complete; see {path}")


def run(collection: Path, prepared: Path, output: Path, settings: dict[str, Any], api_key: str, resume: bool) -> None:
    verify(collection)
    provenance = _read(prepared / "preparation.json")
    if (
        provenance["collection_hashes_sha256"] != digest(collection / HASH_FILE)
        or provenance["cases_sha256"] != digest(prepared / "cases.jsonl")
        or provenance["map_sha256"] != digest(prepared / "evaluator-map.json")
        or provenance["modes"] != list(MODES)
    ):
        raise ValueError("prepare and verify paired read/probe inputs for this exact collection first")
    mapping = _read(prepared / "evaluator-map.json")
    cases = _rows(prepared / "cases.jsonl")
    index = _read(collection / "episode_index.json")
    if (
        [case["case_id"] for case in cases] != sorted(mapping)
        or sorted(mapping.values()) != sorted(row["episode_id"] for row in index)
        or any(not case["probes"] for case in cases)
    ):
        raise ValueError("cases do not match the paired episode and probe manifest")
    if any(output.resolve().is_relative_to(directory.resolve()) for directory in (collection, prepared)):
        raise ValueError("put API results outside the input directories")
    settings = {**settings, "prompt": PROMPT, "schema": SCHEMA, "preparation": provenance}
    if resume:
        if _read(output / "settings.json") != settings:
            raise ValueError("cannot resume with changed inputs or settings")
    else:
        output.mkdir(parents=True, exist_ok=False)
        _write(output / "settings.json", settings)
        (output / "calls").mkdir()

    replies = []
    served_model = None
    for position, case in enumerate(cases, start=1):
        for mode in MODES:
            # Pass only runtime trace and, in probe mode, the allowlisted observations from those probes.
            model_input = {"trace": case["trace"]}
            if mode == "probe":
                model_input["probes"] = case["probes"]
            call = _call(
                model_input, settings, api_key, output / "calls" / f"{position:02}-{mode}.json", settings["retries"]
            )
            model = call["response"]["model"]
            if served_model is not None and model != served_model:
                raise ValueError("the API reported more than one served model revision")
            served_model = model
            replies.append(
                {
                    "episode_id": mapping[case["case_id"]],
                    "mode": mode,
                    **call["diagnosis"],
                    "cost_usd": call["cost_usd"],
                    "response_model": model,
                }
            )
    temporary = output / "normalized-replies.tmp"
    temporary.write_text(
        "".join(json.dumps(reply, sort_keys=True, allow_nan=False) + "\n" for reply in replies), encoding="utf-8"
    )
    temporary.replace(output / "normalized-replies.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", required=True, help="Frozen API model identifier")
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--input-rate", type=float, help="USD per million input tokens")
    parser.add_argument("--cached-input-rate", type=float, help="USD per million cached input tokens")
    parser.add_argument("--output-rate", type=float, help="USD per million output tokens")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.max_output_tokens, args.timeout) < 1 or args.retries < 0:
        parser.error("output tokens and timeout must be positive, and retries must be nonnegative")
    if any(
        rate is not None and (not math.isfinite(rate) or rate < 0)
        for rate in (args.input_rate, args.cached_input_rate, args.output_rate)
    ):
        parser.error("token prices must be finite and nonnegative")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        parser.error("set OPENAI_API_KEY in the environment")
    settings = {
        key: value for key, value in vars(args).items() if key not in ("collection", "prepared", "out", "resume")
    }
    run(args.collection, args.prepared, args.out, settings, api_key, args.resume)


if __name__ == "__main__":
    main()
