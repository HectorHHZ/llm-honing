"""Request one retrospective diagnosis from all the decisions in one game."""

from __future__ import annotations

import hashlib
import json

from .benchmark import DATA, FEATURES, TASK, Record, dataset, encode, stream

INSTRUCTIONS = (
    "Review this one complete NanoJev game record. Use only the record. Never use tools. "
    "There is no designated error. Decide whether a change is warranted (flag yes or no). "
    "Identify the earliest decision you believe would benefit from a different action. "
    "Return its row number as row and the better legal candidate index as alternative. "
    "Recommend the component to improve: harness for candidate descriptions or weights for learned scoring. "
    "Order three distinct temporary description edits in first, second, third. "
    "If no change is warranted, still give your best tentative suggestion with flag no. "
    "All indices start at zero. A line is row tick stream chosen | public state | reports in candidate order. "
    "M is movement and S is shooting. For restricted movement the final list maps indices to moves. "
    "Use the candidate index, not the mapped move. A four-digit report gives progress 0-6, aim 0-4, "
    "danger 0-2 (lower is better), hit opportunity 0-3. Reports may be inaccurate. The policy "
    "takes the first maximum of learned scores. risk_first puts risk and attack quality first. "
    "safety describes danger as safety. Both change wording only.\n"
)


def prompt(episode: Record) -> str:
    game = episode["game"]
    rules = (DATA / "diagnose.txt").read_text().splitlines()
    lines = [INSTRUCTIONS + rules[2 if game == "tank" else 3], TASK[game], f"Difficulty {episode['hard']}"]
    for i, step in enumerate(episode["trace"]):
        tick, ids, chosen, state = step
        kind = "M" if stream(game, step)[0] == "motion" else "S"
        reports = " ".join("".join(map(str, FEATURES[k])) for k in ids)
        lines.append(f"{i} {tick} {kind} {chosen} | {encode(state[:11] if game=='tank' else state)} | {reports}")
    return "\n".join(lines)


def jobs() -> list[Record]:
    schema = json.loads((DATA / "diagnose.json").read_text())
    for field in ("row", "alternative"):
        schema["properties"][field] = {"type": "string"}
        schema["required"].append(field)
    out = []
    for i, row in enumerate(dataset()):
        text = prompt(row["trajectory"])
        digest = hashlib.sha256(encode([text, schema]).encode()).hexdigest()
        out.append({"batch": i, "prompt": text, "schema": schema, "sha256": digest})
    return out


if __name__ == "__main__":
    for job in jobs():
        print(encode(job))
