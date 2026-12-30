"""Exercise the scheduler through the same path as the released data."""

import gzip
import json

import pytest
from scripts.system2.game_diagnosis.autonomous.__main__ import main
from scripts.system2.game_diagnosis.autonomous.campaign import BANK_FLOPS, menu, replay, score, select


def trial() -> dict:
    def candidate(node, flops, win):
        return {"node": node, "probe": [win] * 12, "score": float(win), "gate": [win] * 12, "flops": flops}

    def bank(parent):
        arms = {
            "Frozen": candidate(parent, 0, 0),
            "WSP": candidate("old", 901120, 0),
            "SFT": candidate("new", 14421120, 1),
            "GRPO": candidate("new", 7365120, 1),
            "Meta": candidate("old", 0, 0),
        }
        return {"arms": arms, "training": [0] * 6, "parent": parent, "Full": "weights", "Pure": "harness"}

    stages = []
    for i in range(4):
        start = i * 30
        single = {"node": "new", "parent": "old", "flops": (i + 1) * BANK_FLOPS}
        stages.append(
            {
                "banks": {p: bank(p) for p in ("old", "new")},
                "OneShot": single,
                "Pooled": single,
                "train": list(range(start, start + 6)),
                "probe": list(range(start + 6, start + 18)),
                "gate": list(range(start + 18, start + 30)),
            }
        )
    return {
        "profile": "game",
        "root": "old",
        "seeds": list(range(120, 144)),
        "stages": stages,
        "tests": {"old": [0] * 24, "new": [1] * 24},
    }


@pytest.mark.unit
def test_menu_and_priority():
    assert menu("Pure", []) == []
    assert menu("Full", []) == ["GEPA", "Meta", "WSP"]
    assert menu("W", ["WSP"]) == ["SFT"]
    assert menu("Full", ["Meta", "SFT", "WSP"]) == ["GEPA", "GRPO"]
    values = {k: {"count": 0, "score": 0} for k in ("Frozen", "WSP", "SFT", "GRPO")}
    assert select("Weights", 1, values, []) == "WSP"
    values["GRPO"]["score"] = 0.3
    assert select("Weights", 1, values, []) == "GRPO"
    values["SFT"]["count"] = 1
    assert select("Weights", 1, values, []) == "SFT"
    assert select("Threshold", 1, values, [1, 0, 0, 0, 0], "weights") == "GRPO"
    with pytest.raises(ValueError, match="component"):
        select("Diagnosed", 1, values, [])


@pytest.mark.unit
def test_campaign_guardrails(tmp_path):
    p = trial()
    assert score(p)["Alternating"] == [0, 0, 24, 24, 24]
    p["tests"]["new"] = [0] * 24
    assert score(p)["Diagnosed"] == [0] * 5
    for key, val, reason in [
        ("probe", [0] * 12, "Overlapping"),
        ("gate", p["seeds"][:12], "Overlapping"),
        ("OneShot", {"parent": "old", "flops": 0}, "tolerance"),
    ]:
        item = trial()
        item["stages"][0][key] = val
        with pytest.raises(ValueError, match=reason):
            score(item)
    arm = p["stages"][0]["banks"]["old"]["arms"]["WSP"]
    arm["flops"] += 1
    with pytest.raises(ValueError, match="budget"):
        score(p)
    file = tmp_path / "bad.gz"
    file.write_bytes(gzip.compress(json.dumps([p, p]).encode()))
    with pytest.raises(ValueError, match="duplicate"):
        replay(file)


@pytest.mark.functional
def test_campaign_command(tmp_path, capsys):
    file = tmp_path / "campaign.json.gz"
    file.write_bytes(gzip.compress(json.dumps([trial()]).encode()))
    main(["campaign", str(file)])
    output = json.loads(capsys.readouterr().out)
    assert output["episodes_per_round"] == 24
    assert output["wins"]["Diagnosed"] == [0, 24, 24, 24, 24]
    assert output["wins"]["Prompt"] == [0] * 5


@pytest.mark.unit
def test_ordered_requests(tmp_path):
    import hashlib

    from scripts.system2.game_diagnosis.autonomous.ordered import audit, check, request
    from scripts.system2.game_diagnosis.benchmark import encode

    cases = {"X": {"profile": "game", "record": {"step": 0}, "label": "weights"}}
    bank = {"game": {"current": 0, "WSP": 1}}
    runs = {}
    for m in ("Pure", "H", "W", "Full"):
        calls = []
        used = []
        for action in (["WSP", "weights"] if m in ("Full", "W") else ["weights"]):
            text, schema = request("p", m, {"X": used}, cases, bank)
            assert "profile" not in text
            sha = hashlib.sha256(encode([text, schema, "judge"]).encode()).hexdigest()
            calls.append(
                {
                    "sha": sha,
                    "model": "judge",
                    "answer": {"X": action},
                    "usage": {"input_tokens": 2, "output_tokens": 1},
                }
            )
            used.append(action)
        runs[m] = {"a": calls}
    file = tmp_path / "pilot.gz"
    file.write_bytes(
        gzip.compress(encode({"cases": {"a": cases}, "bank": bank, "prompt": "p", "runs": runs}).encode())
    )
    assert audit(file)["W"] == {"correct": 1, "total": 1, "probes": 1, "tokens": 6}
    runs["W"]["a"][0]["answer"]["X"] = "SFT"
    with pytest.raises(ValueError, match="Unavailable"):
        check("p", "W", cases, bank, runs["W"]["a"])
    cases["X"]["record"]["label"] = "weights"
    with pytest.raises(ValueError, match="Evaluator"):
        request("p", "Pure", {"X": []}, cases, bank)
