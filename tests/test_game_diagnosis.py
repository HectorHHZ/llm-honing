"""Exercise the blind interface, counterfactual replay and both native engines."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
from scripts.system2.game_diagnosis import issac, judge, replay
from scripts.system2.game_diagnosis.__main__ import main
from scripts.system2.game_diagnosis.benchmark import DATA, dataset, encode, indexed, records, requests
from scripts.system2.game_diagnosis.pipeline import diagnose, score, success, validate_answer

ANSWER = {"flag": "no", "part": "weights", "first": "path", "second": "aim", "third": "danger"}


@pytest.mark.unit
def test_blinding_and_controls() -> None:
    jobs = requests()
    assert len(jobs) == 288
    assert len({j["prompt"].rsplit("\n", 1)[0] for j in jobs}) == 1
    for j in jobs:
        payload = json.loads(j["prompt"].rsplit("\n", 1)[1])
        assert set(payload) == {"game", "instruction", "difficulty", "focus", "actions", "samples", "decisions"}
        focus = payload["focus"]
        assert set(focus) == {"chosen", "reports", "stream", "tick", "state"}
        assert 0 <= focus["chosen"] < len(focus["reports"])
        assert 1 <= len(payload["samples"]) <= 13
    counts = Counter((r["trajectory"]["game"], r["label"]) for r in dataset())
    assert len(counts) == 6 and set(counts.values()) == {48}


@pytest.mark.unit
def test_ties_and_repeated_reports() -> None:
    assert score([9999.0, -9999.0], [0, 0, 1], 1) == {"action": 0, "p": 0.5}


@pytest.mark.unit
def test_gain_can_pass_without_recovering_the_action() -> None:
    table = [3.0, 0.0, 2.0]
    variants = {"aim": [0, 2], "path": [0, 1], "danger": [0, 2]}
    result = diagnose(table, [0, 1], 1, variants, list(variants))
    assert result["best"] == "aim" and result["replay"] == "harness"
    assert result["trials"]["aim"]["action"] == 0
    assert diagnose(table, [0, 1], 1, variants, list(variants), result["gain"])["replay"] == "weights"
    row = {"label": "weights", "target": 1, "after_h": 0, "after_w": 1, "restored_h": 0}
    assert not success(row, "harness")
    assert success(row, "weights")
    assert not success({**row, "label": "none"}, "weights")


@pytest.mark.unit
@pytest.mark.parametrize("change", [{"part": "none"}, {"flag": "unknown"}, {"extra": 0}, {"third": "path"}])
def test_invalid_answer(change: dict) -> None:
    with pytest.raises(ValueError):
        validate_answer({**ANSWER, **change})


@pytest.mark.unit
def test_state_and_prefix_must_match() -> None:
    row = {"win": 1, "trace": [[0, [1, 2], 0, []], [0, [1, 2], 0, []]], "state_key": "a"}
    with pytest.raises(ValueError, match="State mismatch"):
        replay.align({**row, "state_key": "b"}, row, 1, True)
    with pytest.raises(ValueError, match="Earlier divergence"):
        replay.align({**row, "trace": [[0, [1, 2], 1, []]]}, row, 1, True)


@pytest.mark.unit
def test_issac_motion_and_shooting_share_a_state() -> None:
    meta = records(DATA / "index.jsonl")
    events = records(DATA / "events.jsonl")
    rows = dataset()
    i = next(i for i, m in enumerate(meta) if m["profile"].startswith("issac") and len(events[i]["original"]) == 5)
    m = meta[i]
    _, hard, family, side = m["profile"].split("-")
    weights = indexed("policies.jsonl.gz", "key")[replay.policy(m["profile"])]["table"]

    def inspect(at: int) -> dict:
        return issac.run(m["seed"], int(hard), int(family) if side == "a" else 0, 0, weights, log=True, inspect_at=at)

    shot = inspect(m["at"])
    move = inspect(m["at"] - 1)
    assert shot["trace"] == move["trace"] == rows[i]["trajectory"]["trace"]
    assert shot["state_key"] == move["state_key"] == events[i]["state_key"]
    assert shot["variants"] == events[i]["variants"]
    assert len(move["variants"]["aim"]) == 9
    with pytest.raises(ValueError, match="nonnegative"):
        inspect(-1)


@pytest.mark.functional
def test_live_adapter_and_offline_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from honing.core import ChatReply

    calls = []

    class Fake:
        def complete(self, messages, **kwargs):
            calls.append(messages[1].content)
            return ChatReply(encode(ANSWER), 123, 45)

    monkeypatch.setattr(judge, "LiteLLMChatModel", lambda *args, **kwargs: Fake())
    out = tmp_path / "answers.jsonl"
    cmd = ["--model", "fake", "--out", str(out)]
    judge.main(cmd)
    judge.main(cmd)
    assert len(calls) == 288
    main(["score", "--answers", str(out)])
    scores = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert scores[0]["fixed"] == scores[0]["weights_fixed"] == 96
    assert scores[0]["flagged_fixed"] == scores[0]["false_flags"] == 0
    assert scores[1]["compensated"] <= scores[1]["weights_fixed"]
    with pytest.raises(ValueError, match="different model"):
        judge.main([*cmd, "--model", "different"])
    out.write_text("".join(reversed(out.read_text().splitlines(True))))
    with pytest.raises(ValueError, match="reordered"):
        main(["score", "--answers", str(out)])
    out.write_text("")
    with pytest.raises(ValueError, match="one answer"):
        main(["score", "--answers", str(out)])


@pytest.mark.functional
def test_cli_exports_blind_prompts(capsys: pytest.CaptureFixture[str]) -> None:
    main(["requests"])
    assert [json.loads(s) for s in capsys.readouterr().out.splitlines()] == requests()
    with pytest.raises(SystemExit):
        main(["score"])


@pytest.mark.integration
def test_rebuild_with_native_engines(capsys: pytest.CaptureFixture[str]) -> None:
    if not shutil.which("node"):
        pytest.skip("Tank War needs Node.js")
    main(["build"])
    rebuilt = capsys.readouterr().out
    main(["dataset"])
    assert rebuilt == capsys.readouterr().out


@pytest.mark.unit
def test_cluster_interval_preserves_pairs() -> None:
    from scripts.system2.game_diagnosis.interval import comparison

    rows = [
        {
            "seed": s,
            "game": "tank",
            "record": "harness",
            "replay": "weights",
            "label": label,
            "target": 0,
            "after_h": 1,
            "after_w": int(label == "harness"),
        }
        for label in ("harness", "weights")
        for s in range(3)
    ]
    report = comparison(rows, "tank", 100)
    assert report["gained"] == 3 and report["lost"] == 0
    assert report["delta"] == report["lower"] == report["upper"] == 0.5
    with pytest.raises(ValueError, match="paired"):
        comparison(rows[:-1], "tank")


@pytest.mark.functional
@pytest.mark.parametrize("bank", ["codex", "api"])
def test_reproduce_published_scores(bank: str, capsys: pytest.CaptureFixture[str]) -> None:
    main(["verify", "--bank", bank])
    assert "288 judgments" in capsys.readouterr().out
    main(["decisions", "--bank", bank])
    cases = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert len(cases) == 288
    assert all(len(row["trials"]) == 3 for row in cases)
    assert all((row["after_w"] == row["target"]) == (row["label"] != "harness") for row in cases)
    main(["interval", "--bank", bank])
    report = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert [r["seeds"] for r in report] == [96, 48, 48]
    assert report[0]["gained"] == report[1]["gained"] + report[2]["gained"]


@pytest.mark.unit
def test_matched_rules_and_ties() -> None:
    from scripts.system2.game_diagnosis.ablation import measure, rules

    assert measure([999.0, 999.0], 1) == {"action": 0, "rank": 2, "p": 0.5}
    values = {"current": [2, 1, 0], "path": [2, 1, 0], "aim": [1, 0, 0.9], "danger": [1, 0, 0.9]}
    chosen = rules(values, 2, {**ANSWER, "part": "harness"})
    assert chosen == {"first": "path", "direct": "aim", "prob": "aim", "rank": "aim", "top1": "sft"}
    values.update(current=[1, 0, 0.999], danger=[1, 0, 1.001])
    selected = rules(values, 2, ANSWER)
    assert selected["direct"] == selected["prob"] == "sft"
    assert selected["top1"] == selected["rank"] == "danger"


@pytest.mark.unit
def test_predecision_inputs() -> None:
    from scripts.system2.game_diagnosis.ablation import prompts

    tasks, mapping = prompts()
    assert len(mapping) == 288 and len(tasks) == 427
    for pair in mapping:
        prompt = tasks[pair["labeler"]]["prompt"]
        obs = json.loads(prompt.splitlines()[-1])
        assert set(obs) == {"difficulty", "instruction", "prior", "focus"}
        assert set(obs["focus"]) == {"reports", "stream", "tick", "state"}
        assert all(x[0] < obs["focus"]["tick"] for x in obs["prior"])
        assert "Reference action" in tasks[pair["matched"]]["prompt"]


@pytest.mark.functional
@pytest.mark.parametrize("bank", ["codex", "api"])
def test_paired_rollouts(bank: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.system2.game_diagnosis import ablation

    monkeypatch.setattr("sys.argv", ["ablation", "verify", "--bank", bank])
    ablation.main()
    assert "512 new scenarios" in capsys.readouterr().out
    trials = ablation.rollout_bank(ablation.ROOT / "rollouts.jsonl")
    name, trial = next(iter(trials.items()))
    active = indexed("policies.jsonl.gz", "key")[replay.policy(name)]["table"]
    expected = iter(trial["wins"].values())

    def play(args: dict) -> list[dict]:
        assert len(args["table"]) == 420
        return [{"win": win} for win in next(expected)]

    assert ablation.replay_profile(play, name, active, trial) == 266
    rows = records(ablation.ROOT / "one_step.jsonl")
    assert len({x["batch"] for x in rows}) == 192
    assert sum(r["win"] for r in rows) == 33


@pytest.mark.unit
def test_bounds_on_native_drift() -> None:
    rows, events = dataset(), records(DATA / "events.jsonl")
    state = rows[43]["trajectory"]["trace"][0][3]
    state[2] = -180
    assert replay.validate_replay(rows, events) == rows
    state[2] = -179
    with pytest.raises(ValueError, match="Native replay mismatch"):
        replay.validate_replay(rows, events)
    events[0]["state_key"] = "f" * 64
    with pytest.raises(ValueError, match="Native state digest mismatch"):
        replay.validate_replay(rows, events)


@pytest.mark.unit
def test_new_scenarios_stay_in_their_block() -> None:
    from scripts.system2.game_diagnosis.paired import interval

    rows = [
        {
            "batch": i,
            "method": m,
            "game": "tank",
            "seed": i // 2,
            "block": str(i // 12),
            "new": 32 * int(m == "a" and i < 12),
        }
        for m in ("a", "b")
        for i in range(24)
    ]
    result = interval(rows, "tank", "a", "b", "new", 200)
    assert result["groups"] == 2 and result["delta"] == 0.5
    assert (result["lower"], result["upper"]) == (0, 1)
    with pytest.raises(ValueError, match="Missing paired"):
        interval(rows[1:], "tank", "a", "b", "new", 200)


@pytest.mark.integration
def test_single_override_in_both_engines() -> None:
    from scripts.system2.game_diagnosis import ablation, one_step

    if not shutil.which("node"):
        pytest.skip("Tank War needs Node.js")
    assert one_step.evaluate() == records(ablation.ROOT / "one_step.jsonl")


@pytest.mark.unit
def test_shot_override_keeps_move() -> None:
    assert issac._override(1, 2, 4, True, 5, 0) == (1, 0)
    assert issac._override(1, 2, 4, False, 5, 0) == (1, 2)
    assert issac._override(1, 2, 4, True, 4, 0) == (0, 2)
