"""Offline regression tests for the two-game diagnosis benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.system2.game_diagnosis import issac
from scripts.system2.game_diagnosis.__main__ import main
from scripts.system2.game_diagnosis.benchmark import GAMES, MODES, encode, escalate, indexed, probes
from scripts.system2.game_diagnosis.pipeline import Benchmark, predictions
from scripts.system2.game_diagnosis.replay import arguments, check_gate, verify_profile


@pytest.mark.unit
def test_scheduler_boundary_does_not_need_weight_results() -> None:
    v = {"current": {"wins": 4}, "GEPA": {"wins": 3}, "Meta": {"wins": 5}}
    assert escalate(v)
    assert probes("Adaptive", v, {}) == ("GEPA", "Meta", "SFT", "GRPO")
    v["Meta"]["wins"] = 6
    assert probes("Adaptive", v, {}) == ("GEPA", "Meta")
    with pytest.raises(ValueError, match="Invalid plan"):
        probes("Full", v, {"H": "SFT", "W": "GRPO"})


@pytest.mark.unit
@pytest.mark.parametrize("bank", ["codex", "api"])
def test_only_validation_evidence_changes(bank: str) -> None:
    bench = Benchmark(bank)
    original = [json.loads(x["prompt"].splitlines()[-1]) for x in bench.requests("Pure")]
    for mode in ("plan", *MODES):
        requests = list(bench.requests(mode))
        assert len(requests) == 96
        for r in requests:
            payload = json.loads(r["prompt"].splitlines()[-1])
            for game in GAMES:
                t = payload[game]
                assert t["record"] == original[r["batch"]][game]["record"]
                assert set(t["record"]) == {
                    "game",
                    "instruction",
                    "difficulty",
                    "outcome",
                    "decisions",
                    "samples",
                    "actions",
                }
                assert set(t) == {"record", "validation"}
                assert 1 <= len(t["record"]["samples"]) <= 13
                if mode in {"plan", "Pure"}:
                    assert t["validation"] is None
                else:
                    for evidence in t["validation"].values():
                        assert set(evidence) <= {"wins", "n", "score", "edit"}
                        assert evidence["n"] == 20


@pytest.mark.unit
def test_diagnosis_and_repair_are_scored_separately() -> None:
    b = Benchmark("codex")
    sample = next(x for x in b.decisions("All4") if x["row"] == 17)
    assert (sample["correct"], sample["added"], sample["lost"], sample["success"]) == (0, 12, 3, 1)
    invalid = {0: {g: {"cause": "weights", "repair": "controller"} for g in GAMES}}
    with pytest.raises(ValueError, match="Unknown diagnosis"):
        next(b.decisions("H", invalid))
    assert all(r["correct"] is None for r in b.decisions("DirectH"))


@pytest.mark.unit
def test_gate_and_holdout_checks() -> None:
    b = Benchmark("codex")
    profile = b.profile(0)
    key = profile["profile"]
    split = indexed("seeds.jsonl", "block")[key.rsplit("-", 1)[0]]

    def play(name: str, seeds: list[int], method: str, log: bool) -> list[dict]:
        assert name == key and not log
        if seeds == split["val"]:
            v = profile["validation"][method]
            return [{"score": v["score"], "win": int(i < v["wins"])} for i in range(20)]
        if seeds == split["gate"]:
            return [
                {"win": w, "score": s}
                for w, s in zip(profile["gate"][method], profile["gate_score"][method], strict=True)
            ]
        assert seeds == split["test"]
        side = next(k for k, v in profile["locked"].items() if v == method) if method != "current" else "current"
        return [{"win": w} for w in profile["test"][side]]

    verify_profile(key, profile, split, play)
    profile["locked"]["weights"] = "GEPA"
    with pytest.raises(ValueError, match="Selection mismatch"):
        check_gate(profile)


@pytest.mark.unit
def test_issac_reproduces_selected_trajectory() -> None:
    b = Benchmark("codex")
    policies = indexed("policies.jsonl.gz", "key")
    i = next(i for i, r in enumerate(b.rows) if r["trajectory"]["game"] == "issac")
    profile = b.profile(i)
    for m in ("current", "clean", "Meta", "SFT", "GEPA"):
        args = arguments(profile["profile"], m, profile["edits"], policies, "fit")
        episode = issac.run(b.index[i]["seed"], log=True, **args)
        if m == "current":
            assert episode["trace"] == b.rows[i]["trajectory"]["trace"]
        elif m == "clean":
            assert episode["win"] == 1


@pytest.mark.functional
def test_custom_answers_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    b = Benchmark("api")
    answers = tmp_path / "answers.jsonl"

    def write(mode: str) -> None:
        answers.write_text(
            "".join(encode({"batch": r["batch"], "answer": r["votes"][mode]}) + "\n" for r in b.batches)
        )

    write("plan")
    main(["requests", "--mode", "Full", "--bank", "api", "--plans", str(answers)])
    assert [json.loads(r) for r in capsys.readouterr().out.splitlines()] == list(b.requests("Full"))
    write("Adaptive")
    main(["score", "--bank", "api", "--answers", str(answers)])
    score = json.loads(capsys.readouterr().out)
    assert (score["correct"], score["wins"], score["success"]) == (98, 2995, 58)
    answers.write_text(answers.read_text() * 2)
    with pytest.raises(ValueError, match="96 batches"):
        predictions(answers)


@pytest.mark.functional
@pytest.mark.parametrize(("bank", "expected"), [("codex", (134, 4415, 91, 17)), ("api", (98, 2995, 58, 22))])
def test_results(bank: str, expected: tuple[int, ...], capsys: pytest.CaptureFixture[str]) -> None:
    main(["verify", "--bank", bank])
    assert "1152 judgments" in capsys.readouterr().out
    main(["results", "--bank", bank])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    row = next(r for r in rows if r["game"] == "both" and r["method"] == "Adaptive")
    assert tuple(row[k] for k in ("correct", "wins", "success", "escalated_profiles")) == expected
    assert all(x["cases"] == 96 for x in rows if x["game"] != "both")


@pytest.mark.functional
def test_judge_resumes_and_sends_no_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.system2.game_diagnosis import judge
    from scripts.system2.game_diagnosis.benchmark import GAMES

    from honing.core import ChatReply

    calls = []

    class Fake:
        def complete(self, messages, **kwargs):
            calls.append(messages[1].content)
            reply = {g: {"cause": "weights", "repair": "harness", "confidence": 0.7, "reason": "Test."} for g in GAMES}
            return ChatReply(encode(reply), 123, 45)

    monkeypatch.setattr(judge, "LiteLLMChatModel", lambda *args, **kwargs: Fake())
    out = tmp_path / "answers.jsonl"
    cmd = ["--model", "fake", "--out", str(out)]
    judge.main(cmd)
    judge.main(cmd)
    assert len(calls) == 96
    assert all('"label"' not in s and '"test"' not in s for s in calls)
    assert len(predictions(out)) == 96
    with pytest.raises(ValueError, match="different model"):
        judge.main([*cmd, "--mode", "Pure"])


@pytest.mark.integration
def test_rebuild_with_native_engines(capsys: pytest.CaptureFixture[str]) -> None:
    import shutil

    if not shutil.which("node"):
        pytest.skip("Tank War needs Node.js")
    main(["build"])
    rebuilt = capsys.readouterr().out
    main(["dataset"])
    assert rebuilt == capsys.readouterr().out


@pytest.mark.unit
@pytest.mark.parametrize(("bank", "expected"), [("codex", 2600), ("api", 2800)])
def test_adaptive_probe_count_and_results(bank: str, expected: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import contextmanager

    from scripts.system2.game_diagnosis import replay
    from scripts.system2.game_diagnosis.benchmark import DATA, records

    benchmark = Benchmark(bank)
    assert list(benchmark.summary()) == records(DATA.parent / "results" / f"{bank}.jsonl")

    @contextmanager
    def fake_engine(game, profiles, policies):
        def play(profile, seeds, method, log):
            assert profile.startswith(game)
            v = profiles[profile]["validation"]
            if method in {"SFT", "GRPO"}:
                assert escalate(v)
            return [{"win": int(i < v[method]["wins"])} for i, _ in enumerate(seeds)]

        yield play

    monkeypatch.setattr(replay, "engine", fake_engine)
    assert replay.adaptive_validation(bank) == expected
