"""Regression checks for the Exp 0 episode accounting and offline evaluator."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.error import HTTPError

from honing.backends.rea_issac.catalog import OPTIONS, action_for
from honing.backends.rea_issac.harness import parse_harness, seed_harness
from honing.backends.rea_issac.model import make_request
from honing.backends.rea_issac.scenarios import ReaIssacScenario
from honing.backends.rea_issac_agent.collect_exp0 import (
    FAULT_WEIGHTS,
    FAULTS,
    FORMAT,
    HASH_FILE,
    PACKAGE,
    SEEDS,
    _files,
    _index,
    _read,
    _write,
    cleared_combat_room,
    verify,
)
from honing.backends.rea_issac_agent.controller import AgentController
from honing.backends.rea_issac_agent.diagnose_exp0 import run
from honing.backends.rea_issac_agent.faults import verify_clean_baseline
from honing.backends.rea_issac_agent.prepare_exp0 import prepare, write_rows
from honing.backends.rea_issac_agent.release_exp0 import reproduce, stage
from honing.backends.rea_issac_agent.score_exp0 import MODES, score
from integrations.rea_issac.engine import Engine


def _attempts() -> list[dict[str, Any]]:
    return [
        {
            "episode_id": f"rea-issac-s{seed}-{arm}",
            "seed": seed,
            "arm": arm,
            "path": f"attempts/s{seed}-{arm}",
            "weights_sha256": "test-weights",
            "harness_spec_id": "test-spec",
            "outcome": {"success": arm == "no_injection" or seed == SEEDS[0]},
            "status": "eligible",
        }
        for seed in SEEDS
        for arm in FAULTS
    ]


def _preflight(output: Path, combat: bool = True) -> Path:
    run = output / "preflight_attempts" / "1"
    run.mkdir(parents=True)
    result = {"kills": int(combat), "rooms_cleared": 1 + int(combat)}
    _write(run / "result.json", result)
    write_rows(
        run / "steps.jsonl",
        [
            {"observation": {"room": {"id": "start"}, "events": []}},
            {
                "observation": {
                    "room": {"id": "combat" if combat else "start"},
                    "events": [{"kind": "clear", "room": "combat" if combat else "start"}],
                }
            },
        ],
    )
    _write(output / "preflight_receipt.json", {"passed": True, "path": "preflight_attempts/1", "outcome": result})
    return run


def _fake_reply(sha: str, request: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    choices = {"move": "E" if sha == FAULT_WEIGHTS else "N", "shoot": "NONE", "bomb": "NO"}
    action = action_for(choices)
    probabilities = {
        key: {"choice": choices[key], "probabilities": {option: float(choices[key] == option) for option in options}}
        for key, options in OPTIONS.items()
    }
    return action, {"id": request["id"], "answers": probabilities}


class CollectionTests(unittest.TestCase):
    def test_fixed_groups_keep_the_four_arms_and_prefer_injected_failures(self) -> None:
        index = _index(_attempts())
        self.assertEqual(len(index), 40)
        self.assertEqual({row["seed"] for row in index}, set(SEEDS[1:11]))
        self.assertEqual({row["annotation_status"] for row in index}, {"control", "verified_component"})
        self.assertEqual({row["whole_episode_effect_status"] for row in index}, {"untested", "not_applicable"})
        self.assertTrue(all(row["paired_clean_outcome"]["success"] for row in index))

    def test_incomplete_group_cannot_fill_the_quota(self) -> None:
        attempts = _attempts()
        for row in attempts:
            if row["seed"] in SEEDS[:3] and row["arm"] == "controller":
                row["status"] = "excluded"
        with self.assertRaisesRegex(ValueError, "only 9 of 10"):
            _index(attempts)

    def test_verify_detects_changed_evidence_bytes(self) -> None:
        attempts = _attempts()
        index = _index(attempts)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            _write(output / "protocol.json", {"format": FORMAT})
            _preflight(output)
            _write(output / "attempts.json", attempts)
            _write(output / "episode_index.json", index)
            _write(
                output / "split_manifest.json",
                {"v0-development-evaluation": sorted(row["episode_id"] for row in index)},
            )
            for row in index:
                run = output / row["path"]
                run.mkdir(parents=True)
                _write(
                    run / "manifest.json",
                    {
                        "scenario": {"seed": row["seed"]},
                        "spec_id": row["harness_spec_id"],
                        "policy_checksum": row["weights_sha256"],
                        "model": {
                            "metadata": {"revision": row["weights_sha256"], "weightsSha256": row["weights_sha256"]}
                        },
                    },
                )
                _write(run / "result.json", row["outcome"])
                _write(
                    run / "component_evidence.json",
                    {"audit": {"verified": True}, "identity": {"passed": True}, "component_effect": True},
                )
            _write(output / HASH_FILE, _files(output))
            receipt = verify(output)
            self.assertEqual(receipt["components"], dict.fromkeys(FAULTS, 10))
            manifest_path = output / index[0]["path"] / "manifest.json"
            manifest = _read(manifest_path)
            _write(manifest_path, {**manifest, "model": {"metadata": {"revision": "wrong", "weightsSha256": "wrong"}}})
            _write(output / HASH_FILE, _files(output))
            with self.assertRaisesRegex(ValueError, "did not attest"):
                verify(output)
            _write(manifest_path, manifest)
            _write(output / HASH_FILE, _files(output))
            _write(output / index[0]["path"] / "result.json", {"success": True, "changed": True})
            with self.assertRaisesRegex(ValueError, "hashes differ"):
                verify(output)

    def test_preflight_has_to_clear_a_combat_room(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            run = _preflight(output, combat=False)
            self.assertFalse(cleared_combat_room(run))
            _write(run / "result.json", {"kills": 1, "rooms_cleared": 1})
            self.assertFalse(cleared_combat_room(run))

    def test_scores_abstentions_and_keeps_false_positives_separate(self) -> None:
        index = _index(_attempts())
        replies = [
            {
                "episode_id": row["episode_id"],
                "mode": mode,
                "label": "abstain" if mode == "read" else row["verified_component"] or "weights",
            }
            for row in index
            for mode in MODES
        ]
        metrics = score(index, replies)
        self.assertEqual(metrics["read"]["component_accuracy"], 0)
        self.assertEqual(metrics["probe"]["component_accuracy"], 1)
        self.assertEqual(metrics["read"]["control_false_positive_rate"], 0)
        self.assertEqual(metrics["probe"]["control_false_positive_rate"], 1)
        self.assertIsNone(metrics["probe"]["total_cost_usd"])
        self.assertEqual(metrics["paired_probe_minus_read"]["reset_group_bootstrap_95"], [1, 1])
        with self.assertRaisesRegex(ValueError, "one saved diagnosis"):
            score(index, replies[:-1])

    def test_paired_diagnosis_and_fresh_offline_reproduction(self) -> None:
        frozen = verify_clean_baseline()
        clean_sha, mode = frozen["checkpoint_sha256"], frozen["controller_mode"]
        harness = parse_harness(seed_harness(PACKAGE))
        attempts = _attempts()
        for row in attempts:
            row["weights_sha256"] = FAULT_WEIGHTS if row["arm"] == "weights" else clean_sha
        index = _index(attempts)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            collection, prepared, diagnosis, release = (root / part for part in ("pool", "inputs", "api", "release"))
            collection.mkdir()
            _preflight(collection)
            _write(
                collection / "protocol.json",
                {
                    "format": FORMAT,
                    "clean_weights": clean_sha,
                    "fault_weights": FAULT_WEIGHTS,
                    "controller_mode": mode,
                    "code_commit": "0" * 40,
                },
            )
            _write(collection / "attempts.json", attempts)
            _write(collection / "episode_index.json", index)
            _write(
                collection / "split_manifest.json",
                {"v0-development-evaluation": sorted(row["episode_id"] for row in index)},
            )
            for row in index:
                output = collection / row["path"]
                output.mkdir(parents=True)
                scenario = ReaIssacScenario(row["seed"], 12, 3)
                observation = Engine(scenario.seed, scenario.max_ticks).observe()
                request = make_request(observation, scenario, harness, [])
                if row["arm"] == "harness":
                    request["questions"]["move"]["instructions"] = "The movement instruction has been altered."
                selected, raw = _fake_reply(row["weights_sha256"], request)
                applied, _ = AgentController(mode).apply(observation, selected)
                _write(
                    output / "manifest.json",
                    {
                        "scenario": scenario.record(),
                        "spec_id": row["harness_spec_id"],
                        "policy_checksum": row["weights_sha256"],
                        "model": {
                            "metadata": {"revision": row["weights_sha256"], "weightsSha256": row["weights_sha256"]}
                        },
                    },
                )
                _write(output / "result.json", row["outcome"])
                _write(
                    output / "component_evidence.json",
                    {"audit": {"verified": True}, "identity": {"passed": True}, "component_effect": True},
                )
                write_rows(output / "steps.jsonl", [{"observation": observation}, {"observation": observation}])
                write_rows(output / "decisions.jsonl", [{"request": request, "action": applied, "tick": 0}])
                write_rows(
                    output / "agent_decisions.jsonl",
                    [{"selected_action": selected, "executed_action": applied, "model_response": raw}],
                )
            _write(collection / HASH_FILE, _files(collection))

            class Endpoint:
                def __init__(self, url: str):
                    self.sha = FAULT_WEIGHTS if url.endswith("fault") else clean_sha

                def health(self) -> dict[str, Any]:
                    return {"metadata": {"revision": self.sha, "weightsSha256": self.sha}}

                def decide(self, request: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
                    return _fake_reply(self.sha, request)

            with patch("honing.backends.rea_issac_agent.prepare_exp0.DecisionClient", Endpoint):
                prepare(collection, prepared, "test/clean", "test/fault")
            cases = (prepared / "cases.jsonl").read_text()
            for field in ("verified_component", "controller_fault", "weights_sha256", '"seed"', "attempts/"):
                self.assertNotIn(field, cases)

            provider_calls = Counter()

            def openai(payload: dict[str, Any], _settings: dict[str, Any], _key: str) -> dict[str, Any]:
                self.assertEqual(set(payload) & {"case_id", "episode_id", "verified_component"}, set())
                provider_calls["total"] += 1
                if provider_calls["total"] == 1:
                    raise HTTPError("test", 429, "retry", {}, None)
                provider_calls["probe" if "probes" in payload else "read"] += 1
                return {
                    "model": "mock-model-1",
                    "status": "completed",
                    "usage": {"input_tokens": 100, "output_tokens": 10},
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": '{"label":"abstain","confidence":0.5,"explanation":"Insufficient evidence."}',
                                }
                            ],
                        }
                    ],
                }

            settings = {
                "model": "mock-model-1",
                "retries": 1,
                "input_rate": 1,
                "cached_input_rate": 0.5,
                "output_rate": 2,
            }
            with (
                patch("honing.backends.rea_issac_agent.diagnose_exp0._request", side_effect=openai),
                patch("honing.backends.rea_issac_agent.diagnose_exp0.time.sleep"),
            ):
                run(collection, prepared, diagnosis, settings, "test-key", resume=False)
                run(collection, prepared, diagnosis, settings, "test-key", resume=True)
            self.assertEqual(provider_calls, {"total": 81, "read": 40, "probe": 40})
            results = stage(collection, prepared, diagnosis, release)
            self.assertEqual(results, reproduce(release))
            self.assertEqual(results["api_usage"]["read"]["failed_attempts"], 1)
            self.assertEqual(results["scores"]["probe"]["abstentions"], 40)
            self.assertNotIn("test-key", (diagnosis / "settings.json").read_text())
            self.assertEqual(_read(release / "receipt.json")["diagnoser_model"], "mock-model-1")
