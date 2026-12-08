"""The frozen warm-up history (#180) and the always-cheapest baseline (#178), on scripted warm-ups."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from honing.backends.tank.e2e import _move
from honing.campaign import (
    AlternationScheduler,
    CheapestScheduler,
    RoundRobinScheduler,
    UCBScheduler,
    WarmupHistory,
    load_warmup,
    restore_scheduler,
)
from honing.campaign.baselines import (
    UCB1_C,
    Pull,
    cheapest_choice,
    cost_estimates,
    pull_from_line,
    shuffled_arms,
    tally,
)
from honing.campaign.cost import CampaignBudget
from honing.campaign.warmup import WARMUP_FORMAT, WARMUP_VERSION, WarmupPull
from honing.core import SCHEDULER_STATE_VERSION_KEY, CampaignRuleError, CampaignState, ContractError, MoveCost
from honing.e2e import schedulers
from honing.release import read_record
from tests.fakes.builder import build_campaign
from tests.test_baseline_schedulers import ARMS, CAMPAIGN_ARMS, NAMES, _drive

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/e2e"))
from check_equal_budget import problems as budget_problems  # noqa: E402
from make_warmup import main as make_warmup  # noqa: E402


@pytest.fixture(scope="module")
def head_state(tmp_path_factory: pytest.TempPathFactory) -> CampaignState:
    return build_campaign(tmp_path_factory.mktemp("head")).campaign.state()


Baseline = RoundRobinScheduler | AlternationScheduler | UCBScheduler | CheapestScheduler


def _cost(usd: float | None = 1.0, wall_seconds: float = 1.0) -> MoveCost:
    return MoveCost(usd=usd, wall_seconds=wall_seconds)


def _wp(
    arm: str, outcome: str = "published", gain: float = 0.0, usd: float | None = 1.0, start: str = "dev-1"
) -> WarmupPull:
    return WarmupPull(start, Pull(arm, outcome, gain, _cost(usd)))  # type: ignore[arg-type]


def _history(*pulls: WarmupPull, sha256: str = "0" * 64) -> WarmupHistory:
    starts = tuple(dict.fromkeys(pull.start for pull in pulls))
    return WarmupHistory(sha256=sha256, starts=starts, pulls=tuple(pulls))


def _costs(**usd: float) -> WarmupHistory:
    """One published pull per arm at the given dollars, gain 0."""
    return _history(*(_wp(arm, usd=value) for arm, value in usd.items()))


EVEN = dict.fromkeys(NAMES, 1.0)


def _published(arm: str, step: int) -> tuple[str, float, float]:
    return "published", 0.0, 1.0


def _document(pulls: list[dict[str, Any]], starts: list[str] | None = None, **extra: Any) -> dict[str, Any]:
    starts = starts if starts is not None else sorted({str(pull["start"]) for pull in pulls})
    return {"format": WARMUP_FORMAT, "version": WARMUP_VERSION, "starts": starts, "pulls": pulls, **extra}


def _pull_entry(arm: str, outcome: str = "published", gain: float = 0.0, usd: float | None = 1.0) -> dict[str, Any]:
    return {"start": "dev-1", "arm": arm, "outcome": outcome, "gain": gain, "cost": _cost(usd).to_record()}


def _write(path: Path, document: object) -> str:
    data = (json.dumps(document, indent=2) + "\n").encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _every_arm(arms: list[str] = NAMES) -> list[dict[str, Any]]:
    return [_pull_entry(arm, gain=0.1 * number, usd=1.0 + number) for number, arm in enumerate(arms)]


# ------------------------------------------------------------------ W: always-cheapest


@pytest.mark.unit
def test_cheapest_takes_the_arm_with_the_lowest_mean_warmup_cost(head_state: CampaignState) -> None:
    # gepa's ten cheap moves add up to the most money, but its mean is the lowest.
    warmup = _history(
        *(_wp("gepa", usd=0.1) for _ in range(10)),
        _wp("meta_harness", usd=0.5),
        _wp("sft", usd=0.3),
        _wp("grpo", usd=0.2),
        _wp("direction_edit", usd=0.15),
    )
    scheduler = CheapestScheduler(ARMS, warmup=warmup, seed=3)

    assert scheduler.estimates["gepa"] == pytest.approx(0.1)
    assert _drive(scheduler, head_state, _published, 4) == ["gepa"] * 4


@pytest.mark.unit
def test_cheapest_breaks_a_tie_by_the_seeded_order(head_state: CampaignState) -> None:
    warmup = _costs(gepa=0.1, sft=0.1, meta_harness=0.5, grpo=0.5, direction_edit=0.5)
    orders = {seed: shuffled_arms(ARMS, seed) for seed in range(30)}
    sft_first = next(seed for seed, order in orders.items() if order.index("sft") < order.index("gepa"))
    gepa_first = next(seed for seed, order in orders.items() if order.index("gepa") < order.index("sft"))

    for seed, expected in ((sft_first, "sft"), (gepa_first, "gepa")):
        assert _drive(CheapestScheduler(ARMS, warmup=warmup, seed=seed), head_state, _published, 1) == [expected]


@pytest.mark.unit
def test_cheapest_passes_over_an_exhausted_arm_and_stops_with_none_left(head_state: CampaignState) -> None:
    warmup = _costs(gepa=0.1, sft=0.2, meta_harness=0.3, grpo=0.4, direction_edit=0.5)

    def exhausted(arm: str, step: int) -> tuple[str, float, float]:
        return "exhausted", 0.0, 1.0

    chosen = _drive(CheapestScheduler(ARMS, warmup=warmup), head_state, exhausted, 10)

    assert chosen == ["gepa", "sft", "meta_harness", "grpo", "direction_edit"]


@pytest.mark.unit
def test_cheapest_refuses_an_arm_with_no_cost_observation_or_unknown_dollars() -> None:
    no_scored = {**tally([], NAMES), **tally([Pull("gepa", "infrastructure", 0.0, _cost())], ["gepa"])}
    with pytest.raises(ContractError, match="no warm-up pull that ran"):
        cost_estimates(no_scored)
    unknown = _history(*(_wp(arm, usd=None if arm == "sft" else 1.0) for arm in NAMES))
    with pytest.raises(ContractError, match="sft's warm-up usd is unknown"):
        CheapestScheduler(ARMS, warmup=unknown)
    with pytest.raises(ContractError, match="sft's warm-up usd is unknown"):
        CheapestScheduler(ARMS, warmup=unknown, budget=CampaignBudget(unit="usd", limit=1.0, gpu_hour_usd=1.0))
    # Under a wall-clock budget the dollars are not what it ranks on.
    seconds = CheapestScheduler(ARMS, warmup=unknown, budget=CampaignBudget(unit="wall_seconds", limit=10.0))
    assert set(seconds.estimates) == set(NAMES)
    with pytest.raises(ContractError, match="has none"):
        CheapestScheduler(ARMS, warmup=None)
    assert cheapest_choice({"a": 1.0}, ["a"], lambda name: False) is None


@pytest.mark.unit
def test_cheapest_never_reads_the_run_s_own_costs(head_state: CampaignState) -> None:
    warmup = _costs(gepa=0.1, sft=0.2, meta_harness=0.3, grpo=0.4, direction_edit=0.5)

    def expensive(arm: str, step: int) -> tuple[str, float, float]:
        return "published", 0.0, 100.0

    scheduler = CheapestScheduler(ARMS, warmup=warmup)

    assert _drive(scheduler, head_state, expensive, 3) == ["gepa"] * 3
    assert scheduler.estimates["gepa"] == pytest.approx(0.1)


# ------------------------------------------------------------------ U: UCB with a warm-up


@pytest.mark.unit
def test_ucb_with_a_full_warmup_chooses_by_score_not_by_its_order(head_state: CampaignState) -> None:
    order = shuffled_arms(ARMS, 4)
    # Every arm one pull at $1, the seeded-first arm with the worst gain and the last with the best.
    warmup = _history(*(_wp(arm, gain=0.01 * (number + 1)) for number, arm in enumerate(order)))

    assert _drive(UCBScheduler(ARMS, seed=4, warmup=warmup), head_state, _published, 1) == [order[-1]]
    assert _drive(UCBScheduler(ARMS, seed=4), head_state, _published, 1) == [order[0]]


@pytest.mark.unit
def test_ucb_counts_the_warmup_s_pulls_in_its_bonus(head_state: CampaignState) -> None:
    arms = [arm for arm in ARMS if arm.name in ("gepa", "sft")]
    seed = next(seed for seed in range(30) if shuffled_arms(arms, seed)[0] == "gepa")
    # gepa: 50 pulls at ratio 0.2. sft: 1 pull at ratio 0.1. N = 51.
    warmup = _history(*(_wp("gepa", gain=0.2) for _ in range(50)), _wp("sft", gain=0.1))
    gepa_score = 1.0 + UCB1_C * math.sqrt(math.log(51) / 50)
    sft_score = 0.0 + UCB1_C * math.sqrt(math.log(51) / 1)
    assert sft_score > gepa_score

    assert _drive(UCBScheduler(arms, seed=seed, warmup=warmup), head_state, _published, 1) == ["sft"]


# ------------------------------------------------------------------ B: budget


@pytest.mark.unit
@pytest.mark.parametrize("kind", [RoundRobinScheduler, UCBScheduler, CheapestScheduler])
def test_the_warmup_s_cost_is_never_counted_as_spent(kind: type[Baseline], head_state: CampaignState) -> None:
    # The warm-up charged $50 per arm, the run's limit is $1, and each move is expected to cost $1.
    warmup = _history(*(_wp(arm, usd=1.0) for arm in NAMES for _ in range(50)))
    budget = CampaignBudget(unit="usd", limit=1.0, gpu_hour_usd=1.0)
    scheduler = kind(ARMS, warmup=warmup, budget=budget, admit_by_expected_cost=True)  # type: ignore[call-arg]

    # The first move fits; after it, $1 is spent and nothing is left for a second.
    assert len(_drive(scheduler, head_state, _published, 3)) == 1


@pytest.mark.unit
@pytest.mark.parametrize("kind", [RoundRobinScheduler, AlternationScheduler, UCBScheduler, CheapestScheduler])
def test_each_baseline_runs_until_the_spend_reaches_its_limit(kind: type[Baseline], tmp_path: Path) -> None:
    # Fixed costs: a train move is 15 GPU seconds at $2 an hour, and a harness move is free. A limit of three train
    # moves' dollars admits at least three moves, whatever order the baseline takes them in.
    train_usd = 15 * 2.0 / 3600
    budget = CampaignBudget(unit="usd", limit=3 * train_usd, gpu_hour_usd=2.0)
    fixture = build_campaign(tmp_path / "run", budget=budget, gpu_seconds_per_step=1.5)
    warmup = _history(_wp("verify", usd=1.0), _wp("train", usd=0.5))

    outcomes = fixture.campaign.run(kind(CAMPAIGN_ARMS, warmup=warmup, seed=1), max_steps=50)

    report = fixture.campaign.budget_report()
    assert report is not None and report["stopped"] == "limit"
    assert [outcome.cost.usd for outcome in outcomes if outcome.move.kind == "train"] == [  # type: ignore[union-attr]
        pytest.approx(train_usd)
    ] * 3
    assert len(outcomes) >= 3
    assert report["spent"] == pytest.approx(3 * train_usd)


# ------------------------------------------------------------------ I: one warm-up for every chooser


def _context(tmp_path: Path, block: dict[str, Any] | None) -> SimpleNamespace:
    return SimpleNamespace(root=tmp_path, shared={schedulers.PARSE_MOVE: _move, schedulers.WARMUP: block})


TANK_ARMS: dict[str, object] = {
    "harness": [{"name": "gepa", "kind": "harness", "label": "gepa", "method": "gepa"}],
    "weights": [
        {"name": "sft", "kind": "train", "algorithm": "sft", "steps": 1, "contract": "typed_decisions"},
        {"name": "grpo", "kind": "train", "algorithm": "grpo", "steps": 1, "contract": "typed_decisions"},
    ],
}


@pytest.mark.unit
def test_every_chooser_built_from_one_config_reads_the_same_warmup(tmp_path: Path, head_state: CampaignState) -> None:
    sha256 = _write(tmp_path / "warmup.json", _document(_every_arm(["gepa", "sft", "grpo"])))
    block = {"path": "warmup.json", "sha256": sha256, "scored_start": "scored-1"}
    built = {
        name: getattr(schedulers, name)(_context(tmp_path, block), TANK_ARMS, seed=1)
        for name in ("round_robin", "alternation", "ucb", "cheapest")
    }

    priors = [scheduler.prior for scheduler in built.values()]
    assert all(prior == priors[0] for prior in priors)
    assert priors[0]["sft"].scored == 1
    assert {scheduler.export_state()["warmup"]["sha256"] for scheduler in built.values()} == {sha256}  # type: ignore[index]
    # Round-robin and alternation choose as they would with no warm-up.
    for name in ("round_robin", "alternation"):
        bare = getattr(schedulers, name)(_context(tmp_path, None), TANK_ARMS, seed=1)
        assert bare.export_state()["warmup"] is None
        assert _drive(bare, head_state, _published, 6) == _drive(built[name], head_state, _published, 6)
    with pytest.raises(ContractError, match="has none"):
        schedulers.cheapest(_context(tmp_path, None), TANK_ARMS)
    with pytest.raises(ContractError, match="exactly the keys"):
        schedulers.ucb(_context(tmp_path, {"path": "warmup.json", "sha256": sha256}), TANK_ARMS)


# ------------------------------------------------------------------ N: no scored outcome reaches the warm-up


@pytest.mark.unit
def test_a_scored_move_never_enters_the_warmup(head_state: CampaignState) -> None:
    warmup = _history(*(_wp(arm, gain=0.01 * number) for number, arm in enumerate(NAMES)))
    scheduler = UCBScheduler(ARMS, seed=2, warmup=warmup)
    before = dict(scheduler.prior)
    first = _drive(UCBScheduler(ARMS, seed=2, warmup=warmup), head_state, _published, 1)

    def big_gain(arm: str, step: int) -> tuple[str, float, float]:
        return "published", 0.4, 1.0

    _drive(scheduler, head_state, big_gain, 5)

    assert scheduler.prior == before
    exported = scheduler.export_state()
    assert sum(arm["pulls"] for arm in exported["tallies"].values()) == 4  # type: ignore[attr-defined]
    # The fifth move's result is pending, as in a campaign; the warm-up holds one pull per arm, none of them here.
    assert _drive(UCBScheduler(ARMS, seed=2, warmup=warmup), head_state, _published, 1) == first


@pytest.mark.unit
def test_the_scored_start_may_not_be_a_warmup_start(tmp_path: Path) -> None:
    sha256 = _write(tmp_path / "w.json", _document(_every_arm()))

    with pytest.raises(ContractError, match="scored start 'dev-1' is a development start"):
        load_warmup(tmp_path / "w.json", sha256=sha256, arms=NAMES, scored_start="dev-1")
    assert load_warmup(tmp_path / "w.json", sha256=sha256, arms=NAMES, scored_start="scored-1").starts == ("dev-1",)


# ------------------------------------------------------------------ C: checksums


@pytest.mark.unit
def test_a_warmup_whose_bytes_differ_from_the_pinned_checksum_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "w.json"
    sha256 = _write(path, _document(_every_arm()))
    text = path.read_text()

    path.write_text(text.replace('"gain": 0.1', '"gain": 0.2', 1))
    with pytest.raises(ContractError, match="not the pinned"):
        load_warmup(path, sha256=sha256, arms=NAMES, scored_start="s")
    # The same JSON with other whitespace is other bytes, so it is refused too.
    path.write_text(json.dumps(json.loads(text)))
    with pytest.raises(ContractError, match="not the pinned"):
        load_warmup(path, sha256=sha256, arms=NAMES, scored_start="s")
    path.write_text(text)
    assert load_warmup(path, sha256=sha256, arms=NAMES, scored_start="s").sha256 == sha256
    with pytest.raises(ContractError, match="64 lowercase hex"):
        load_warmup(path, sha256=sha256.upper(), arms=NAMES, scored_start="s")


@pytest.mark.unit
def test_a_state_restores_only_under_the_same_warmup(head_state: CampaignState) -> None:
    warmup_a = _history(*(_wp(arm) for arm in NAMES), sha256="a" * 64)
    warmup_b = _history(*(_wp(arm) for arm in NAMES), sha256="b" * 64)
    scheduler = UCBScheduler(ARMS, seed=1, warmup=warmup_a)
    _drive(scheduler, head_state, _published, 2)
    state = json.loads(json.dumps(scheduler.export_state()))

    with pytest.raises(ContractError, match="warm-up"):
        UCBScheduler(ARMS, seed=1, warmup=warmup_b).restore_state(state)
    with pytest.raises(ContractError, match="warm-up"):
        UCBScheduler(ARMS, seed=1).restore_state(state)
    with pytest.raises(ContractError, match="warm-up"):
        UCBScheduler(ARMS, seed=1, warmup=warmup_a).restore_state(UCBScheduler(ARMS, seed=1).export_state())
    restored = UCBScheduler(ARMS, seed=1, warmup=warmup_a)
    restored.restore_state(state)
    assert restored.export_state() == state


@pytest.mark.unit
@pytest.mark.parametrize("kind", [RoundRobinScheduler, AlternationScheduler, UCBScheduler, CheapestScheduler])
def test_every_move_line_names_the_warmup_s_checksum(kind: type[Baseline], tmp_path: Path) -> None:
    warmup = _history(_wp("verify", usd=0.2), _wp("train", usd=0.1), sha256="c" * 64)
    fixture = build_campaign(tmp_path, budget=CampaignBudget(unit="usd", limit=1000.0, gpu_hour_usd=2.0))

    fixture.campaign.run(kind(CAMPAIGN_ARMS, warmup=warmup), max_steps=3)  # type: ignore[call-arg]

    lines = [json.loads(line) for line in fixture.campaign.chain.record_path.read_text().splitlines()]
    moves = [line for line in lines if line["op"] in ("reject", "skip") or line.get("decision") is not None]
    assert len(moves) == 3
    assert {json.dumps(line["scheduler_state"]["warmup"]) for line in moves} == {
        json.dumps({"pulls": 2, "sha256": "c" * 64})
    }


@pytest.mark.unit
def test_a_version_one_state_is_refused_on_restore(tmp_path: Path) -> None:
    fixture = build_campaign(tmp_path, budget=CampaignBudget(unit="usd", limit=1000.0, gpu_hour_usd=2.0))
    fixture.campaign.run(UCBScheduler(CAMPAIGN_ARMS), max_steps=2)
    record = fixture.campaign.chain.record_path
    lines = [json.loads(line) for line in record.read_text().splitlines()]
    # What #264's schedulers wrote: version 1, no warm-up key.
    old = {key: value for key, value in lines[-1]["scheduler_state"].items() if key != "warmup"}
    lines[-1]["scheduler_state"] = {**old, SCHEDULER_STATE_VERSION_KEY: 1}
    record.write_text("".join(json.dumps(line) + "\n" for line in lines))

    with pytest.raises(CampaignRuleError, match="schema version 2, but the state is version 1"):
        restore_scheduler(UCBScheduler(CAMPAIGN_ARMS), record)


# ------------------------------------------------------------------ F: the file format


@pytest.mark.unit
def test_an_exhausted_warmup_pull_counts_as_an_infrastructure_skip() -> None:
    warmup = _history(_wp("gepa", gain=0.2, usd=1.0), _wp("gepa", "exhausted", usd=5.0))

    gepa = warmup.prior(["gepa"])["gepa"]

    assert (gepa.pulls, gepa.scored, gepa.scored_usd, gepa.charged_usd, gepa.exhausted) == (2, 1, 1.0, 6.0, False)


def _malformed(document: dict[str, Any]) -> list[tuple[object, str]]:
    pull = document["pulls"][0]
    return [
        ([], "must be a JSON object"),
        ({**document, "extra": 1}, "has keys"),
        ({key: value for key, value in document.items() if key != "starts"}, "has keys"),
        ({**document, "format": "honing-warmups"}, "is format"),
        ({key: value for key, value in document.items() if key != "version"}, "has keys"),
        ({**document, "version": 2}, "version 2; this Honing reads 1"),
        ({**document, "version": True}, "version True; this Honing reads 1"),
        ({**document, "version": 1.0}, "version 1.0; this Honing reads 1"),
        ({**document, "version": "1"}, "version '1'; this Honing reads 1"),
        ({**document, "version": None}, "version None; this Honing reads 1"),
        ({**document, "starts": []}, "starts must be"),
        ({**document, "starts": ["dev-1", "dev-1"]}, "starts must be"),
        ({**document, "pulls": {}}, "pulls must be a list"),
        ({**document, "pulls": [{**pull, "extra": 1}, *document["pulls"][1:]]}, "exactly the keys"),
        ({**document, "pulls": [{**pull, "start": "dev-9"}, *document["pulls"][1:]]}, "not in the warm-up's starts"),
        ({**document, "pulls": [*document["pulls"], {**pull, "arm": "nope"}]}, "names arm 'nope'"),
        ({**document, "pulls": [{**pull, "gain": True}, *document["pulls"][1:]]}, "finite number"),
        ({**document, "pulls": [{**pull, "outcome": "won"}, *document["pulls"][1:]]}, "unknown pull outcome"),
        (
            {**document, "pulls": [{**pull, "outcome": "rejected", "gain": 0.3}, *document["pulls"][1:]]},
            "earns a gain",
        ),
        ({**document, "pulls": [{**pull, "cost": {}}, *document["pulls"][1:]]}, "cost record"),
        (
            {**document, "pulls": [{**pull, "outcome": "infrastructure", "gain": 0.0}, *document["pulls"][1:]]},
            "no pull that ran",
        ),
        (
            {**document, "pulls": [{**pull, "outcome": "exhausted", "gain": 0.0}, *document["pulls"][1:]]},
            "no pull that ran",
        ),
    ]


@pytest.mark.unit
def test_a_malformed_warmup_is_refused(tmp_path: Path) -> None:
    document = _document(_every_arm())
    path = tmp_path / "w.json"
    for number, (bad, message) in enumerate(_malformed(document)):
        sha256 = _write(path, bad)
        with pytest.raises(ContractError, match=message):
            load_warmup(path, sha256=sha256, arms=NAMES, scored_start="s")
        assert number >= 0
    path.write_bytes(b"{not json")
    with pytest.raises(ContractError, match="not JSON"):
        load_warmup(path, sha256=hashlib.sha256(b"{not json").hexdigest(), arms=NAMES, scored_start="s")
    with pytest.raises(ContractError, match="scored start's id"):
        load_warmup(path, sha256="0" * 64, arms=NAMES, scored_start="")


# ------------------------------------------------------------------ the builder script and the cross-run check


@pytest.mark.unit
def test_make_warmup_builds_a_loadable_file_from_a_record(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fixture = build_campaign(tmp_path / "dev", budget=CampaignBudget(unit="usd", limit=1000.0, gpu_hour_usd=2.0))
    fixture.campaign.run(RoundRobinScheduler(CAMPAIGN_ARMS), max_steps=3)
    record = fixture.campaign.chain.record_path
    out = tmp_path / "warmup.json"

    assert make_warmup(["--out", str(out), "--record", "dev-a", str(record), "--game", "fake"]) == 0

    sha256 = hashlib.sha256(out.read_bytes()).hexdigest()
    assert sha256 in capsys.readouterr().out
    history = load_warmup(out, sha256=sha256, arms=["verify", "train"], scored_start="scored")
    lines = [json.loads(line) for line in record.read_text().splitlines()][1:]
    arms = [line["scheduler_state"]["pending"]["arm"] for line in lines]
    assert [entry.pull for entry in history.pulls] == [
        pull_from_line(arm, line) for arm, line in zip(arms, lines, strict=True)
    ]
    # With an arm given, every move of a record whose lines name no scheduler's arm is that arm's.
    bare = tmp_path / "bare.jsonl"
    bare.write_text("".join(json.dumps({**line, "scheduler_state": None}) + "\n" for line in read_record(record)))
    assert make_warmup(["--out", str(out), "--record", "dev-b", str(bare), "train"]) == 0
    assert [entry["arm"] for entry in json.loads(out.read_text())["pulls"]] == ["train"] * len(lines)


@pytest.mark.unit
def test_make_warmup_refuses_an_arm_the_record_s_scheduler_did_not_choose(tmp_path: Path) -> None:
    fixture = build_campaign(tmp_path / "dev", budget=CampaignBudget(unit="usd", limit=1000.0, gpu_hour_usd=2.0))
    fixture.campaign.run(RoundRobinScheduler(CAMPAIGN_ARMS), max_steps=2)
    record = fixture.campaign.chain.record_path
    out = tmp_path / "warmup.json"

    # Round-robin chose verify, then train: a recorded verify move may not be imported as a train pull.
    with pytest.raises(ContractError, match=r"line 2 \(\w+\) is the scheduler's 'verify' move, not the given arm"):
        make_warmup(["--out", str(out), "--record", "dev-a", str(record), "train"])
    assert not out.exists()


def _run_dir(tmp_path: Path, name: str, warmups: list[dict[str, object] | None]) -> Path:
    work = tmp_path / name
    (work / "releases").mkdir(parents=True)
    cost = _cost(0.1).to_record()
    lines = [{"op": "publish", "decision": None}]
    lines += [{"op": "reject", "cost": cost, "scheduler_state": {"warmup": warmup}} for warmup in warmups]
    (work / "releases/commits.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    budget = {"unit": "usd", "limit": 0.2, "spent": 0.1 * len(warmups), "stopped": "limit", "reason": ""}
    steps = [{"move": "train", "cost": cost} for _ in warmups]
    (work / "summary.json").write_text(json.dumps({"budget": budget, "steps": steps}))
    return work


@pytest.mark.unit
def test_runs_compared_at_one_budget_must_have_read_the_same_warmup(tmp_path: Path) -> None:
    a, b = {"sha256": "a" * 64, "pulls": 3}, {"sha256": "b" * 64, "pulls": 3}

    same = [_run_dir(tmp_path, "one", [a, a]), _run_dir(tmp_path, "two", [a, a])]
    assert budget_problems(same) == []
    assert budget_problems([_run_dir(tmp_path, "none-1", [None, None]), _run_dir(tmp_path, "none-2", [None])]) == []
    apart = budget_problems([same[0], _run_dir(tmp_path, "three", [b, b])])
    assert any("different warm-ups" in problem for problem in apart)
    mixed = budget_problems([same[0], _run_dir(tmp_path, "four", [a, b])])
    assert any("more than one warm-up" in problem for problem in mixed)
