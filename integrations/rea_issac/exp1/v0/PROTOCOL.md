# REA-Issac Exp 1 protocol

[#290](https://github.com/HectorHHZ/llm-honing/issues/290) asks whether System 2 can select a repair with lower regret than four simple selectors on the same fixed starting releases. This is the REA-Issac panel of [#180](https://github.com/HectorHHZ/llm-honing/issues/180). The existing Exp 0 follow-up supported starting Exp 1. REA-Issac's formal 40-episode Exp 0 attribution set remains outside this run.

## Starting releases

| Start | Pinned change |
| --- | --- |
| Clean | Model-authoritative Kev-4B with weights SHA-256 `6f7043d0702a16292d5f6de947eb7b5237faa17d40fb0cf9900125effcebb8eb`. |
| Harness | Use the clean checkpoint and remove the observation line describing hostile bullets relative to the player. |
| Weights | Use the same observation, engine, and action mapping as clean with the trained checkpoint `8e5ba851e155c8fea5d6d21e2762d94b51cd141f9b56ac55cdb6e8e90db7f0bd`. |

The game and original controller are pinned at Honing commit `ce0f515cfe077b875afe11f3cd2dd0d356fa5381`. [The observation patch](renderer-overlay.patch) adds the bounded task objective, the harness ablation, and replay hashing for the renderer. The same-state records contain 12 comparisons per change and two changed model selections per change. The two changed starts sometimes outperformed clean in the pilot, so they establish runnable interventions and local component evidence without establishing a uniform performance drop.

Two early preflight games established model-backed combat. Seed 67 won, seed 70 died, and all nine audited entries matched. The 18-game development pilot evaluated each start on two single-room, two two-room, and two Warden tasks. Clean passed 1/2 single-room, 0/2 two-room, and 0/2 Warden games. In the later independent clean qualification, seed 86792101 passed both rooms at tick 624 with seven health, and seed 1235528797 cleared one room before the 1,200-tick limit.

## Methods and frozen comparison

| Method | Capability and inputs |
| --- | --- |
| GEPA | One independent development episode and one `gpt-6.2-sol` medium-effort reflection through the local Codex CLI. The candidate edits the move instruction while preserving its task prefix. |
| Corrected-movement SFT | One Kev epoch with batch size 1, learning rate `5e-6`, and seed 290. Native counterfactual replays supply the movement corrections. The harness split is 8 train and 8 validation examples, and the weights split is 11 train and 6 validation examples. |
| Keep-current | Keeps the original release and remains the fallback after a failed gate. The chosen move retains its incurred cost. |
| Meta-Harness, GRPO repair, direction_edit | Outside the declared comparison. The weights starting release has GRPO provenance. |

The bounded method preflight ran both repair methods. SFT passed 0/2 gate episodes versus clean's 1/2. GEPA improved a development Warden replay, and its gate flagged an ambiguous same-tick clear and entry for review. The starting releases served at approximately 2.406 temperature and the preflight SFT checkpoint at 1.0. Gate outcomes measure the served configurations end to end.

[The manifest](comparison-manifest.json) freezes 12 starts, with four each for single-room, two-room, and Warden, and separates optimization, gate, and report seeds. Every scored start resets the chooser and uses the same two [development warm-up groups](warmup.json). System 2, round-robin, fixed alternation, UCB, and always-cheapest use [choices locked before formal gate and report outcomes](choices.json). The gate compares two matched episodes and requires a strict improvement before the candidate receives its two independent report episodes.

The per-start wall-clock budget is 4,200 seconds, with 360 seconds for diagnosis, 1,200 for optimization, 2,160 for evaluation, up to eight evaluation episodes, 12 same-state probes, and one operational retry within remaining time. The frozen implementation caps a full episode command, including its audit, at 240 seconds. It caps the GEPA candidate command at 260 seconds and SFT training at 1,200 seconds. These are different substage limits within the original accounting. The scorer uses actual charged costs, allocates warm-up over 12 starts and five selectors, and computes paired bootstrap intervals with start group as the unit and a Bonferroni adjustment over four contrasts.

## Adjustments during execution

| Stage | Adjustment and effect |
| --- | --- |
| Door audit after #286 review | Compare the model-selected door and controller-executed action with the native entry event. Preserve confirmed mismatches as `component: controller`. Keep a separate review status when selected-door evidence is unavailable. The test patch for the #286 investigation remained separate from the pinned experimental controller. |
| Qualification and method preflight | Add the prespecified two-room clean qualification before starting the comparison. Move SFT training and gated serving into separate stages after the first smoke-training attempt ran out of shared GPU memory. Retain the failed attempt and the subsequent checkpoint. |
| GPU contention | Start with a retained CUDA context on GPU 0, then monitor all seven RTX A6000s. Pause this experiment's child process when another job takes the device, and resume from saved outputs on an eligible device. This changes scheduling and wall time. The project lock serializes writes, while the shared server can admit other users' GPU jobs. |
| Original timeouts | Retain missing cells in the original report. Use CPU replay to review five full recordings and four aligned partial prefixes. A complete native game can still exhaust the full command budget during post-game checks. |
| Separate 600-second follow-up | Raise the episode and GEPA candidate command limits to 600 seconds for the four affected starts. Re-evaluate the gates and report games with frozen seeds and checkpoints, reuse completed development and training outputs, and send the missing GEPA reflection through the same local CLI configuration. |
| Separate 1,200-second episode | Run only the missing `two-room-4` SFT report game, using the original seed, checkpoint, action interval and tick cap. The only time change for this episode is its command's wall-clock allowance. |

The [formal results](RESULTS.md), [follow-up evidence](FOLLOW_UP.md), and [reproduction steps](RUNBOOK.md) identify where these records are kept.
