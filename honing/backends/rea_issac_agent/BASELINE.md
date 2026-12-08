# REA-Issac clean agent baseline for #184

This PR packages the current **single Kev-4B agent** as the clean agent to use
before constructing #184's harness, weights, and controller faults. It does not
claim the 40-game fault dataset or the read/probe diagnosis results. The
checkpoint is **not in Git**; its public download location is pending upload.
Until that link is added, a reviewer with the six checkpoint files can run the
commands below, but a new reviewer cannot download the exact weights from this
PR alone. Reproducing the training from scratch also needs the branch-rollout
data, which is not yet publicly released.

## Frozen agent

- Game: `integrations/rea_issac/engine.py` SHA-256
  `36b71568a5016503ed619d85df365f66ce810966d04cb111afd24ce70082e651`.
  The game code, public observation API, and existing harness, controller,
  and model services on `main` are unchanged by this PR.
- Model: one Kev-4B service, pinned Kev source revision in
  `integrations/ra2/pins.json`, checkpoint adapter/head checksum
  `6f7043d0702a16292d5f6de947eb7b5237faa17d40fb0cf9900125effcebb8eb`.
- Input: additive game-specific ASCII-v6 renderer. It gives the model a floor
  map, full room map, nearby bullet/enemy map, shooting lanes, spacing facts,
  and movement previews from the frozen public observation. The selected
  safe-lanes harness lives **only** in this new agent package.
- Controller: the model chooses movement, shooting, and bomb input every three
  ticks during combat. The controller executes these combat choices exactly.
  In a cleared room the model chooses an open door once, and code follows
  that selected door until entry. It cannot choose a different door. Code may
  collect available loot after combat, before following the chosen door.
- Task: defeat the Warden, 1,800-tick limit, three ticks per model combat
  decision. The server pauses game time during inference.

## Prepare the environment and checkpoint

From the repository root, use the existing Kev setup script. It installs the
repository and Kev runtime, checks out the pinned Kev source, and downloads
the pinned public base model. Choose one model to avoid unnecessary downloads:

```sh
KEV_MODELS=kev-4b integrations/ra2/scripts/setup-kev.sh
KEV_PYTHON="$PWD/integrations/ra2/.cache/kev-env/bin/python"
KEV_SOURCE_DIR="$PWD/integrations/ra2/deps/kev"
```

Download the six files below into any directory. Use the exact relative
layout; their SHA-256 values are pinned in `checkpoint.py`:

```text
checkpoint/
├── adapter_model.safetensors
├── head.pt
├── adapter_config.json
├── chat_template.jinja
├── tokenizer.json
└── tokenizer_config.json
```

Run from the repository root. All paths are **your own**; the generated
manifest is local and belongs under ignored `work/`, not in a commit:

```sh
"$KEV_PYTHON" -m honing.backends.rea_issac_agent.checkpoint \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --manifest-out work/rea-issac-kev-baseline/checkpoint.local.json
```

The verifier checks every file, then the Kev adapter/head checksum. The
serving manifest it writes contains the local absolute checkpoint path, so
the repository contains no machine-specific paths.

## Run the same agent

Use Python 3.12 on Linux and a CUDA-capable GPU with enough free memory. The
original comparison used an RTX A6000 with BF16. A related training run used
about 18.1 GiB; the exact minimum inference memory has not been measured.

```sh
"$KEV_PYTHON" -m honing.backends.rea_issac_agent.model_server \
  --dtype bf16 \
  --pins integrations/ra2/pins.json --kev-source "$KEV_SOURCE_DIR" \
  --checkpoint-manifest work/rea-issac-kev-baseline/checkpoint.local.json \
  --gpu "$GPU_ID" --port 8000
```

This agent-specific launcher rechecks all six checkpoint files immediately
before Kev loads them, including `adapter_config.json`. Each game checks the
service's revision and weight checksum before and after play, checks the
reported checkpoint path's adapter config, and records service metadata and
the config hash in `agent.json` for offline audit.

In another terminal, with the same checkout and Python environment:

```sh
"$KEV_PYTHON" -m honing.backends.rea_issac_agent.model_preflight \
  --decision-server http://127.0.0.1:8000 \
  --out work/rea-issac-kev-baseline/seeds-67-74 \
  --seeds 67 68 69 70 71 72 73 74
```

The runner refuses a changed engine or checkpoint revision, saves each full
game under ignored `work/`, runs native replay and the adapter provenance
audit, and writes `summary.json`. Use a fresh output directory for each run.
Exact floating-point state hashes were reproduced on the original Linux
host; cross-platform bit-for-bit hashes are not established.

An optional two-map input is available by adding
`--observation-profile ascii-v6-two-map-boss-footprint` to the preflight
command. It keeps the floor map, replaces the other two maps with one full-room
detail map, and draws Warden with the existing `B` symbol over 3×3 cells.
The default remains `ascii-v6` (three maps, single-cell Warden). Both inputs
use the same checkpoint, combat actions, harness, and game API.

The two-map pilot with the selected checkpoint completed seeds 75–82: five
Warden wins, two losses, and one tick-limit run. All eight passed native replay
and agent audit. There is no same-seed three-map control for these eight games,
so this pilot does not establish that two maps improve the baseline. The
recordings remain in experiment storage and are not included in this PR.

## Observed pilot result

The original `5f96de02` agent was compared with its parent spacing checkpoint on
eight untouched seeds (67–74) using the same harness and controller. Seeds
71–74 were collected as a separate post-hoc replication. The source games
and full audit remain in experiment storage; recordings are intentionally
excluded from this PR. All eight selected-checkpoint games passed native
replay and combat selected/executed-action identity on the Linux host. The
agent code at that commit was additionally checked against their saved decisions:
**1,654/1,654** executed actions and **1,105/1,105** model request wires
matched, including **1,078/1,078** unchanged combat actions.

[Watch the seed 67 baseline demo](https://github.com/user-attachments/assets/ad823152-6963-46f9-8738-bbaf5943646f)
(H.264 MP4, 36 seconds, 663 KiB; SHA-256
`83e5a047030240c6e6df084b56383b7e7fa126b12414380cc7fddddc6ab3ab78`).
The video is hosted as a GitHub attachment, not committed to the repository.
This is rendered review media, not the raw recording needed for audit.

| Measure, seeds 67–74 | Parent spacing checkpoint | Selected baseline |
| --- | ---: | ---: |
| Warden wins | 1/8 | 3/8 |
| Warden contact ticks / combat ticks | 452/1,698 (26.6%) | 211/1,750 (12.1%) |
| All-room contact ticks / combat ticks | 543/3,385 (16.0%) | 281/3,251 (8.6%) |
| Enemy damage dealt from safe distance | 205.5 | 364.0 |
| Successful hits | 285 | 325 |
| Rooms cleared | 24 | 30 |

Seed 70 regressed: enemy damage fell from 137 to 50 and the selected agent
did not reach Warden. This small pilot supports using the agent for task and
fault preflight; it does not establish a robust win rate or fault sensitivity.

The final movement-only GRPO stage used 592 retained decisions from 37
branches across 10 groups, two epochs, learning rate `5e-6`, physical batch
size 1, accumulation 4, and an approximately 0.01758 final KL with 20.27%
clipped examples. Training took 6,422 seconds. The source-checkpoint
probability reproduction gate covered 5,328 movement options with max gap
0.009648 under the fixed 0.01 tolerance. No wandb log was produced; these
equivalent metrics and the protocol are the current training evidence. The
public training data and exact source checkpoint download still need release
before independent retraining is possible.

## Next steps before #184 sampling

1. Publish the selected checkpoint and exact checksum at a stable versioned
   URL; add that URL here and verify a fresh download.
2. Publish the training data and source checkpoints if retraining from scratch
   is required for the baseline release.
3. Preflight the separate one-room, two-room, and boss tasks, then construct
   and validate each single-component fault. The 40-game attribution dataset
   and read/probe diagnosis remain separate #184 deliverables.

This PR changes only a REA-Issac-specific adapter. No generic pipeline
module changed, so cross-game diagnostic accuracy was not tested here.
