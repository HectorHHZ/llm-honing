# REA-Issac Kev-4B baseline for #184

The default agent uses a single Kev-4B checkpoint. The model chooses movement,
shooting and bombs every three ticks. The controller executes all three combat
inputs unchanged. Game time pauses during inference. A run ends on victory,
death or the 1,800-tick limit. The frozen engine SHA-256 is
`36b71568a5016503ed619d85df365f66ce810966d04cb111afd24ce70082e651`.

## What the model sees

- The `two-map-tactics` profile shows a floor map and a full-room detail map with a 3×3
  `B` footprint for Warden. Requests omit the reset seed, including in the ID.
  Replay metadata keeps it. The legacy ASCII profiles remain available by name
  for [map comparisons](MAP_ABLATION.md).
- In ordinary combat, three missed stationary shots, 18 ticks of unchanged enemy
  positions and no current or three-tick shot lane trigger an extra table. For
  120 ticks it shows the first alignment for each direction up to 45 ticks out.
  The model can still choose any move.
- In every Warden decision the model sees 11 plans with all eight first directions
  and standing still. The table shows possible contact with visible bullets,
  spacing and shot lanes. If a direction is blocked, the menu shows actual
  projected displacement on every option. Previews keep enemies stationary and
  omit future shots. Only the first three ticks execute, then the model chooses
  again. No code steers around bullets.
- After combat, the model picks an open door. The controller may collect free loot
  and follow that choice. It skips loot for the rest of the route if the pickup
  step could enter another open door. It discards the route on room change or combat.

## Run on another machine

Use Linux, Python 3.12, Git, uv and a free CUDA GPU. Start from this checkout.
The two terminals below can use different Python environments. The client needs
the agent package and the decision URL. Only the server needs the checkpoint
and Kev source. The default listener is loopback. Use a tunnel for a remote client.

The **external weight bundle** is `rea-issac-kev-4b.tar.gz`, SHA-256
`3f630a1ac7fd270d7bb5628b7b55d31603c6fbf5dd56fd2fafe2a110640b39b9`.
Obtain it from the experiment owner. A public download link is pending.
It contains `rea-issac-kev-4b/{adapter_model.safetensors,head.pt,adapter_config.json,chat_template.jinja,tokenizer.json,tokenizer_config.json}`.
The agent also needs the public base model. The checkpoint, private training
manifest and raw gameplay recordings stay outside Git.

### Server

Set `CHECKPOINT_ARCHIVE` to the downloaded file and `GPU_ID` to a free device on this
machine. The existing setup script installs Kev and caches the pinned public
models from [pins.json](../../../integrations/ra2/pins.json). Use the command
below from the repository root. The example uses a temporary working directory.
Run the manifest generator again after moving the files.

```sh
: "${CHECKPOINT_ARCHIVE:?Set CHECKPOINT_ARCHIVE to the local rea-issac-kev-4b.tar.gz file}"
: "${GPU_ID:?Choose a free local GPU}"
echo "3f630a1ac7fd270d7bb5628b7b55d31603c6fbf5dd56fd2fafe2a110640b39b9  $CHECKPOINT_ARCHIVE" | sha256sum -c -
work=$(mktemp -d)
tar -xzf "$CHECKPOINT_ARCHIVE" -C "$work"
KEV_MODELS=kev-4b bash integrations/ra2/scripts/setup-kev.sh
py="$PWD/integrations/ra2/.cache/kev-env/bin/python"
"$py" -m honing.backends.rea_issac_agent.checkpoint \
  --checkpoint-dir "$work/rea-issac-kev-4b" --manifest-out "$work/checkpoint.local.json"
"$py" -m honing.backends.rea_issac_agent.model_server \
  --pins integrations/ra2/pins.json --kev-source "$PWD/integrations/ra2/deps/kev" \
  --checkpoint-manifest "$work/checkpoint.local.json" --gpu "$GPU_ID" --dtype bf16 --port 0
```

The server prints its URL when ready. The verifier checks all six files before
creating the local manifest and again at load. The server reports the adapter
config SHA-256 without exposing its path. Before and after each game the client
checks this hash, the model revision and the adapter/head checksum.

The original adapter/head checksum is
`6f7043d0702a16292d5f6de947eb7b5237faa17d40fb0cf9900125effcebb8eb`.
The portable export omits `init_source.init_from` and `init_source.resolved` in
`head.pt`. All 1,311,232 head tensor elements and the adapter bytes match.
The resulting adapter/head checksum is
`3ef8535cb872d256cfb60fc08f13e4e865efe7f8487d1411d48c8f4d68e7221e`.
[checkpoint.py](checkpoint.py) pins both representations. A run records the
exact revision it used.

### Client and offline audit

Set `DECISION_SERVER` to the printed URL. This command pins the portable export.
Use the original checksum for the original files. Omitting `--expected-revision`
allows either pin at batch start and fixes that revision for the entire batch.

```sh
: "${DECISION_SERVER:?Set DECISION_SERVER to the server URL}"
client=$(mktemp -d)
uv venv --python 3.12 "$client/venv"
py="$client/venv/bin/python"
uv pip install --python "$py" --no-deps .
"$py" -I -m honing.backends.rea_issac_agent.model_preflight \
  --decision-server "$DECISION_SERVER" --out "$client/results" --seeds 934 \
  --expected-revision 3ef8535cb872d256cfb60fc08f13e4e865efe7f8487d1411d48c8f4d68e7221e
cat "$client/results/summary.json"
"$py" -I -m honing.backends.rea_issac.replay "$client/results/s934-model"
"$py" -I -c 'import sys; from pathlib import Path; from honing.backends.rea_issac_agent.match import audit_agent_run; print(audit_agent_run(Path(sys.argv[1])))' "$client/results/s934-model"
```

The last two commands run offline. The frozen match recorder stores the
executed primitive as a one-hot proxy reply marked `agentProxy`. Use
`agent_decisions.jsonl` for the actual request, reply, full option probabilities,
selected and executed actions and controller reason. Door continuations refer to
the original decision tick. A rejected model answer stops the run and is saved
with its request and reason in `rejected.json`. The audit rebuilds the inputs and
checks the original probabilities, action mapping, execution, metadata and replay.
Use the recording revision for older runs. Exact Linux state hashes can differ
on other math libraries.

## Baseline verification

The eight selected historical games used seeds 916, 919, 921, 923, 927, 928,
930 and 934. Replaying the saved replies from reset matched 1,319 requests
apart from the seed-free ID, all 2,046 executed actions and all eight final
state hashes on Linux. This includes 1,293 combat choices and 771 Warden choices.
All eight won, with 13 HP lost to Warden bullets and zero overlap ticks.
These seeds informed development. This sample cannot estimate a fresh win rate.

A fresh BF16 run of seed 934 with the portable files won at tick 723 with
4 HP. All 180 Kev calls matched the saved probabilities at the reported
precision. The replay verified 241 actions including 178 unchanged combat
choices. The final hash was
`17adc9afa582fb621d257494a854dc0d01d27f9f1490398133d91be19985dd7c`.
The check used Python 3.12.13, torch 2.8.0, transformers 5.22.1, peft 0.21.2,
accelerate 1.15.0 and one RTX A6000. The client used a clean wheel installation.
The server reused a prepared CUDA runtime and cached public base model.

## Historical three-map pilot and weight provenance

The original three-map agent was compared with its parent spacing checkpoint on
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

## Scope

Follow-up work is tracked in #184. Bounded tasks, fault injection, 40 episodes
and paired read/probe diagnoses remain separate. This adapter is specific to
REA-Issac. No cross-game diagnostic accuracy was measured. Training inputs
and parent checkpoints would also be needed to reproduce training from scratch.
