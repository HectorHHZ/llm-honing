# Autonomous diagnosis in Tank War and REA-Issac

The judge identifies the component that changed in a failed game. It can ask for one
temporary probe per turn or return `harness` or `weights` immediately. The evaluator
scores that label. It never deploys a repair.

| Method | Available probes | Tank War /96 | REA-Issac /96 | Correct /192 | Accuracy | Probes | Codex requests | Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure | None | 78 | 50 | 128 | 66.67% | 0 | 96 | 1,267,395 |
| H | GEPA, Meta-Harness | 84 | 69 | 153 | 79.69% | 200 | 249 | 3,236,514 |
| W | Local SFT, Local GRPO, WSP | 74 | 66 | 140 | 72.92% | 262 | 291 | 3,789,440 |
| Full | All five | 79 | 77 | 156 | 81.25% | 368 | 361 | 4,702,466 |

Full gained eight correct decisions over H in REA-Issac and lost five in Tank War.
The combined difference was 1.56 percentage points. The paired 95% interval spans
−8.85 to +11.46 points. The data do not establish an advantage over H. Full used
168 more probes. It stopped without a probe in 46 cases and left tools unused in 163.
The intervals in [summary.csv](data/summary.csv) use 10,000 paired bootstrap samples.
Each sample draws eight difficulty and fault-family blocks per game with replacement.
Each block keeps both components and all six matched seeds together.

## Reproduce the study

From the repository root, run the following offline commands with Python 3.10 or later.
The second command also needs Node.js and runs 3,840 game episodes.

```sh
bench=scripts.system2.game_diagnosis.autonomous
python -m "$bench" verify
python -m "$bench" validate
```

- `verify` rebuilds the requests from the original trajectories and the recorded choices.
  It checks 997 prompt, schema and model digests, then checks 768 predictions and probe
  paths against [decisions.csv](data/decisions.csv). It compares the measured token
  and request counts with [cost.csv](data/cost.csv).
- `validate` replays 32 policy configurations. It checks wins and mean scores against
  [catalog.json](data/catalog.json) for the current policy and five independent probes.
  All six evaluations use the same 20 validation seeds per configuration.
  `validation.json.gz` stores the seeds, Meta edits and temporary score tables.
  This command uses the frozen probe outputs. It does not retrain the heads.

## What the judge sees

The [pair list](data/pairs.json) uses one-based rows in the original 288-episode
dataset. The 96 winning controls are excluded. Each game has 48 failures per component.
Each batch pairs independently shuffled games. The judge sees the same [instructions](data/prompt.txt),
all actions, the outcome and up to 13 sampled observations per game. The evaluator
withholds the row, label, profile, seed, failure location and winning reference.
The two games share a request until one finishes, so their answers could interact.

Each turn shows only active games. A probe reveals the baseline and all requested
results for that game. The probe leaves the current policy intact. A tool can run once
per game. The menu order stays fixed after removing used tools. The judge can choose
either component after any probe. Exhausting the menu forces a label.

GEPA changes report wording. Meta-Harness changes a feature calculation. For the weight
probes, the simulator varies one action at a training state and resumes the current
policy. Local SFT fits improved actions. Local GRPO uses relative returns over the legal
actions. WSP adds one direction from the feature differences between improved and original
actions. All three change only the scoring head.

## Run a new judge

The optional command below uses a signed-in Codex CLI and consumes quota. It writes a
new JSONL file with responses, usage and decisions. Select a model available to the
account. The recorded model was `gpt-6.2-sol`. One batch is the default. Use
`--batches 96` for a full method.

```sh
python -m scripts.system2.game_diagnosis.autonomous live --method Full --model gpt-6.2-sol --out trial.jsonl
```

The CLI starts each request in an empty temporary directory. Keep the evaluator files
outside the judge context. For another judge, pass a callback to `pipeline.diagnose`.
The callback receives the prompt and JSON schema and returns one action per active game.

## Cost and scope

The recorded run reused validation results. Probe counts measure requests for evidence.
The tokens include cached input and output. Reasoning tokens are part of the output.
The `shared_` and `per_case_` fields in the cost table estimate the work to regenerate
evidence with and without reuse across cases. They are separate from the observed
Codex usage. The study recorded no dollar charge information.

[Round counts](data/rounds.csv) and [paths](data/paths.csv) describe stopping behavior.
[Earlier fixed probes](data/versus_fixed.csv) used a different prompt and probe plan.
Only the earlier final classification batches appear in that table. The change in
accuracy cannot be attributed to stopping alone.

## One round of scheduling

The scheduler runs after the judge returns its final label. A harness label selects
Meta-Harness. A weights label selects GRPO if at least two of ten training episodes
succeeded. Otherwise, it selects distillation from Codex action labels. The pilot
uses a 20% threshold. Each candidate changes one component. The scheduler keeps the
candidate only if it wins more games than the current policy on 20 paired gate seeds.
A tie keeps the current policy. Another 20 seeds measure the resulting policy.

Run the recorded study offline from the repository root.

```sh
bench=scripts.system2.game_diagnosis.autonomous
python -m "$bench" schedule
python -m "$bench" pilot scripts/system2/game_diagnosis/autonomous/data/frost.json.gz
```

Add `--schedule` to `live` to apply the same recorded candidates and paired outcomes
to fresh diagnoses. The live command uses Codex quota. The `step` function in
[schedule.py](schedule.py) accepts callbacks to propose and evaluate new candidates.
Use a separate validation set for diagnosis and keep test outcomes out of both callbacks.

| Diagnosis | Meta-Harness | Distillation | GRPO | Accepted /192 | Improved | Regressed | Held-out wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure | 88 | 47 | 57 | 82 | 71 | 6 | 37.08% |
| H | 105 | 39 | 48 | 100 | 94 | 5 | 47.55% |
| W | 100 | 38 | 54 | 86 | 81 | 5 | 40.42% |
| Full | 100 | 43 | 49 | 96 | 92 | 4 | 46.80% |

All arms started at 21.25%. Six failed episodes share a policy and the same gate
and test outcomes. These rates weight each diagnosis equally. The 32 policies
share 16 blocks of test seeds. A correct label need not lead to the best repair.

## Additional game pilots

The `pilot` command reads a single compressed study file. It checks the request
digests, probe win counts and seed splits before it reports diagnosis and deployment
results. The [public study](https://huggingface.co/datasets/jayzou3773/NanoJev-Game-Diagnosis-v6)
contains additional games under `extensions/v7`. Keep these tasks separate from
the two-game study. They use different goals and batch up to four records from one
game. The example contains 24 matched failures from Frost Circuit.

Use `cap` in `diagnose` to limit the number of probes for each record. The judge
learns that the cap has been reached when the menu becomes empty. Use `exclude`
to remove specific tools from the menu from the first turn.

## Ordered probes and four rounds

Download the [v8 files](https://huggingface.co/datasets/jayzou3773/NanoJev-Game-Diagnosis-v6/tree/main/extensions/v8).
From that directory use the installed package or put this checkout on PYTHONPATH.

```sh
python -m scripts.system2.game_diagnosis.autonomous ordered main.json.gz
python -m scripts.system2.game_diagnosis.autonomous ordered challenge.json.gz
python -m scripts.system2.game_diagnosis.autonomous campaign campaign.json.gz
```

The first two commands reconstruct each request, check its digest and count
correct labels, probes and billed input plus output tokens. The same command
accepts `native.json.gz` and `legacy.json.gz`. A judge can stop before any
probe. Selecting WSP exposes SFT. Selecting SFT exposes GRPO. Neither
harness probe depends on a weight probe. This order applies only to v8.

The last command starts each policy at the same release. Each round has
six training scenarios, twelve probe scenarios and twelve separate
acceptance scenarios. The judge selects a component. The scheduler uses
Meta for harness changes. For weights it takes the first increase in wins
in WSP, SFT, GRPO order. If none wins more often, the same rule uses
mean return, with WSP as the fallback. Acceptance requires more wins
than the current release. Held-out rewards enter only after selection.

All iterative conditions pay for the entire set of temporary candidates,
including unused ones. The arithmetic estimate covers the scoring head
and table construction. Simulation, the fixed backbone, optimizer overhead
and Codex inference have separate costs. Each single fit restarts from
the original head. Its budget can differ by up to half a training step.
The reported win counts share 24 test seeds per profile across rounds.
The two sides of a fault family also share those seeds. Use paired
comparisons across families when estimating uncertainty.

The commands work offline. They consume recorded judgments. They do
not launch Codex or game processes. The separate training package on
Hugging Face can refit the scoring heads on CPU.
