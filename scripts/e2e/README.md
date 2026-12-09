# End-to-end runs

Every script here runs on a CPU with no GPU or game. CI's `e2e` job runs each on every pull request, except the OpenHands and pi configs ([integrations/openhands/README.md](../../integrations/openhands/README.md), [integrations/pi/README.md](../../integrations/pi/README.md)): CI's `openhands` job runs `configs/e2e/openhands.json` in OpenHands' own environment, CI's `pi` job runs `configs/e2e/pi.json` with pi installed from its lock, and `configs/e2e/openhands_officeqa.json` and `configs/e2e/pi_officeqa.json` need a model key, so CI does not run them.

| Command | What it runs |
| --- | --- |
| `python scripts/e2e/honing_pipeline.py --config configs/e2e/all_planes.json` | one campaign through every plane: train, prune with recovery, quantize (rejected, then accepted after quantization-aware training), harness evolution, GRPO on rollouts, and a rollback |
| `python scripts/e2e/check_runner.py --config configs/e2e/all_planes.json` | the checks a harness runner must pass before it joins a campaign |
| `python scripts/e2e/check_trainer.py --config configs/e2e/all_planes.json` | the checks a trainer must pass before it joins a campaign |
| `python scripts/e2e/ra2_campaign.py --config configs/e2e/ra2_dry_run.json` | the RA2 runner and grader in a campaign, with stand-in match processes |
| `python scripts/e2e/check_runner.py --config configs/e2e/openhands.json` (and `honing_pipeline.py`) | the runner checks and the all-planes campaign with OpenHands as the agent, against the stand-in policy; needs the OpenHands environment, which CI's `openhands` job builds from the lock |
| `python scripts/e2e/check_runner.py --config configs/e2e/openhands_officeqa.json` (and `honing_pipeline.py`) | OpenHands on three OfficeQA questions with a real model; needs `OPENROUTER_API_KEY` and fetched data, so CI does not run it |
| `python scripts/e2e/check_runner.py --config configs/e2e/pi.json` (and `honing_pipeline.py`) | the runner checks and the all-planes campaign with pi as the agent, against the stand-in policy; needs Node.js 22.19 or newer and pi, which CI's `pi` job installs from the lock |
| `python scripts/e2e/check_runner.py --config configs/e2e/pi_officeqa.json` (and `honing_pipeline.py`) | pi on three OfficeQA questions with a real model on Amazon Bedrock; needs `AWS_BEARER_TOKEN_BEDROCK` and fetched data, so CI does not run it |
| `python scripts/e2e/tank_campaign.py --config configs/e2e/tank_dry_run.json` | a tank campaign on real rounds (the Node match process against the planner opponent, Honing's `DecisionServer`) with a stand-in decision model: a GEPA harness move, sft on planner-teacher demonstrations, and grpo on sampled rollouts |
| `python scripts/e2e/tank_campaign.py --config configs/e2e/tank_levers_dry_run.json` | two harness methods and two trainers in one tank campaign, on the same real rounds and stand-in model: GEPA, teacher sft, a direction edit with the step's own parameters, Meta-Harness, and sft again on fresh teacher rounds |
| `python scripts/e2e/tank_campaign.py --config configs/e2e/tank_baselines_dry_run.json` | a baseline scheduler (#178) choosing every move from five arms, GEPA and Meta-Harness on the harness lever and sft, grpo and a direction edit on the weights lever, on the same real rounds and stand-in model, until a $0.20 budget stops it. The file names round-robin. Every scheduler reads the warm-up history its `warmup` block pins (#180). CI's `e2e-baselines-run` jobs, not the `e2e` job, run it in parallel under round-robin, `honing.e2e.schedulers:alternation`, `:ucb` and `:cheapest`, one scheduler each; the `e2e-baselines` job then runs `check_equal_budget.py` on the four. A move's cost is its wall time on the serving GPUs, so a slower machine makes fewer moves for the same budget |
| `python scripts/e2e/tank_campaign.py --config configs/e2e/tank_dry_run_reef.json` | the tank dry run with Reef recording on (#228): every decision recorded, every graded episode reported, and the sft move trained on Reef's job data; needs a running Reef ([integrations/reef/README.md](../../integrations/reef/README.md)), so CI's `reef` job runs it through `tests/test_reef_dry_run.py` instead |
| `python scripts/e2e/check_runner.py --config configs/e2e/tank_runner_check.json` | the harness runner checks on the tank runner |
| `python scripts/e2e/check_campaign.py <work-dir> [--expect MOVE=RESULT ...]` | what an RA2, tank or pipeline campaign run wrote: a result for every step, the release chain, every gated episode's run directory, no seed played by two gates, and that every move's cost adds up to the summary's total |
| `python scripts/e2e/check_equal_budget.py <work-dir> <work-dir> [...]` | that runs held to one budget each stopped at its limit, that their totals differ by at most the largest single move's cost, and that every run read the same warm-up history, or none |
| `python scripts/e2e/make_warmup.py --out FILE --record START RECORD [ARM] [...]` | a warm-up history file (`honing-warmup` version 1, #180) from development starts' commit records, one pull per move; prints the sha256 a config's `warmup` block pins |
| `python scripts/e2e/check_probe.py` | the counterfactual probe CLI (`scripts/system2/probe.py`) on the recorded tank rounds against stand-in decision servers: the identity probe, a text variant, a weights variant, and the refusals of wrong weights |
| `python scripts/e2e/check_diagnose.py` | the System 2 diagnoser CLI (`scripts/system2/diagnose.py`) on two recorded tank rounds rendered by `render_traces`, with the shared Exp 0 prompt and schema: read and probe mode with a scripted model that refuses probe results in the wrong mode, and agent mode with a scripted agent that probes through the real tool server (`scripts/system2/diagnosis_tools.py`) against stand-in decision servers |
| `scripts/e2e/serving.sh` | a decision server process and the RA2 match's Node client stack; `DECISION_SERVER=<url>` checks a running server instead, such as a real model on a GPU |
| `node scripts/e2e/tank-war.mjs` | a decision server, Tank War's HTTP bridge, and both decision interfaces; `HONING_URL=<url>` plays against a running server, and `TANK_SECONDS` sets how long each interface plays |
| `python scripts/e2e/check_raw_states.py --record <new-dir>` (or `RUN...`) | tank rounds' raw states: every decision re-renders to its logged context, every round replays to its logged state hashes, and the planner teacher labels every question. `--record` first plays 4 seeds from both seats with the stand-in model and with the teacher. Named run directories, such as a NanoJev round from a GPU, are checked as they are, on the machine that recorded them |

One script is the exception: `gepa_live.py` calls real model APIs, needs a key, and costs money, so CI runs it only against a local stub (below).

## The all-planes pipeline

`configs/e2e/all_planes.json` names one component per slot, by import path (`{"factory": "package.module:function", "args": {...}}`). A real implementation replaces a fake by changing its entry. Any value may be `{"ref": "dotted.path"}`, which is replaced by the value at that path in the same config, so a setting several entries share is written once.

| Plane | Slots | Default |
| --- | --- | --- |
| Model | `model_source`, `endpoints` | the walking skeleton's fake model; a stand-in OpenAI-compatible policy server |
| Data and Train | `data`, `rollout`, `trainer` | fake dataset and rollouts; `SlimeLikeTrainer`, a fake with the support Slime is expected to declare |
| Compression | `scorer`, `selector`, `editor`, `quantizer`, `telemetry` | fakes on a small MoE |
| Harness Evolve | `runner`, `grader`, `method` | `WorkspaceEpisodeRunner` around a stand-in agent process; fake grader and method |
| Gate | `evaluator` (optional), `selectors` | the runner's episodes on `tasks`; win/loss, no regression for compression |
| Campaign | `scheduler` (optional) | `ScriptedScheduler` over the moves of `schedule` |

`schedule` lists the steps and `expect` their results; a run whose results differ exits 1. A `scheduler` component chooses every move itself, until it stops. A `rollback` entry still runs once the moves before it in `schedule` have run, and the run fails when the scheduler stops before it. The tank and RA2 campaign scripts take the same `scheduler` slot. The run writes `summary.json`, the release chain, and the agents' workspaces under `--work-dir`.

Every move records a cost (#167) in its commit record, its summary step and, for its known parts, its release metrics: episodes by purpose (`gate`, `method`, `rollout`, `demonstration`), GPU-seconds, chat tokens and dollars, total dollars, and wall-clock seconds. GPU-seconds include serving: every block of episodes run for one purpose is charged its wall time times the summed GPUs of the distinct endpoints its episodes resolved (`PolicyEndpoint.gpus`, reported by whoever started the server, 0 for a remote API), and `serving_gpu_seconds` holds that part on its own. Demonstrations from a scripted teacher resolve no endpoint, so they cost no serving time. A part that cannot be known (a trainer that does not report GPU time, an endpoint that does not report its GPUs, a chat reply with no price) is `null`, never 0. An optional `budget` block, in the pipeline, tank and RA2 configs alike, sets one unit and a limit:

```json
"budget": {"unit": "usd", "limit": 50.0, "gpu_hour_usd": 2.5, "chat_usd_per_million_tokens": {"hosted_vllm/qwen": {"input": 0.1, "output": 0.4}}}
```

`unit` is `usd` (GPU time at `gpu_hour_usd`, which it then requires, plus the chat calls' price) or `wall_seconds`. A chat model a `usd` budget cannot price is refused before the run starts, and so is Meta-Harness with the `claude_code` proposer, whose sessions are not metered; `chat_usd_per_million_tokens` prices a model whose client returns no price, such as one served locally. The run admits no move once the spend reaches the limit, so it can overshoot by at most the cost of the last move it admitted. A move whose dollars a `usd` budget cannot price (a reply with no price, a trainer that reports no GPU time, an endpoint that reports no GPUs) is recorded and then stops the run, which writes its summary and exits 1. `summary.json` reports `cost_total` and `budget` (`unit`, `limit`, `spent`, `overshoot`, `stopped` as `null`, `"limit"` or `"unknown_cost"`, and a `reason` naming the model and the config key, or the trainer).

## The Slime trainer

`honing.backends.slime.SlimeTrainer` runs `sft`, `opd` (on-policy distillation, and self-distillation with a `lineage` teacher), and `grpo` as Slime train-only jobs on the batch the campaign hands it.

`configs/e2e/slime.json` is the all-planes campaign with Slime's declared support (`honing.backends.slime.SUPPORT`) in the `trainer` slot: SFT on a dataset, then self-distillation and GRPO on harness rollouts, alternating with harness evolution, then a rollback. Its trainer is a stand-in that writes every batch in Slime's rollout layout, because the fake model's checkpoints are not Hugging Face directories. `check_trainer.py` and `honing_pipeline.py` both take it, and CI runs both.

The real trainer needs a GPU and Slime's image. On a cluster without Docker:

```bash
scripts/e2e/setup-slime-enroot.sh                     # once per node; creates the enroot container "slime"
git clone https://github.com/THUDM/slime.git /path/to/slime && git -C /path/to/slime checkout 41014d1f
python scripts/e2e/slime_train_step.py --algorithm sft --base /path/to/Qwen2.5-1.5B-Instruct \
    --work-dir /tmp/honing-slime --enroot slime --slime-source /path/to/slime --gpus 0
```

`--algorithm` is `grpo`, `sft`, `opd` (with `--teacher`, a checkpoint of the same architecture), or `opsd` (on-policy self-distillation: the base model scores each sampled answer again with the correct answer added to the question, privileged context the student never sees, and the batch carries those scores as `teacher_logprobs`; no teacher checkpoint is loaded, and Slime reads the scores with `--opd-type sglang` and takes the student's log-probabilities from the same engine with `--use-rollout-logprobs`). `opsd` defaults to `--prompt-style work`, because under the `boxed` prompt, which asks for the final number alone, a teacher that already sees the answer prefers a bare boxed number, per-token distillation rewards skipping the working, and over eight iterations of this script Qwen2.5-1.5B-Instruct fell from 0.50 to 0.07-0.11 held-out reward on two seeds. `work` holds the base's reward (0.80) without improving on it, while GRPO under either prompt reaches 0.96-0.98. The collapse stays reproducible with `--prompt-style boxed`. The script samples grouped arithmetic answers from the base model with SGLang, turns them into the batch the algorithm consumes (the rollout for GRPO, the correct answers for SFT, the unrewarded rollout for OPD), runs one job through `SlimeTrainer`, and samples the trained checkpoint on held-out questions. `--steps N` splits that one rollout into N optimizer steps, so steps after the first train on samples the base policy generated; `--max-new-tokens` sets the generation window (thinking models need far more than the default 256, otherwise every answer is truncated, every reward is 0, and the run stops). `report.json` has the reward before and after and Slime's metrics. One H100 is enough for a 1.5B model, and a run takes four to ten minutes, most of it starting SGLang and Megatron. Mount the filesystem that holds the checkpoints and the work directory as a whole (`--mount /data`, say), because on some clusters enroot creates the parents of a deeper mount point without read permission.

## Plugging in a harness runner (OpenHands, Reef, ...)

A harness framework enters as an `EpisodeRunner` (`honing.core`) with its `RunnerSupport`, graded by a `TaskGrader`. `honing.e2e.WorkspaceEpisodeRunner` is the reference: it writes the harness files into a fresh workspace, starts the agent with the policy's OpenAI-compatible endpoint in `HONING_POLICY_URL` and `HONING_POLICY_MODEL`, and collects `result.json` and `transcript.jsonl`.

1. Write the runner and a factory for it, and a `DeliveryProbe` that tells which harness files reached the agent (`WorkspaceDeliveryProbe` works if the files stay in the workspace).
2. Copy `configs/e2e/all_planes.json` and point `components.runner`, `components.grader` if the framework has its own, and `conformance.probe` at them. Name what the runner needs from the machine in `requires`.
3. `python scripts/e2e/check_runner.py --config <yours>` runs the contract:

   | Check | Passes when |
   | --- | --- |
   | `support` | the runner declares a `RunnerSupport`, and the seed harness is runnable on it |
   | `episodes` | every task runs and grades, and each outcome names the task, harness, and policy it ran |
   | `delivery` | every harness file reached the agent, including one probe file of each declared kind |
   | `concurrent` | a gate's worth of episodes at once all finish, in separate workspaces |
   | `repeat` | a second gate in a new event loop works (a campaign runs one loop per gate) |
   | `gate` | the real gate scores two harnesses on the same tasks |

4. `python scripts/e2e/honing_pipeline.py --config <yours>` runs the full campaign with your runner in it.

`tests/test_e2e_pipeline.py` shows each check failing on a runner that breaks it.

## GEPA against real model APIs

```
export OPENAI_API_KEY=...
python scripts/e2e/gepa_live.py --config configs/e2e/gepa_live.json --work-dir runs/gepa-live-1
```

It needs the `gepa` and `litellm` extras (`uv pip install -e ".[dev,gepa,litellm]"`) and `python3` on `PATH` for the grader. Nothing is served locally and no GPU is used.

| Part | What runs |
| --- | --- |
| Tasks | `integrations/python-bugfix/tasks/gepa-live.jsonl`: 6 train and 5 val bug-fix tasks, a second manifest beside the suite's `suite.jsonl`, graded by `CommandGrader` on the fraction of hidden cases passed |
| Agent | `scripts/e2e/minimal_agent.py`, run by the workspace runner: reads `AGENTS.md` and `skills/*.md`, sends the task's files to the policy, writes back the files it returns |
| Policy | an OpenAI-compatible API (`components.endpoints`), called by the agent with the key named by `api_key_env` |
| Reflection | `LiteLLMChatModel` inside `GEPAMethod` (`components.method.args.reflection`) |
| Schedule | GEPA moves until the first publish (at most 12), one more, a rollback to that first publish, then 29 more; `max_metric_calls` is 100. Every move charges at least 3 metric calls (the parent's minibatch), and the first publish holds at least 16, so the run reaches the budget whatever the models reply |

The model is pinned once, in `model` (`{"provider": ..., "name": ...}`); the policy endpoint and the reflection model both reference it as `{"ref": "model"}`. The key is read only from the environment variables the config names. The agent receives only that variable, and the run checks that no file it wrote holds a key.

Under `--work-dir`, the run writes the release chain (`releases/commits.jsonl`), `summary.json` (steps, checks, calls, tokens, cost), `run.log`, `episodes.jsonl`, `reflections.jsonl`, `faults.jsonl`, and every agent's workspace. It exits 0 only if every check passes:

| Check | Passes when |
| --- | --- |
| `1 extracted` | each gated candidate is its parent with one component replaced by the extracted reflection reply |
| `2 reflection prompt` | each reflection prompt holds the task prompt, the agent's output and the grader's feedback for every parent episode |
| `3 gate on real scores` | the archive stores the graded gate episodes' scores, and at least one candidate reached the gate |
| `4 rejected stays` | a candidate the gate rejected stays in the archive (needs at least one rejection) |
| `5a`-`5d` | `metric_calls` matches GEPA's charges per move and on the final path; every agent the runner started is in `commits.jsonl` or `faults.jsonl`; an abandoned move charges nothing |
| `6 rollback` | the rollback restores the archive and the served harness together, and the next move starts from them |
| `7a`, `7b` | a failed reflection call is a skip that charged only its parent's episodes; an abandoned move left no record |
| `budget stop` | the last move proposed nothing because `metric_calls` reached `max_metric_calls` |
| `8 no key written` | no file under the work directory holds a key |

Real models publish rarely: over six live runs, a first publish came in about 14% of the moves before one (5 in 36), and one run had none in 12 moves. So a run can end without a rejection or without a publish to roll back to. When checks 4 and 6 are the only ones that fail, and only because the run did not exercise them, the script prints `[NOT EXERCISED]` and `not exercised, rerun`, and `tests/test_gepa_live.py` skips with that reason; the exit code is still 1. Rerun. The real fix is more GEPA iterations per harness move (up to K, until a child passes its minibatch), proposed on #92.

The live schedule has its own step kinds: `{"kind": "harness", "repeat": n}`, `{"kind": "harness_until_publish", "max_moves": n}`, and `{"kind": "rollback", "to": "first_publish"}` (or a release id).

**Failures.** A reflection call that fails after the client's retries (bad key, rate limit, timeout) logs one line and proposes nothing. If the policy cannot be reached after the agent's retries, the agent exits 75 and the move is abandoned: GEPA's state is unchanged, and the move's episodes and tokens go to `faults.jsonl`. After 3 abandoned moves in a row the run stops with exit code 3.

**Cost.** About 200 agent episodes with one policy call each, and about 10 reflection calls. At the prices in litellm's bundled map for `gpt-4.1-mini-2025-04-14` ($0.40 per million input tokens, $1.60 per million output tokens), that is roughly $0.10 to $0.30. `summary.json` reports the actual calls, tokens and cost. A cost litellm's map cannot give (a policy or reflection model served anywhere but its provider's own API, or a model it prices at zero) is reported as unknown, and so is the total.

**Tests.** `tests/test_gepa_live_offline.py` runs this script against a loopback stub for both models, including rate limits, bad keys, timeouts and an outage inside a move; CI's `test-litellm` job runs it. `tests/test_gepa_live.py` (marker `live`) runs it on the real provider and is skipped unless the key is set.

## Logging a run to W&B

A pull request whose end-to-end run trains, as `gepa_live.py` does, links the run's Weights & Biases log (`CONTRIBUTING.md`, "Pull requests"). `honing_pipeline.py` and `gepa_live.py` log a run when their config has a `logging` block. The committed configs have none, so CI and a run without the block log nothing and never import `wandb`. To log a run, copy the config under `runs/` (ignored by git), add the block, and commit your code first, so the logged commit is not `-dirty`:

```json
"logging": {"wandb": {"project": "llm-honing-e2e", "tags": ["issue-100", "gepa", "live"]}}
```

The run goes to your own W&B account: `entity` is optional and defaults to the key's. Make the project public, or share it with the maintainers, so the link opens for them.

```
uv pip install -e ".[dev,gepa,litellm,wandb]"
export WANDB_API_KEY=...
python scripts/e2e/gepa_live.py --config runs/gepa_live.logged.json --work-dir runs/gepa-live-7
```

`"mode": "offline"` writes the run under `<work-dir>/wandb` for a later `wandb sync` and needs no key; the default, `"online"`, needs `WANDB_API_KEY` and refuses to start without it. The script prints the run's link at the start and at the end; put it in the PR's End-to-end section, with the charts a reviewer needs.

| Logged | Where |
| --- | --- |
| one step per schedule step, rollbacks and abandoned moves included: `move/kind`, `move/label`, `move/result`, `move/release`, `move/published` | history |
| the gate's metrics, the candidate's size and `method_episodes`, as `candidate/*`; the selector's metrics as `selector/*` (for GEPA, `selector/gepa_metric_calls`, archive and front sizes, both means) | history |
| each move's cost as `cost/*` (an unknown part is not logged); the gate's episode count (`gate/episodes`); for `gepa_live.py`, each move's agent processes, policy and reflection calls, tokens and cost (`usage/*`) | history |
| the script, the git commit, the pinned model and the config (variable names only) | run config |
| `summary.json` and `releases/commits.jsonl`, uploaded at the end as copies that name the work directory, the repository and the home directory `<work_dir>`, `<repo>` and `~` | files |

Not logged: keys or environment variables, task prompts, agent outputs, grader feedback, reflection prompts and replies, and decision reasons, which can quote any of these. `commits.jsonl` does hold the harness files GEPA wrote. wandb's own capture of the console, code, git state, installed packages and machine metadata is turned off. If a file under the work directory holds the value of a key the config names, or of `WANDB_API_KEY`, nothing is uploaded and the run exits 1. Only `honing/e2e/tracking.py` imports `wandb`; `tests/test_e2e_tracking.py` and `tests/test_gepa_live_offline.py` run against a stand-in package in `tests/fakes/wandb_stub`, so CI never installs it.

## Plugging in a trainer (Slime, ...)

A training backend enters as a `Trainer` (`honing.core`) with its `BackendSupport`. The campaign checks every job against that support before calling the trainer (`honing/campaign/rules.py`), draws the batch from `data` or, for on-policy algorithms, from `rollout`, and gates the `TrainResult`.

1. Write the trainer and a factory for it. `SlimeLikeTrainer` in `tests/fakes/pipeline.py` is a stand-in to start from: it declares Slime's expected support and refuses what the rules refuse; the Laya, Kev, and NanoJev trainers in `honing/backends/jev/` show real ones (a GPU lock, a pinned environment reached through a subprocess, a checkpoint manifest).
2. Copy `configs/e2e/all_planes.json` and point `components.trainer` (and `components.rollout`, if the backend brings one) at yours. List the jobs to try under `trainer_check.jobs`, in the schedule's job format.
3. `python scripts/e2e/check_trainer.py --config <yours>` runs the contract:

   | Check | Passes when |
   | --- | --- |
   | `support` | the trainer declares a `BackendSupport`, supports the base architecture, and the rules let every listed job reach it |
   | `train:<algorithm>` | each job trains on a batch drawn as the campaign draws it (checked by `batch_meets_contract` and `batch_from_one_release`) and returns new weights in Hugging Face safetensors, a supported architecture, and finite metrics |
   | `fresh` | training again does not overwrite the first result, which a release may point at |
   | `refuses` | the trainer refuses a missing batch and an algorithm it does not declare |

4. `python scripts/e2e/honing_pipeline.py --config <yours>` runs the full campaign with your trainer in it.

The default config's model, policy server, and harness runner key on the fake model's checksums, so a real backend's checkpoints cannot pass through that gate. Check a real backend on CPU with a stand-in in its place, and report its GPU run separately, as the Jev trainer pull requests did. `tests/test_e2e_trainer.py` shows each check failing on a trainer that breaks it.

## The tank campaign

`configs/e2e/tank_dry_run.json` builds the campaign in `honing/backends/tank/e2e.py`. Every round is real: `TankEpisodeRunner` starts `integrations/tank-war/scripts/match.mjs`, which plays one Tank War round in lockstep against the planner opponent and asks Honing's `DecisionServer` for every decision. Only the decision model (`tests/fakes/tank.py`), the trainer, and the chat model GEPA reflects with are stand-ins. The stand-in model takes no permitted shot below quality 0.7, unless its weapon instructions tell it to fire whenever the shot is permitted. Every gate plays 8 rounds in one block on validation seeds no earlier gate played, and selects when the 30% interval on the mean difference per seed lies above 0 (the config's `gate` block). The interval counts both seats of a seed as one difference, so a gate has 4. It is a betting bound that holds for any differences in `[-1, 1]`, and on 4 seeds no such bound can clear 0 at 95%: even 4 straight wins happen 1 time in 16 for a candidate that wins or loses each seed at even odds. With a stand-in model the gate's level proves nothing, so the dry run sets it low enough for a harness to publish and for the train moves to run on the head that gate published. It only checks the plumbing:

1. harness (GEPA): GEPA reads each minibatch round back through `TankTraceSource` and reflects on its rendered decision traces (`honing/harness/traces.py`). The scripted chat model refuses a reflection prompt in which a round does not show its motion and weapon decisions with every option's probability, then rewrites `tank/questions.json` with such instructions. The child beats its parent on a train minibatch, and its mean on the four fixed validation tasks (0.5) beats the seed's (0), so GEPA selects it. Over 8 fresh rounds it scores 0.62 against 0, and the interval, [+0.13, +1.00], lies above 0: published.
2. train (sft on teacher demonstrations): quality 0.5 to 0.7 changes which motions the model drives (the published instructions already make it fire). The candidate ties the new head on all 4 seeds, 0.69 against 0.69. The interval is [-0.31, +0.31]: rolled back.
3. train (grpo on sampled rollouts): the head is still the published harness at quality 0.5, so grpo trains a 0.7 candidate too. On the next 4 seeds it scores 0.5 against the head's 1.0 on one and ties the rest, 0.25 against 0.38. The interval is [-0.44, +0.22]: rolled back.

At 30% the harness still publishes if any one round goes a step against it (a win becomes a draw, or a draw a loss) or it loses one round it won. At 50% any one of those changes rolls it back.

The seeds each gate played are on its decision (`seed_first`, `seed_last`), with the seeds the interval counted (`tasks`), the rounds played (`rounds`) and `stopped_early`, and `check_campaign.py` checks that no two gates share a seed. A gate whose verdict should mean something needs a real level and more seeds: `PairedIntervalSelector.rounds_needed` sizes one.

The rounds are deterministic (the game clock stops while a seat waits for its decision), so these results repeat. A change to the game, the planner, or the bridge can change them; if it does, check the new rounds and update the expectations in CI and `tests/test_tank_e2e.py`.

To run a real model, replace `model_source`, `endpoints`, and `trainer` with the Jev ones (`honing/backends/jev`) and `method.args.chat` with a real chat model, or use the SGLang config below.

### Several methods and trainers in one campaign

A campaign has one default trainer and one default harness method, the `trainer` and `method` slots. `components` can also hold `trainers`, an object of named entries, and `methods`, a list of further methods. A train step names its trainer with `"trainer"`, and a harness step names its method with `"method"`, by the method's own name (`gepa`, `meta_harness`). A step that names neither runs the default. A name the config does not build is refused before any round is played. Pipeline configs (`honing_pipeline.py`) take the same two sections.

A `direction_edit` step can state its own `"direction_edit": {"question": ..., "target": ..., "strength": ...}`, which replaces the trainer's settings for that step, so one trainer serves every edit a schedule asks for. It states all three, with `"question": null` for every question: an entry that left one out would reset it without saying so, and is refused.

With several methods, a release's `method_state` holds each method's own state under its name, `{"schema_version": 1, "methods": {"gepa": {...}, "meta_harness": {...}}}`, and `honing.core.method_states` reads it. With one method the state is that method's own, as before.

`configs/e2e/tank_levers_dry_run.json` runs both in CI, on the stand-ins above plus a stand-in direction-edit trainer and a scripted Meta-Harness proposer:

1. harness (`gepa`): as in the dry run above. Its own selector passes on the fixed val tasks, and the gate's 4 fresh seeds give 0.62 against 0: published.
2. train (sft, the default trainer): as in the dry run, quality 0.5 to 0.7 ties the new head on all 4 seeds, 0.69 against 0.69: rolled back.
3. train (`direction_edit`, the trainer of that name, strength 1.0): the head is still at quality 0.5, so the edit trains a 0.6 candidate. It scores 0.25 against 0.38 on the next 4 seeds: rolled back.
4. harness (`meta_harness`): it takes the head GEPA wrote as its starting point, and its proposer sets the dodge assist to `standard` in `tank/controller.json`. The candidate beats the head on the search tasks and passes Meta-Harness's own selector on the fixed val tasks, 1.0 against 0.5. On the gate's fresh seeds it scores 0.75 against 0.50, and the 30% interval, [-0.13, +0.59], does not clear zero: rolled back.
5. train (sft again): 0.38 against 0.50: rolled back. Its teacher rounds are new ones: every demonstration batch after the first plays seeds that are in no split (`DEMONSTRATION_SEEDS`).

So one step is published, by the default method, and every other step leaves a rejection that carries both methods' states. The rounds repeat, as the dry run's do.

`configs/e2e/tank_nanojev_levers.json` is the same idea on real weights: one sft step through the NanoJev trainer and one direction edit, both gated. Its run on one node with 8 H100 is in [`integrations/tank-war/direction-edit.md`](../../integrations/tank-war/direction-edit.md#after-supervised-training): under the old gate sft was published and the edit at strength 1 on the sft weights was rolled back, and under the fresh-seed gate sft missed its interval by 0.006 and the edit, made on the released weights, was published. The Jev trainers have config factories in `honing/backends/jev/e2e.py` (`nanojev_trainer`, `kev_trainer`, `laya_trainer`). They hold out validation data by the decisions' group, and a teacher round's group is `tank:<seed>:<seat>`.

## Serving with SGLang

`honing/backends/sglang` serves any Hugging Face checkpoint SGLang loads (RFC #103). Build its environment once, then point `SGLANG_PYTHON` at it:

```
scripts/setup-sglang.sh /path/to/sglang-env        # exactly scripts/sglang.lock; prints the export line
export SGLANG_PYTHON=/path/to/sglang-env/bin/python
```

The configs read the checkpoint and GPUs from the environment: `HONING_SGLANG_CHECKPOINT` (a checkpoint directory), `HONING_SGLANG_GPUS` (comma-separated, one server per GPU; devices joined with `+`, such as `0+1+2+3`, form one server that shards its checkpoint over them with tensor parallelism, for a model that does not fit one GPU), and for GEPA's reflection `HONING_SGLANG_CHAT_CHECKPOINT` and `HONING_SGLANG_CHAT_GPU`.

| Command | What it checks |
| --- | --- |
| `check_runner.py --config configs/e2e/tank_runner_check_sglang.json` | the tank runner on real rounds, the checkpoint answering `/v1/decide` through the lettered readout |
| `check_runner.py --config configs/e2e/workspace_runner_check_sglang.json` | the workspace runner, the checkpoint answering OpenAI-compatible chat |
| `tank_campaign.py --config configs/e2e/tank_campaign_sglang.json` | a campaign whose policy and candidates are each started on demand, with GEPA reflecting on the rounds' rendered decision traces as in the dry run; the trainer (`tests/fakes/serving.py`) writes real, servable checkpoints without training |
| `tank_campaign.py --config configs/e2e/tank_direction_edit.json` | real NanoJev weights: the pinned release, a `direction_edit` train move (`honing.backends.jev.direction_edit`, the head moved along the fire-minus-hold direction read from the planner teacher's rounds, no gradients), each checkpoint served by its own NanoJev decision server started on demand (`honing.backends.jev.nanojev_serving`), and a gate of 64 rounds on fresh validation seeds; needs the pinned NanoJev checkout, three GPUs and the release in `HF_HOME` (`integrations/tank-war/direction-edit.md`) |
| `sglang_endpoints.py <checkpoint> <work-dir> <gpu> <gpu>` | on-demand start, reuse, least-recently-used stop, weights refused under another checksum, the chat route |
| `sglang_logprobs.py <ref-gpu> <gpu> <out.json> <checkpoint>...` | next-token log-probabilities against the checkpoint's transformers class in fp32 and bf16 |
| `sglang_lettered.py <ref-gpu> <gpu> <out.json> <checkpoint>...` | lettered decisions against the same readout on transformers, fp32 and bf16 |

`integrations/ra2/parity/startlux_sglang.py` compares StartLux-Decision on SGLang with Honing's native StartLux path and benchmarks both.
