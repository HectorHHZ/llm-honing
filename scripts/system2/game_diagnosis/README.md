# Diagnose a game failure and choose a repair

This benchmark asks two questions about the same episode.

1. Which component changed, the observation harness or the NanoJev weights?
2. Which component should we optimize to win more games on new seeds?

A correct answer to one question can be wrong for the other. On dataset line 17 the harness changed.
The Codex judge blamed weights and chose to update them. SFT took the policy from 8 to 17 wins in 48
paired tests. It gained 12 wins and lost 3. The diagnosis was wrong and the repair met the target.

This is a two-component experiment alongside [Exp 0](../../../integrations/_shared/exp0/README.md).
It does not change the shared runner, the release format or the existing game datasets.

## Run offline

Use Python 3.10 or later from the repository root. Only the commands that play Tank War need Node.js
(tested on Node 23). No GPU, remote checkpoint or model credentials are needed for replay.

```sh
bench=scripts.system2.game_diagnosis
python -m "$bench" dataset > dataset.jsonl
python -m "$bench" build > rebuilt.jsonl
cmp dataset.jsonl rebuilt.jsonl
for bank in codex api
do
  python -m "$bench" verify --bank "$bank"
  python -m "$bench" results --bank "$bank"
  python -m "$bench" decisions --mode Adaptive --bank "$bank" > "$bank-decisions.jsonl"
  python -m "$bench" probe --bank "$bank"
  python -m "$bench" replay --bank "$bank"
done
```

- `dataset` expands [the 192 episodes](data/dataset.jsonl.gz). `build` replays all selected seeds,
  checks the 96 clean wins and compares the resulting trajectories with the bundled copy.
- `verify` checks the dataset digest, sample balance, disjoint seeds, candidate selection,
  672 prompt hashes and 1,152 cause and repair decisions per bank. These include reused prompts.
- `probe` plays the validation games for the adaptive schedule. It starts with the current policy and
  both harness probes. If neither probe adds at least two wins on 20 seeds, it tests both weight probes.
- `replay` checks all four candidates, including those the schedule skips. It runs 11,648 games per bank
  to verify validation scores, candidate selection and held-out wins. This can take several minutes.
- `results` reproduces [Codex](results/codex.jsonl) and [API](results/api.jsonl) summaries.
  `decisions` reports one row per episode. The row number starts at one.

## What the measurements show

The two banks use the same current policies, weight probes and game seeds. Each model independently
proposed harness edits, selected probes and judged the episodes. Changes across banks therefore include
changes in candidate quality. Codex used gpt-6.2-sol. The second run used gpt-5.4-mini-2026-03-17.

| Method | Codex correct / 192 | Codex win rate | API correct / 192 | API win rate |
| --- | ---: | ---: | ---: | ---: |
| NoRepair | — | 23.44% | — | 23.44% |
| Pure | 128 | 33.56% | 84 | 29.60% |
| H | 132 | 47.55% | 106 | 32.45% |
| W | 126 | 34.32% | 79 | 29.08% |
| Full | 133 | 38.37% | 110 | 31.42% |
| All4 | 142 | 48.18% | 100 | 32.81% |
| Adaptive | 134 | 47.91% | 98 | 32.50% |
| DirectH | — | 47.92% | — | 33.33% |
| MaxGain | — | 48.18% | — | 33.20% |

Pure sees the episode alone. H sees GEPA and Meta-Harness trials. W sees SFT and GRPO trials.
Full plans one trial per side before seeing validation results. All4 sees all trials.
Adaptive uses the rule in `probe` before the judge sees any results. The judge can choose either side
for the final repair in every mode. A method's name limits what it sees during diagnosis.

DirectH uses the same two-win cutoff to choose harness on improvement and weights otherwise.
It skips weight probes during diagnosis and needs no diagnosis judge. MaxGain chooses the side of
the highest validation win count, breaking ties by mean score and then by seeded random choice.
Gain2 applies that rule to Full's pair. FixedH and FixedW always choose the same side.
These controls make no claim about the cause. All use the same downstream selection procedure.

| Adaptive bank | Game | Correct / 96 | Wins before | Wins after | Repairs meeting target / 96 | Weight probes / 16 profiles |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Codex | Tank War | 76 | 16.02% | 27.93% | 36 | 11 |
| Codex | REA-Issac | 58 | 30.86% | 67.88% | 55 | 6 |
| API | Tank War | 41 | 16.02% | 24.15% | 21 | 12 |
| API | REA-Issac | 57 | 30.86% | 40.84% | 37 | 10 |

The adaptive schedule uses 2,600 and 2,800 validation games respectively. All4 uses 3,200.
These counts exclude training, proposal generation, final selection and testing. The study had
already generated all candidates. They are not estimates of money saved. DirectH achieved a
slightly higher win rate than Adaptive in both runs. This sample gives no clear reason to prefer
the more complicated schedule for repair. The two-win cutoff was chosen after the initial runs.

## Reuse the pipeline

```sh
python -m scripts.system2.game_diagnosis requests --bank codex --mode Adaptive > requests.jsonl
python -m scripts.system2.game_diagnosis score --bank codex --mode Adaptive --answers answers.jsonl
```

Keep the batch number local. Send only the prompt and its JSON schema to the model. Return one
line per batch with `batch` and `answer`. The answer uses the two game names as keys.
Each entry has separate `cause` and `repair` fields. The scorer requires all 96 batches.
For Full, first export `--mode plan`, then pass the plan answers to `requests --mode Full --plans plans.jsonl`.
Without `--plans`, Full uses the bank's frozen plans.

The optional [judge](judge.py) uses Honing's ChatModel with the schema in a system message.
It requires the litellm extra and can incur charges. Set MODEL to a LiteLLM model name and
MODEL_KEY in the environment. No command below trains a policy. Use a separate output path
for each run. Reruns check the model and the request hashes before appending missing batches.

```sh
python -m scripts.system2.game_diagnosis.judge --bank codex --mode Adaptive \
  --model "$MODEL" --api-key-env MODEL_KEY --out answers.jsonl
```

The original study used provider-side structured outputs. A new judge run can produce different
answers. Use the bundled votes to reproduce the numbers above.

## Data, interventions and evaluation

Each line contains only `trajectory` and `label`. Each trace item is
`[tick, candidate report IDs, selected index, public state]`. A report encodes progress, aim,
risk and attack opportunity as `60 * progress + 12 * aim + 4 * risk + opportunity`.
The four ranges start at zero and end at 6, 4, 2 and 3. The policy selects the first highest
scoring report. The [fixed prompt](data/diagnose.txt) describes the actions and public state.

- Tank War uses a complete native duel against a fixed planner. Seed parity chooses the seat.
  The two difficulties change the planner's reaction time and shell awareness. The four changes
  affect route progress, aiming, missed shots and ineffective shots.
- REA-Issac starts at the dungeon entrance. The player must defeat the Warden within 1,800 ticks.
  Hard mode adds a chaser to each combat room and raises enemy speed by 12 percent. The four
  changes affect progress, aim, attack opportunity and risk. The policy uses movement and shooting.

The NanoJev base revision was `047b927b30882a1138fc504821b82ac145a4b81a`.
The study kept the backbone fixed. It fitted the 1,024-dimensional scalar head by regularized
least squares on synthetic preferences over 420 distinct reports per game. With the same harness
on 128 separate seeds per game, the base and adapted heads won 37 and 83 Tank War duels,
and cleared 91 and 122 dungeons. The planner and action space contribute to those results.

The study screened 194 seeds. It retained scenarios where the clean policy won and both single
changes produced the same non-win outcome. Each difficulty and fault family has six pairs.
The harness change alters a report calculation. The weight change refits the head with a shifted
preference. Neither changes the initial task prompt. In 31 Tank War pairs, the public states and
actions coincide. The reports help distinguish those cases. This selection favors observable
faults and cannot estimate how often either cause arises in play.

The judge sees complete action strings and up to 13 sampled observations. Each batch pairs one
episode from each game. The prompt excludes the original policy, seeds, labels and test outcomes.
For Adaptive, 52 Codex and 42 API batches needed a new judgment because the games requested
different evidence. The other batches reused the identical H or All4 request and answer.

Each of 32 profiles shares its probes across six episodes. The bank fixes one constrained GEPA
representation and one Meta-Harness observation edit per profile. Each used four search seeds.
SFT imitated the best qualifying exploratory episodes. GRPO used relative rewards within each
seed group. They shared ten training seeds during diagnosis and used twenty new seeds for the
final fit. [The score tables](data/policies.jsonl.gz) freeze these candidates at the action
interface. Replay does not refit weights or repeat the search. The table keys distinguish the
base head, weight faults, probe training and final fits.

For each side, 24 selection seeds rank the current policy and two candidates by wins, then total
auxiliary score. An exact tie favors the current policy. The evaluator locks both choices before
testing on 48 new seeds. Five net additional wins meet the practical target. A decrease counts
as a regression. Each method has 9,216 case-weighted test entries but only 768 distinct scenarios
in 16 paired blocks. The threshold is descriptive. Repeated entries are dependent.

[The index](data/index.jsonl), [seed splits](data/seeds.jsonl), profile records and vote files
are evaluator inputs. Keep them out of a blind judge's workspace. These are public development
examples with known labels. Evaluate generalization on new fault families and hidden seeds.
