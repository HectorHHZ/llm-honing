# Which component should change after a game decision?

[Autonomous diagnosis](autonomous/README.md) compares Pure, H, W and Full on 192 failed games.
It includes the recorded Codex requests, probe choices, accuracy and costs.

## Earlier fixed-state comparison

This benchmark compares two ways to recommend a change to a NanoJev policy. Both methods
start with the same model response for each episode. **Record only** uses its component
recommendation. **Replay** tests three temporary harness edits at one labeled decision and
uses the change in the reference action's probability. The pipeline ends at the recommendation.
An offline evaluator checks whether the recommended intervention recovers the reference action.

## Reproduce the results

Run these commands from the repository root with Python 3.10 or later. Only `build` needs Node.js
(tested with Node 23). The offline commands use the standard library and the included game integrations.

```sh
bench=scripts.system2.game_diagnosis
python -m "$bench" dataset > episodes.jsonl
python -m "$bench" build > rebuilt.jsonl
cmp episodes.jsonl rebuilt.jsonl
for bank in codex api
do
  python -m "$bench" verify --bank "$bank"
  python -m "$bench" results --bank "$bank"
  python -m "$bench" interval --bank "$bank"
  python -m "$bench" decisions --bank "$bank" > "$bank-decisions.jsonl"
done
```

`build` runs the game engines, checks that each pair has the same state before the focal action
and reconstructs all reports for the temporary edits. It checks the complete traces and the event
records against the fixtures. `verify` checks the dataset hash, request hashes and scores.
The [index](data/index.jsonl), [events](data/events.jsonl), [tables](data/policies.jsonl.gz)
and answer files are evaluator inputs. Keep them outside the judge's workspace.

## Results

The two runs used gpt-6.2-sol and gpt-5.4-mini-2026-03-17. Each judge supplied 288 independent
responses, one per episode. The same response supplies both methods.

| Judge | Game | Record only | Replay | Change in points (95% interval) |
| --- | --- | ---: | ---: | ---: |
| Codex | Tank War | 76/96 | 91/96 | +15.6 (+7.3, +24.0) |
| Codex | REA-Issac | 82/96 | 68/96 | -14.6 (-22.9, -6.2) |
| Codex | Both | 158/192 | 159/192 | +0.5 (-5.2, +6.8) |
| GPT-5.4-mini | Tank War | 59/96 | 86/96 | +28.1 (+18.8, +37.5) |
| GPT-5.4-mini | REA-Issac | 44/96 | 70/96 | +27.1 (+14.6, +39.6) |
| GPT-5.4-mini | Both | 103/192 | 156/192 | +27.6 (+19.8, +35.4) |

| Judge | Method | Harness fixed / 96 | Weights fixed / 96 | Of these, compensated / 96 | False flags / 96 | Detected and fixed / 192 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Codex | Record only | 81 | 77 | 0 | 12 | 128 |
| Codex | Replay | 84 | 75 | 9 | 12 | 112 |
| GPT-5.4-mini | Record only | 29 | 74 | 1 | 11 | 58 |
| GPT-5.4-mini | Replay | 79 | 77 | 7 | 11 | 75 |

A probability increase can leave the action unchanged. On REA-Issac dataset line 69 the model
held fire instead of shooting east. With the aim edit, the probability of shooting east rose
from 2.8% to 23.9%. The policy still held fire. The Codex replay recommended a harness change,
so the evaluator counted a failure.

## How to read one example

Each [dataset](data/dataset.jsonl.gz) line contains only `trajectory` and `label`. Each trace
entry holds the tick, candidate report IDs, selected index and public state. The report ID is
`60 * progress + 12 * aim + 4 * danger + opportunity`. The four fields range from zero to
6, 4, 2 and 3. A lower danger value is better. The [prompt](data/diagnose.txt) documents the
action spaces and the public state. The JSONL line index, `batch` and `at` start at zero.

Each seed contributes three episodes. A task-adapted policy won the control episode. Changing
one report calculation or one set of head weights produced the same non-win outcome for that
seed. Of 194 screened scenarios, 96 were retained. Each game contributes 48 seeds across two
difficulties and four intervention families. Each combination has six seeds.

- Tank War uses 18 joint drive, turn and fire options against a scripted opponent. Seed parity
  selects the seat. Difficulty changes the opponent's reaction time and awareness of shells.
  Interventions affect progress, alignment, missed attacks or ineffective attacks.
- REA-Issac runs from the dungeon entrance to the Warden, death or the 1,800 tick limit.
  Hard mode adds one chaser per combat room and increases enemy speed by 12 percent.
  Interventions affect progress, alignment, attack opportunity or danger.

The focal decision is the first action that differs from the winning control. The evaluator
takes the control's action at that state as the reference. This is one action on a winning
path. Other actions may work too. The two interventions can diverge at different times.
For the control, the index alternates between their two locations in sorted seed order per game.
In 65 of the 96 Tank War interventions the first action already differs. In REA-Issac the first
difference occurs on 56 movement and 40 shooting decisions. Movement precedes shooting in the
log even when both decisions share a tick. We score only the first differing stream.

## Diagnosis

The judge sees every action, up to thirteen sampled observations and the focal decision with
all candidate reports. It sees no explicit outcome, seed, original policy, reference action or
intervention label. Later actions and observations may indicate the outcome. The judge reviews
a completed episode. A separate yes/no field indicates whether it would flag the focal decision.
The main comparison gives both methods the same preselected errors. Both have to recommend
a component even when the flag is negative. This separates detection from diagnosis.

Each answer also chooses three distinct edits from five. The first three recompute reports
from the live state before the decision. The other two only change wording.

| Edit | Tank War | REA-Issac |
| --- | --- | --- |
| path | Recompute gain to a nearer waypoint | Estimate progress from preferred range |
| aim | Recompute heading error | Revise movement alignment or shot direction and opportunity |
| danger | Check intercept and muzzle clearance | Extend the hazard forecast |
| risk_first | Lead with collision risk and attack quality | Same |
| safety | Express danger as safety | Same |

The frozen NanoJev revision is `047b927b30882a1138fc504821b82ac145a4b81a`. We held the
backbone fixed and fitted the scalar head on synthetic maneuver preferences. A weight
intervention shifts that head toward a different preference. The acting policy scores each
candidate with the yes-minus-no logit for the usefulness of the maneuver. It chooses the first
maximum. The fixture caches all 420 reports for each of the three wordings per head. No new
training or model download is needed. These are scores from task-adapted heads.

For each edit, replay keeps the state, actions and active weights fixed. It reads the
reference probability from a softmax over the action scores with temperature 1. Duplicate
reports count once per action. This is an uncalibrated diagnostic probability. Play is greedy.
Replay recommends the harness if the largest probability increase exceeds 0.05. Otherwise it
recommends weights. Ties follow proposal order. The LLM never sees the reference action.
Replay uses it in the numerical test, so this comparison assumes access to a labeled decision.

## Evaluation

The evaluator applies the same rule to both recommendations. For harness, it uses the proposed
edit with the highest reference probability. For weights, it restores the original head with
the current reports. **Success requires a change to the reference action at rank one.** An
increase in probability alone is insufficient. Record only picks the component before any
test. The evaluator can still use all three tests to score its harness recommendation.

Restoring the original head guarantees recovery on the weight interventions by construction.
The harness proposals have no such guarantee. This favors a weight recommendation. The
`with_restoration` column also allows restoration of the original harness when recommended.
It counts a compensating edit on a weight intervention as a success. The `compensated` count
is part of `weights_fixed`. The `flagged_fixed` count treats missed detections as failures.
The shared flag gives a single false alarm count on the 96 unmodified controls.

The results include always choosing either component and replay margins of 0, 0.01 and 0.10.
The 95% percentile intervals use 10,000 paired bootstrap samples of seeds within each game.
They describe variation across these scenarios. They do not capture new fault families or
variation across model calls. These selected public examples cannot establish the natural
frequency of a fault, its cause, the benefit of training, or a change in full-game win rate.

## Run a new judge

```sh
python -m scripts.system2.game_diagnosis requests > requests.jsonl
python -m scripts.system2.game_diagnosis score --answers answers.jsonl
```

Send the prompt and schema only. Retain `batch` and `sha256` locally. Return them with
the JSON object in `answer`, one line per request in the original order. The optional Honing
ChatModel adapter needs the litellm extra and can incur charges. It sends the schema in a
system message. The original runs used structured outputs. Reruns can give different answers.

```sh
python -m scripts.system2.game_diagnosis.judge --model "$MODEL" --api-key-env MODEL_KEY --out answers.jsonl
```

## Matched reference and full-game evaluation

The second study reuses all 288 rows. At the first divergence it adds one action index
from a winning trajectory to the prompt. There are no intervention hints. This setting
assumes that a reviewer has supplied a focal decision and a valid alternative. Other
choices may also win. Both judges see the same prompts. Each judge supplies one component
and three edits. All paired rules use its same three edits, in the same order.

| Rule in the case export | How to select and apply an intervention |
| --- | --- |
| `first` | Use the LLM's component and its first harness edit if applicable. This is the pure prompt baseline. |
| `direct` | Use the LLM's component. For harness, use the proposal with highest reference probability. |
| `prob` | Use the best harness proposal if the probability gain exceeds 0.05. Otherwise use SFT. |
| `rank` | Use the proposal with the best reference rank if it improves that rank. Otherwise use SFT. |
| `top1` | Use a proposal if it makes the reference action first. Otherwise use SFT. |
| `base`, `always_sft` | Keep the original faulty policy or always use the trained head. |

For ties in rank use the highest target probability, then proposal order. Ties in policy scores
go to the first candidate. The provided `comparison/rollouts.jsonl` contains the fixed score
table after a previously trained SFT update for each of 32 profiles. Each table has 420 entries.
The tables were verified against the original scores plus the projection of the learned update.
All rules use the same SFT intervention for a given profile. Training seeds are separate.
The diagnosis pipeline does not see the profiles, outcomes, interventions or original head.

The `local` count measures exact reference recovery at the supplied state after applying the
selected edit or trained head. The `oracle` sensitivity check substitutes the original head for
SFT. Top-1 tests the local scoring criterion directly, so a higher local count alone gives
limited evidence. The evaluator separately deploys the selected change from the first frame
and records a win on the original seed (`original`) and wins on 32 new seeds (`new`).
Within each game, two difficulty levels and four intervention families give eight blocks.
Each block shares its 32 new scenarios across six original seeds and two intervention types.
This gives 512 distinct scenarios. The 6,144 recommendation–scenario pairs per method reuse
outcomes. Report the mean of the 16 block win rates. For a paired 95% interval, resample
blocks within each game 10,000 times. For local recovery and original wins resample the 48
original seeds per game with both interventions together. Results are conditional on these
selected failure cases, fault families, SFT updates and single sets of model answers.

The `blind` rows reuse the original proposals. `fixed_direct` substitutes only the new
component recommendation. These rows still use the reference in the harness evaluator.
For an additional sensitivity test, a separate action request includes the current reports,
public state and up to four earlier decisions. It omits the chosen action, reference,
outcome and future. The `pred_*` rules use this prediction with the old proposals and skip
intervention if it equals the current action. The evaluator always scores against the original
reference. The location is still supplied. A disagreement on a control is a false flag.
The 287 distinct matched prompts and 140 distinct prediction prompts are reused across
identical inputs. A second model can supply predictions with `--other-labels`.

Run from the repository root. These commands use the saved model answers.

```sh
bench=scripts.system2.game_diagnosis
for bank in codex api; do
  python -m "$bench.ablation" verify --bank "$bank"
  python -m "$bench.ablation" cases --bank "$bank" > "$bank-cases.jsonl"
  python -m "$bench.ablation" results --bank "$bank"
  python -m "$bench.paired" --bank "$bank" --method prob --baseline direct
  python -m "$bench.paired" --bank "$bank" --method top1 --baseline prob
done
python -m "$bench.ablation" requests > model-inputs.jsonl
python -m "$bench.ablation" replay
python -m "$bench.one_step"
```

The last two commands need Node.js. The replay verifies 8,512 complete games
(32 profiles × 38 seeds × 7 policies). The single-action control forces the reference
at the supplied decision once and then resumes the original faulty policy. It wins 28/96
Tank War games and 5/96 REA-Issac games. To use another judge, send only each exported
prompt and schema. Join the responses by key using the format in `comparison/codex.answers.jsonl`.
Pass the resulting file with `--answers` to `ablation cases`. The blind comparisons continue
to use the original bank unless its blind responses are also replaced.

Native comparison requires exact state equality within each pair. Cross-platform replay
accepts the pinned ordered digest sequences observed on arm64 macOS and x86 Linux, since
trigonometric results differ in the last bits. Only the two equivalent Tank War heading
representations of 180 degrees are normalized. All actions, reports, variants and outcomes
must still match. A new platform with a different state digest will fail closed.

## Diagnosis from an entire episode

The third experiment asks the judge to find a decision and suggest an alternative.
The record contains every decision in order, including the visible state, legal candidate
reports and chosen index. It omits the outcome field, seed, pairing, injected fault, location,
reference action and original policy. Later states can still reveal the outcome. All methods
share a single response per episode. See the [frozen design](full_episode/protocol.md).

1. Export the requests with `python -m scripts.system2.game_diagnosis.trajectory`. Send only
   the prompt and schema. Save one answer per line with the original batch and SHA-256.
2. For each positive flag, check that the row and proposed action are legal zero-based
   indices. The alternative must differ from the actual action. Keep the current policy
   for an unusable suggestion or a negative flag. Include these cases in the denominator.
3. Restore the current policy at the selected row. Evaluate the three edits on its reports
   using the judge's proposed action. Only the separate evaluator uses the original
   divergence, reference or label. A different location can still lead to a useful change.
4. Deploy each recommendation from game start on the original seed and on the fresh
   block of test seeds. Report wins and action recovery on the 192 failures. Report false
   flags on all 96 winning controls. The latter have no injected failure.

The `blind_` methods use the judge's location and alternative. The `known_` comparison uses
the earlier matched prompts, provided locations and reference actions on the same fresh
maps. The prompts and visible context also change between these two settings. For all
methods, flag, valid and location counts describe the new blind response. The remaining
columns describe the specific intervention. The `harness_first` and `harness_best` controls
keep weights fixed. The `always_*` controls bypass the response. A component match counts
an edit of the injected component. A win can result from compensation in another component.

The suffix selects the weight intervention. The old SFT head used exploratory demonstrations.
The new SFT head fits synthetic preferences over all report pairs with a common utility rule.
This provides domain knowledge and directly exploits the structure of the report space.
GRPO starts independently from the current head. It uses 360 game rollouts per profile.
Both update only a scalar scoring head on frozen NanoJev features. See the
[training protocol](full_episode/training.md). The comparison does not match training costs.

Run the following from the repository root. The probe and replay commands need Node.js.
The replay checks 32 profiles, 38 maps and nine policies. The 512 fresh maps differ from
those in the matched-reference study above. The primary interval compares probability
replay with the first proposal under the new SFT intervention.

```sh
bench=scripts.system2.game_diagnosis
for bank in codex api; do
  python -m "$bench.full" probes --bank "$bank" | cmp - "scripts/system2/game_diagnosis/full_episode/$bank.probes.jsonl"
  python -m "$bench.full" verify --bank "$bank"
  python -m "$bench.full" cases --bank "$bank" > "$bank-full.jsonl"
  python -m "$bench.full" results --bank "$bank"
  python -m "$bench.full" interval --bank "$bank"
done
python -m "$bench.full" replay
```

For another judge, copy the full_episode directory to a work area and replace the answers
for one bank. Regenerate the probes in that copy. Pass `--root` with that directory to
`full probes`, `full results` and `full cases`. The known-reference sensitivity check
continues to use the corresponding recorded bank.

### Exploratory check on winning controls

After observing the Codex false flags, we ran an additional 672 episodes without any
new model calls. For each of the 96 controls we evaluated the current policy, five
harness edits and the preference SFT head. The control's current weights equal those
in the corresponding harness-only condition. The preference fit uses only the current
scores and fixed report preferences. Its scores agree across all such profiles in
each game. For each rule, a lost win means the change turned a win into a loss, draw
or timeout. This test is separate from the main failure-conditional win rates.

```sh
bench=scripts.system2.game_diagnosis
python -m "$bench.controls" replay | cmp - scripts/system2/game_diagnosis/full_episode/controls.jsonl
for bank in codex api; do
  python -m "$bench.controls" cases --bank "$bank" > "$bank-controls.jsonl"
done
```
