# Griddly Spiders Exp 1 protocol

Status: the pilot and the scored run are done, and [RESULTS.md](RESULTS.md) reports them. This text is the
protocol they ran under, reviewed on [#289](https://github.com/HectorHHZ/llm-honing/issues/289). The budget
values the manifest leaves `null` were never set, so the results assume GPU prices and say where the run
departs from this text ([RESULTS.md, What differs from the protocol](RESULTS.md#what-differs-from-the-protocol)).

#289 asks whether System 2 can choose a repair for a Griddly Spiders release with lower regret than
round-robin, fixed alternation, UCB and always-cheapest, under the same budget. This is the Griddly panel of
#180. [The manifest](comparison-manifest.json) holds the identities and settings this text refers to.

## Game and model

The game is Griddly's `minigrid-spiders` (`griddly==1.6.7`, rules SHA-256 `c33b1271…`) with the
`spiders-full-state-v1` observation and a 100-tick limit, as `integrations/griddly/pins.json` pins it.
Every episode is recorded as `griddly-match-v1`, and it counts only if `audit_run` accepts it, which draws
every action again from the recorded reply. The adapter hash is pinned after the game changes below land,
since the suite change edits `scenarios.py` and the hash covers that file.

Every start is NanoJev (`C-Tianyu/NanoJev` at revision `047b927b`) or a fine-tune of it. Gates and reports
take the argmax action. An episode scores 1 if the gnome reaches the gem and 0 otherwise, and reports also
count wins, deaths and step limits separately (#289, step 5).

## Starts

| Start | Release | Role |
| --- | --- | --- |
| `clean` | C after epoch 3, weights `81d28132…` | Clean control |
| `weights-early` | C at 10% of epoch 1, weights `b4c931e6…` | Weights change |
| `weights-untrained` | Exp0 alternate checkpoint, weights `b67988c3…` | Weights change |
| `harness` | C after epoch 3, weights `81d28132…`, with the no-spiders harness `h-700950870662e46c` | Harness change |

The first three use the seed harness `h-8acca1670ab37f0b`: `history_steps: 3` and the default action
instruction. On seeds 40000 to 40024, `clean` won 91 of 100 episodes on layouts 0 to 3 and `weights-early`
won 71 ([results](https://github.com/HectorHHZ/llm-honing/issues/289#issuecomment-7656708020)). The
alternate checkpoint and the original release (`f68c47d6…`) choose WAIT at every argmax decision and play the
same games, so they count as one start. The alternate checkpoint is the one #289 names.

`clean` is a control. On those seeds C chose the teacher's action at all 627 of its unforced decisions on
layouts 2 and 3, so SFT on this teacher cannot raise it there. C also ignores the instruction text and the
history, so the harness methods have nothing to change either. GRPO learns from the game score instead of
the teacher, so it could still gain on layout 3, where C loses the same games the teacher loses.

None of the three faults first tried in `questions.json` and `controller.json` changed a single action of C.
#289 lists an observation-omission start. In Exp0 that fault hid a spider outside the harness files, so no
harness method could undo it.
[Brocoliman suggested](https://github.com/HectorHHZ/llm-honing/issues/289#issuecomment-7524972827) making what
the model sees a `controller.json` setting, and
[picked it](https://github.com/HectorHHZ/llm-honing/issues/289#issuecomment-7665174625) for the harness start.
`observed_objects` lists the object kinds the observation shows. The seed leaves it out and shows all of them.
The harness start, [`harnesses/no-spiders`](harnesses/no-spiders), lists `gem`, `gnome` and `wall`, so the
model never sees a spider; its `questions.json` is the seed's. It drops C from 44 to 34 wins on the 50 gate
seeds: paired, 0 wins, 10 losses and 40 ties, and each loss is a catch within 5 to 10 steps
([results](https://github.com/HectorHHZ/llm-honing/issues/289#issuecomment-7665788441)). Whether the setting
needs an RFC is still open on #289.

The setting is part of the adapter, so the harness start runs from its own worktree on the server and its
own work directory. The main worktree keeps the adapter its teacher runs were verified
under, since a replay refuses a run recorded by another adapter. Its teacher data is collected under its own
harness, so a label's input is what it sees. Hiding the spiders makes some inputs look the same to the model
while the teacher, which sees the spiders, labels them differently: 41 of the 3,154 distinct inputs. They are
left out of its training data, with the count recorded. Under the seed harness there are none. Its GPU stages
wait for the main queue to end. GEPA rewrites only instructions files, so it cannot undo a `controller.json`
setting, and only Meta-Harness can.

## Groups and seeds

Every start runs in every group, so a group keeps a clean run and its fault counterparts on the same seeds
(#289, step 1). The group is the independent unit of the analysis. A seed is `base + 1000 × layout + i`, each
group takes its own range of `i` in every block, and no two blocks overlap.

| Block | Base | Layouts | Use |
| --- | ---: | --- | --- |
| Warm-up | 60000 | 0 to 3 | Development starts for the frozen warm-up history |
| Optimization | 70000 | 0 to 3 | SFT and GRPO data, GEPA and Meta-Harness development episodes |
| Diagnostic | 76000 | 2, 3 | The episode System 2 diagnoses |
| Gate | 80000 | 2, 3 | The paired gate |
| Report | 90000 | 2, 3, 4 | Final outcomes on layouts 2 and 3; layout 4 is a separate transfer column |
| Pilot | 100000 | 0 to 4 | The bounded pilot only |

No block reuses a seed spent before Exp1: the suite's 1001 to 3044, the training and checking seeds 10000 to
10099, 20000 to 20024 and 30000 to 30299, the start check 40000 to 40024, and 50000 to 50024, which chose C's
epoch and the early snapshot.

Reports are scored on fresh seeds of layouts 2 and 3, the gate's layouts, and layout 4 is reported beside them
as a transfer column ([#289](https://github.com/HectorHHZ/llm-honing/issues/289#issuecomment-7796230691)). In
the pilot, on layout 4 seeds 104000 to 104049, `clean` won 22 of 50 and `weights-early` won 43, although
`weights-early` wins 10 fewer gate episodes: layout 4 measures transfer to a new layout more than the repair.
No report seed is a pilot seed.

The scored run has 8 groups of every scored start and one warm-up group of `clean`, `weights-early`,
`weights-untrained` and `gem-hidden`
([#289](https://github.com/HectorHHZ/llm-honing/issues/289#issuecomment-7828876910)). `pilot.py plan --group`
fixes a work directory's seeds, and `group_plan` defines them. Scored group `k`, from 1 to 8, takes these values
of `i`:

| Use | Block | Layouts | `i` | Episodes |
| --- | --- | --- | --- | ---: |
| Optimization | Optimization | 0 to 3 | 25(k−1) to 25k−1 | 100 |
| Meta-Harness search | Optimization | 2, 3 | the first 6 of the optimization range | 12 |
| Development | Optimization | 2, 3 | 500+10(k−1) to 509+10(k−1) | 20 |
| Diagnostic | Diagnostic | 2, 3 | k−1 | 2 |
| Gate | Gate | 2, 3 | 25(k−1) to 25k−1 | 50 |
| Report | Report | 2, 3 | 25(k−1) to 25k−1 | 50 |
| Transfer | Report | 4 | 50(k−1) to 50k−1 | 50 |

The warm-up group plays only in the warm-up block: optimization `i` 0 to 24 on layouts 0 to 3, then development
100 to 109, gate 200 to 224 and report 300 to 324 on layouts 2 and 3. It has no transfer column. `plan` refuses
to write a plan if two groups would share a seed, or if a group would reuse a pilot seed or a seed spent before
Exp1. A group's harness start, like the pilot's, runs in a work directory of its own, since its teacher data is
played under its own harness.

## Methods

| Method | Lever | Status before the pilot | Where it runs |
| --- | --- | --- | --- |
| GEPA | Harness | Runs with the existing `GEPAMethod`, `GriddlyTraceSource` for decision traces, and reflection through `ClaudeCliChatModel` on `claude-opus-5-5`. Rewrites `questions.json` only | Owner's machine |
| Meta-Harness | Harness | Runs with `ClaudeCodeProposer` on `claude-opus-5-5`. Its process handling is POSIX-only, so it needs the Claude CLI installed and logged in inside WSL | Owner's machine |
| SFT | Weights | The NanoJev SFT trainer that produced C, on teacher labels from optimization seeds. Limited to layouts 0 and 1 until gap 1 is fixed | Server |
| GRPO | Weights | `GriddlyRolloutProvider` exists, limited by gap 1. From `weights-untrained` every rollout loses, so GRPO has no advantage to learn from there | Server |
| direction_edit | Weights | The NanoJev trainer exists and reads typed decisions, which Griddly demonstrations produce. Not yet run on Griddly. The pilot decides | Server |
| Keep-current | None | Always available, and the fallback after a failed gate | None |

A method that runs and fails stays in the table with its cost. A method that cannot run on Griddly is listed
as unsupported, apart from the methods that ran.

## Missing game capabilities

#289 asks for these to be recorded on the issue before any shared interface changes.

1. Optimization cannot reach layouts 2 and 3. `GriddlySuite` refuses splits that share a layout, and the
   demonstration and rollout providers read train tasks only. Brocoliman
   [agreed](https://github.com/HectorHHZ/llm-honing/issues/289#issuecomment-7597170290) to train on layouts 0
   to 3 with seeds kept apart from the gates, but the providers reach only layouts 0 and 1, which every start
   except `weights-untrained` already wins. GEPA skips a minibatch with a perfect score, so it is affected
   too. The proposed fix stays in the Griddly backend: train and val may share a layout when their seeds
   differ, and the heldout layout belongs to heldout alone.
2. The harness start needs an `observed_objects` setting in the Griddly adapter, local so far and open on #289
   (see [Starts](#starts)).
3. `GriddlyTraceSource` lets GEPA, Meta-Harness and System 2 read each decision of an episode.
   `ClaudeCliChatModel` sends every LLM call through the owner's Claude Code login, so no API key goes onto
   the server.

The scored run used the backend changes for all three, which are in a pull request of their own, [#315](https://github.com/HectorHHZ/llm-honing/pull/315).

## Hindsight table

For each start `s` and group `g`:

1. Run `s` on the report seeds of `g`. This is the baseline.
2. Run each method from `s` on the optimization seeds of `g` within the method allowance. Keep every
   candidate, including one that proposes nothing or stops with an error.
3. Gate each candidate against `s` on the gate seeds of `g`, paired by seed. The candidate passes on a strict
   increase in wins. A failed or missing candidate leaves `s` in place.
4. Run each candidate that passed on the report seeds of `g`.
5. The gain of a method is the report wins of its result minus the report wins of `s` on layouts 2 and 3, as a
   fraction of those report episodes. Keep-current gains 0. The same difference on layout 4 is the transfer
   column, reported beside the gain and never used to score a chooser.

No chooser sees steps 2 to 5 for a scored group before its choice is locked in `choices.json`.

## Choosers

Round-robin, fixed alternation, UCB and always-cheapest use the choice functions in
`honing.campaign.baselines` with the frozen warm-up history (`honing-warmup` version 1). The release and
every chooser are reset for each scored start (#180, step 5).

System 2 diagnoses one episode of `s` on the diagnostic seed of `g` with `scripts/system2/diagnose.py` and
`claude-opus-5-5`, in the probe mode. On Griddly that mode found the right component 30 of 30 times in the
Exp0 API follow-up, which used `gpt-6.1-sol`. The corrected attribution rule applies (#289, step 2): a
weights cause needs the recorded probabilities to disagree with the clean-weights replay and match the
alternate replay. A harness cause selects the harness lever and a weights cause the weights lever. Within the
lever, System 2 takes the method with the higher warm-up gain per dollar, and the cheaper one on a tie. Any
other cause keeps the current release and is reported as an abstention. The diagnosis and its probes are
charged to System 2.

Griddly has no controller start, so its controller-only panel is empty. Exp0's controller condition stays
outside this comparison.

## Budget and cost

The budget is in dollars, following #167. GPU time is priced per device at a rate declared before the
pilot. Each LLM call is priced at the CLI's `total_cost_usd`, the session's API list price. That figure is
labelled an estimate, because the login may be on a subscription. Two GPUs are used: the server's for
training, gates, reports and probes, and the owner's laptop GPU for the harness methods' development
episodes. Wall time, episodes, tokens and unused budget are recorded too.

The total cap per start, and its diagnosis and probe, method and evaluation allowances, are set after the
pilot and are the same for every chooser. The warm-up's cost is reported and spread evenly over the scored
starts and the five choosers. The hindsight oracle is a reference and pays nothing.

## Analysis

For each scored start and chooser, the results give the chosen method, the accepted gain, the total cost, the
raw regret (the best available gain minus the chosen gain) and the gain per dollar. Intervals come from a
paired bootstrap over groups, 10,000 draws, for System 2 minus each baseline. Each is a two-sided 95%
interval, Bonferroni-adjusted over the four contrasts. The clean control, abstentions and unsupported methods
are reported separately.

## Pilot

The pilot is bounded, and every attempt is kept. It settles:

- whether the starts can be scored on layout 4 (see [Groups and seeds](#groups-and-seeds));
- one end-to-end run of each method from each start, which is the capability table's evidence and gives the
  caps their costs;
- the gate size, the report size and the number of groups. Brocoliman
  [agreed](https://github.com/HectorHHZ/llm-honing/issues/289#issuecomment-7601309166) that four gate seeds
  per layout is small.

The lead then freezes the manifest.

### How the pilot runs

The pilot uses only the pilot block. Each use of a seed takes its own range of `i`:

| Use | Layouts | `i` | Tasks | Suite and split |
| --- | --- | --- | ---: | --- |
| Optimization | 0 to 3 | 0 to 24 | 100 | `pilot` train, `development` train |
| Development | 2, 3 | 100 to 109 | 20 | `development` val |
| Gate | 2, 3 | 500 to 524 | 50 | `pilot` val |
| Diagnostic | 2, 3 | 600 | 2 | `diagnostic` val; System 2 diagnoses the layout 2 episode, layout 3 is a second reading |
| Report | 4 | 0 to 99 | 100 | `pilot` heldout; the pilot plays 0 to 49 |

[`pilot.py`](pilot.py) runs each stage and writes the two suites to [`tasks/`](tasks). A method sees only
optimization seeds. The weights methods train on the `pilot` train split, and GEPA develops on the
`development` suite. The gate and report seeds reach a candidate only after it is fixed.

The server lends one GPU at a time, and the NanoJev trainer refuses a GPU that any other process uses. So at
most one decision server runs at a time, and none during training. Other users' jobs take idle GPUs within
minutes, so [`run-pilot.sh`](run-pilot.sh) gives each stage the first idle GPU of a short list, and GRPO
may train on another idle GPU of that list when its rollouts end. The candidate and its start are each evaluated
alone on the gate seeds, and the gate pairs the two runs by seed with Honing's `WinLossSelector`. Argmax play
on a seeded level makes them a matched pair. A candidate passes when it wins more seeds than it loses.

- SFT: the clean rule-teacher runs of the 100 optimization tasks, plus one noisy-teacher episode for each
  layout 2 and 3 optimization task at each of the rates 0.1, 0.2, 0.3, 0.4 and 0.5
  ([`noisy_teacher.py`](noisy_teacher.py), `pilot.py noisy-teacher`). A noisy episode takes a random legal
  action with that probability and the teacher's action otherwise, and every state it visits is labelled with
  the teacher's action, as C's data was built. The random actions reach off-route states a clean teacher never
  visits. The 250 episodes gave 5,049 decisions, and with the clean runs 4,200 distinct model inputs, none with
  two labels. The tasks whose seed ends in 0 or 5 are the validation split, as in C's recipe. SFT trains for up
  to 20 epochs within the allowance below, stops after 2 epochs in a row without a better validation loss,
  and keeps the epoch with the best validation loss. The first pilot
  attempts trained 2 epochs on the clean runs alone, about 225 steps on 449 distinct inputs, and changed none
  of the early start's 554 gate moves. They are kept as `cells/<start>/sft.first-recipe`.
- direction_edit: the direction toward the teacher's labels on the clean runs, at strength 1.
- GRPO: 8 sampled episodes of each optimization task from the start, then 2 epochs, within the allowance
  below. Each action is drawn from the model's own probabilities, which is temperature 1. The rollouts are
  collected eight tasks at a time, taking the layouts in turn, and stop at the first round boundary past half
  the allowance. A task whose episodes all end the same way has no advantage to learn from, so its group is
  left out of the batch and the rounds go on to new tasks; if no group differs, the run fails, and that failure
  is its result ([#289](https://github.com/HectorHHZ/llm-honing/issues/289#issuecomment-7796230691)). The pilot
  drew 4 episodes a task and kept every group: from `clean` and `harness` no group differed. Training stops
  once the allowance is spent. Each episode's reward is its native Spiders return: +1 for reaching the gem,
  -1 when a spider catches the gnome, and 0 at the step limit. This was agreed on #289 before any GRPO run,
  the same for every start. The grade, 1 for a win and 0 otherwise, would give a start that never wins no
  signal at all.
- GEPA: 10 moves with [`configs/gepa.json`](configs/gepa.json) on the owner's machine. Minibatches of 3 come
  from the optimization tasks, and GEPA's own validation, which is the gate of that run, uses the 20
  development tasks. The harness it ends with is then gated and reported on the server like every other
  candidate. The reflection prompt is the one the 2026-11-07 Griddly GEPA run used: it asks for the whole
  `questions.json` back as JSON with only the action string changed. Without it, GEPA's default prompt
  returns plain text, the runner refuses every child harness, and the moves are spent for nothing. That
  first attempt from the untrained start is kept in its cell with its cost.
- GEPA from the harness start uses [`configs/gepa-harness.json`](configs/gepa-harness.json), the same
  config started from the no-spiders harness.
- Meta-Harness: 3 moves with [`configs/meta-harness.json`](configs/meta-harness.json) on the owner's machine,
  from every start. The proposer is Claude Opus 5.5 in Claude Code inside WSL. It searches on 12 optimization
  tasks, the first six seeds of layouts 2 and 3, with 25 episodes a move. Its own gate is the 20 development
  tasks, which it never sees. It runs no evaluations, so it has only Read, Glob, Grep, Write and Edit, and it
  may not read or edit the home directory or anything under `/mnt`, where the gate and report results are.
  Honing does not meter its sessions, so `pilot.py import-harness` reads each session's cost and tokens from
  its log and labels the total an estimate. A harness candidate is gated and reported on the server like
  every other candidate: the start's weights playing under the candidate's harness.

Every method gets the same allowance from a start, as #180 sets: 4 GPU-hours for SFT and for GRPO
([#289](https://github.com/HectorHHZ/llm-honing/issues/289#issuecomment-7812990901)). A method that stops
early, SFT on its patience or GRPO when no group differs, records the time it left unused. The pilot is not
scored and keeps the allowances it ran with: 4 GPU-hours for SFT and 1 for GRPO. The first proposal on #289
was 1 GPU-hour for both. SFT on the noisy data covers about one epoch an hour, so that first
allowance stopped it inside epoch 1 from every start but `harness`, which has fewer distinct inputs. Those
runs are kept as `cells/<start>/sft.cap-1h`, beside their evaluations and gate verdicts. The allowance counts the
time the method holds a GPU: GRPO's rollouts and training, and SFT's training. Waiting for a free GPU is not
counted. A run stops at the first training step past its allowance, then validates (SFT) and saves, so its
recorded GPU time can exceed the allowance by that last step, validation and save. An epoch cut short is
marked partial in the checkpoint's history.

A candidate that fails the gate gains 0, so only the candidates that pass are reported, each beside its
start. The pilot reported on the first 50 layout 4 seeds of the pilot block. Every decision server uses
NanoJev's reference inference, which scores each candidate action's full path, so the cost of a decision
grows with the state. A layout 4 decision takes about 0.9 s on the server's GPU, against 0.2 s on layouts 2 and 3,
and 100 seeds would take about 2 hours per model. The token-tree inference was slower still on this server,
and switching inference mid-pilot would change the gate pairs. The scored run uses the report size fixed
after the pilot.

## Where it runs

The owner's machine runs every LLM call and the harness methods' optimization loops: serving on the laptop GPU,
native Griddly in WSL, and the Windows Claude CLI. The server runs training, every gate and report episode,
and the probes that need served weights, on one GPU in the owner's directory. Every candidate's gate and
report runs on the same server setup, wherever the candidate was made.

On the server each queue, `run-pilot.sh`, holds one GPU at a time and takes the first idle GPU of the list it
is given, so two or three queues can run at once on different GPUs. The server's disk keeps only a few
candidates at once, so with `EXP1_PRUNE=1` the queue deletes a candidate's weights when its gate rejects it or
its reports are done. The cell keeps the weights' hash and records what was deleted. `run-groups.sh` sets up
and runs the server's work directories one after another, and `run-harness-methods.sh` runs GEPA and
Meta-Harness from a group's starts on the owner's machine, each config pointed at that group's suites.
`run-system2.sh` plays the diagnostic episodes and writes System 2's inputs and probes on the server, and the
diagnosis runs on the owner's machine ([RUNBOOK.md](RUNBOOK.md)).
