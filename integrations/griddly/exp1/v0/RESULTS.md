# Griddly Spiders Exp 1 results

System 2 had the lowest regret of the five choosers over the 8 scored groups of
[#289](https://github.com/HectorHHZ/llm-honing/issues/289). Part of its margin comes from how the
[protocol](PROTOCOL.md) defines weights evidence (limitation 1). Summed over the three fault starts, its mean
regret per group was 0.18, against 0.27 for UCB, 0.84 for round-robin, 0.91 for fixed alternation and 1.05 for
always-cheapest. Each difference, System 2 minus a baseline, has a Bonferroni-adjusted 95% interval below zero.
With a correct diagnosis on every start, the lever rule would have had regret 0.

| Chooser | Regret per group, 3 fault starts | Regret per group, clean | Gain, 24 fault cells | Cost, 24 fault cells | Gain per dollar |
| --- | ---: | ---: | ---: | ---: | ---: |
| System 2 | 0.178 | 0.000 | 6.94 | $54.43 | 0.127 |
| UCB | 0.273 | 0.003 | 6.18 | $90.89 | 0.068 |
| Round-robin | 0.836 | 0.001 | 1.67 | $50.19 | 0.033 |
| Fixed alternation | 0.909 | 0.000 | 1.09 | $46.61 | 0.023 |
| Always-cheapest | 1.045 | 0.000 | 0.00 | $4.06 | 0.000 |
| System 2 with a correct diagnosis | 0.000 | 0.000 | 8.36 | $78.71 | 0.106 |

| Contrast, regret per group | Mean | Bonferroni-adjusted 95% interval |
| --- | ---: | --- |
| System 2 − UCB | −0.095 | [−0.200, −0.017] |
| System 2 − round-robin | −0.658 | [−0.738, −0.606] |
| System 2 − fixed alternation | −0.731 | [−0.843, −0.654] |
| System 2 − always-cheapest | −0.868 | [−0.980, −0.785] |

Regret is the best gain in the group's hindsight table less the chosen method's gain. Each interval is a paired
bootstrap over the 8 groups with 10,000 draws, two-sided at 98.75% so that the four contrasts together hold at
95%. [`regret_scored.py`](regret_scored.py) computes both tables from the hindsight tables and the diagnoses,
and the evidence release holds its output (see [Evidence](#evidence)).

## Hindsight table

Gain is the candidate's report wins less the start's, over the 50 report tasks on layouts 2 and 3. It is 0
when the gate keeps the start. Transfer is the same difference on 50 layout 4 tasks that no method trained or
was gated on, and it never scores a chooser. The interval is a 95% t interval over the 8 groups. Costs are means
per group and include the candidate's gate evaluation.

| Start | Method | Passed the gate | Gain, mean [95% interval] | Gain by group, g1 to g8 | Transfer | Server GPU-h | Laptop GPU-h | LLM $ |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| weights-untrained | SFT | 8/8 | +0.595 [+0.495, +0.695] | +0.52 +0.64 +0.58 +0.50 +0.48 +0.86 +0.58 +0.60 | +0.22 | 4.10 | 0 | 0 |
| weights-untrained | GRPO | 0/8 | 0 | 0 in every group | 0 | 4.43 | 0 | 0 |
| weights-untrained | direction_edit | 0/8 | 0 | 0 in every group | 0 | 0.25 | 0 | 0 |
| weights-untrained | GEPA | 0/8, no candidate | 0 | 0 in every group | 0 | 0 | 0.52 | 2.72 |
| weights-untrained | Meta-Harness | 0/8, no candidate | 0 | 0 in every group | 0 | 0 | 0.60 | 2.44 |
| weights-early | SFT | 6/8 | +0.178 [+0.075, +0.280] | +0.20 +0.16 +0.20 0 0 +0.26 +0.34 +0.26 | −0.41 | 4.00 | 0 | 0 |
| weights-early | GRPO | 0/8 | 0 | 0 in every group | 0 | 2.90 | 0 | 0 |
| weights-early | direction_edit | 0/8 | 0 | 0 in every group | 0 | 0.10 | 0 | 0 |
| weights-early | GEPA | 0/8, no candidate | 0 | 0 in every group | 0 | 0 | 0.08 | 1.19 |
| weights-early | Meta-Harness | 0/8, no candidate | 0 | 0 in every group | 0 | 0 | 0.15 | 2.04 |
| harness | Meta-Harness | 8/8 | +0.273 [+0.233, +0.312] | +0.26 +0.22 +0.28 +0.22 +0.32 +0.26 +0.36 +0.26 | +0.36 | 0.12 | 0.20 | 1.56 |
| harness | SFT | 0/8 | 0 | 0 in every group | 0 | 3.26 | 0 | 0 |
| harness | GRPO | 0/8, failed in 8 | 0 | 0 in every group | 0 | 0.51 | 0 | 0 |
| harness | direction_edit | 0/8 | 0 | 0 in every group | 0 | 0.16 | 0 | 0 |
| harness | GEPA | 0/8, no candidate | 0 | 0 in every group | 0 | 0 | 0.08 | 1.17 |
| clean | SFT | 1/8 | −0.003 [−0.008, +0.003] | 0 in g1 to g7, −0.02 in g8 | +0.05 | 3.97 | 0 | 0 |
| clean | GRPO | 0/8, failed in 7 | 0 | 0 in every group | 0 | 0.45 | 0 | 0 |
| clean | direction_edit | 0/8 | 0 | 0 in every group | 0 | 0.15 | 0 | 0 |
| clean | GEPA | 0/8, no candidate | 0 | 0 in every group | 0 | 0 | 0.07 | 0.58 |
| clean | Meta-Harness | 0/8, no candidate | 0 | 0 in every group | 0 | 0 | 0.17 | 2.07 |

The best method was SFT from both weights starts and Meta-Harness from the harness start. From the clean
control nothing gained, as the protocol expected. GEPA proposed no candidate in any of its 32 runs. Meta-Harness
proposed one only from the harness start, the same edit in all 8 groups: it puts `spider` back into
`observed_objects`. A GRPO run fails when, in none of its 100 tasks, a group's 8 rollouts end differently. That
happened from the clean start in 7 groups and from the harness start in all 8.

[`summarize.py`](summarize.py) writes this table from the 16 group tables.

## Choices

The baselines read the frozen warm-up ([`warmup.json`](warmup.json), `honing-warmup` version 1, SHA-256
`0f15ab60…`): one group of the clean, weights-early and weights-untrained starts and of the gem-hidden harness
fault, each move's reward its gate gain when published and its cost priced as below. SFT had the highest warm-up
gain per dollar (0.053) and Meta-Harness the only other positive one (0.024). Round-robin and alternation depend
on the order of the arms, so they are averaged over all 120 orders.

| Chooser | Pick from every start |
| --- | --- |
| Round-robin | Each of the five methods in 24 of the 120 orders |
| Fixed alternation | GEPA or Meta-Harness, 60 orders each |
| UCB | SFT |
| Always-cheapest | direction_edit |
| System 2 | By diagnosis, below |

System 2 used `scripts/system2/diagnose.py` in the probe mode, with Opus 5.5 through the local Claude CLI, on
each start's layout 2 diagnostic episode. The layout 3 episode was a second reading and agreed in all 32 cases.
Every group gave the same answers:

| Start | Cause | Method | Gain, mean over groups |
| --- | --- | --- | ---: |
| clean | uncertain | keep current | 0 |
| weights-early | uncertain | keep current | 0, where SFT gained +0.18 |
| weights-untrained | weights | SFT | +0.595 |
| harness | harness | Meta-Harness | +0.273 |

The harness lever went to Meta-Harness because of its warm-up gain on the gem-hidden start, the only warm-up
start where a harness method passed the gate. The diagnoses and probes cost about $1.01 of LLM calls per group,
and the probes' replays about $0.06 of server GPU time per start. Both are charged to System 2.
[`choices.json`](choices.json) lists every chooser's pick by group and start.

## Costs and prices

The manifest leaves both GPU prices unset, so the results assume $1 per server GPU-hour and $0.25 per laptop
GPU-hour. LLM calls are priced at the CLI's `total_cost_usd`, the API list price. That is an estimate, since
the calls went through a Claude Code login rather than the API. The ranking of the choosers is the same at every price on the grid, $0.25 to $4
per server GPU-hour and $0 to $1 per laptop GPU-hour. Only UCB's regret moves: at $4 per server GPU-hour, SFT's
warm-up gain per dollar falls below Meta-Harness's, UCB takes Meta-Harness from every start, and its regret rises
to 0.772. Every other value stays as above.

SFT cost about $4 per start and group, and Meta-Harness about $1.70, of which $1.56 was LLM. The method cells
cost $110.23 of LLM calls and the System 2 diagnoses $8.09. The warm-up group cost $43.45 at the assumed
prices, $14.49 of it LLM. As the protocol says, that cost is reported and is the same for every chooser, so it
changes no contrast.

## What differs from the protocol

- `choices.json` was written after the hindsight tables existed, not locked before the scored runs. No chooser
  could see a scored outcome: the baselines read only the warm-up and the order of the arms, and System 2 read
  only the blinded episode text and its probes. The picks are the same functions of those inputs whenever they
  are computed.
- The budget fields in the manifest stay `null`. Each method ran with the settings the manifest records,
  including 4 GPU-hours each for SFT and GRPO as agreed on #289, and the same allowance from every start. The
  GPU prices are the assumption above.
- An attempt that stopped without a result for a reason outside the method was moved aside as
  `<name>.failed-<time>` and run again from the start. The reasons were a queue stopped to hand a GPU back,
  another user's process taking the GPU before the job locked it, and a decision server that did not start.
  Each such attempt is kept in the evidence, and its partial cost is not in the totals.
- The GRPO run from the harness start in group 1 stopped before it wrote its rollout record, because of a bug
  since fixed. Its counts were rebuilt from its 800 saved episodes, and the record before the repair is kept as
  `cell.json.before-repair`.

## Limitations

1. The weights evidence is partly circular. The probe's alternate checkpoint is the weights-untrained start
   itself, so that start's logged probabilities match the alternate replay by construction. The weights-early
   start matches neither replay, so the rule cannot name its cause, and System 2 gave up the +0.18 that SFT
   earned there. A weights check by playout, open on #179 and #180, would decide the weights-early result.
2. Weights-early SFT does not transfer. In 4 of its 6 selected groups, g1, g2, g7 and g8, it lost almost every
   layout 4 task, with transfer gains from −0.70 to −0.86.
3. The gate passed clean SFT in group 8 on 45 wins against 44. Its report was 39 against 40. The paired 50-task
   gate cannot separate a one-task difference.
4. Every chooser saw the same single warm-up group. With one more harness fault in the warm-up, or a different
   one, the harness lever could have gone to GEPA, which never proposed a candidate here.

## Evidence

The evidence release is [`griddly/exp1/v0`](https://huggingface.co/datasets/honinglab/exp1-data/tree/fe2bcd1fe5a22175a2bdaadc95e037b547e69850/griddly/exp1/v0) in the Honing Lab dataset `honinglab/exp1-data`, which
needs Honing Lab access.
It holds every group's plan, suites, status log, table, cell records, gate verdicts and evaluation records,
the System 2 inputs, probes and diagnoses, the warm-up, and the outputs of `summarize.py` and
`regret_scored.py`, with a `verify.py` that checks the file hashes and recomputes both. The three start
checkpoints are beside it under [`griddly/exp1/starts`](https://huggingface.co/datasets/honinglab/exp1-data/tree/fe2bcd1fe5a22175a2bdaadc95e037b547e69850/griddly/exp1/starts). The episodes' step and decision logs stay in the full
archive, listed by SHA-256 in the release. [`RUNBOOK.md`](RUNBOOK.md) says how to verify the release and
how the run was made.
