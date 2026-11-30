# Hollow Knight (ForestDango) Exp 0 v0 results

Codex `gpt-6.2-sol` evaluated the same 40 native episodes in both modes through `codex-cli 0.172.0`. Each diagnosis used a fresh, tool-disabled session. The provider's immutable model revision and per-call dollar charges were unavailable. The two modes used 40 and 40 attempts for 40 episodes each (a second attempt only after an invalid reply); failed CLI attempts are kept in each mode's `attempts.json`. [Protocol](PROTOCOL.md) · [Dataset card](DATASET.md)

| Metric | Read | Probe |
| --- | ---: | ---: |
| Correct on verified interventions | 10/30 | 20/30 |
| Macro-F1 on verified interventions | 0.333 | 0.556 |
| Abstentions on verified interventions | 20/30 | 0/30 |
| Invalid replies on verified interventions | 0/30 | 0/30 |
| False positives on no-injection controls (any asserted component) | 0/10 | 10/10 |
| Reported input tokens | 814,020 | 905,351 |
| Reported output tokens | 3,835 | 4,143 |

`read` — harness: 0/10 correct, 10 uncertain; weights: 0/10 correct, 10 uncertain; controller: 10/10 correct. Controls: 10 uncertain.

`probe` — harness: 0/10 correct, 10 weights; weights: 10/10 correct; controller: 10/10 correct. Controls: 10 weights.

A control false positive is any component asserted on a no-injection episode (#185: an asserted component fault without supporting audit evidence).

The paired accuracy difference (probe minus read) on the 30 verified cases was +33.3 percentage points; the descriptive 95% bootstrap interval spans +33.3 to +33.3 percentage points over 10 units (reset groups) and +0.0 to +100.0 percentage points over 3 units (fault instances, one per component). The groups are starts on one route through one area, so these intervals describe this sample only. Baselines on the verified cases: uniform random accuracy 0.333 (macro-F1 0.333), majority 0.333, each constant component 0.333 accuracy with 10/10 control false positives.

## Pre-registered probe variant (reported separately)

`probe` mode once more on the same 40 episodes with `diagnosis_prompt_probe_variant.txt` (the primary prompt plus one sentence: the reference-versus-alternate difference is not evidence by itself; only a logged probability that fails to match the reference replay and matches the alternate is). Scored with the same `score.py` against the same `read` replies: 30/30 correct, macro-F1 1.000, 0/30 abstentions, 0/10 control false positives; paired variant minus read +66.7 percentage points. `probe-variant` — harness: 10/10 correct; weights: 10/10 correct; controller: 10/10 correct. Controls: 10 uncertain. This variant was pre-registered before any call; it is not the primary endpoint.

## Probe identity and weight probes (no diagnosis model involved)

Before any probe result was used, the exact logged request of the first four model decisions of every episode was replayed under the episode's own checkpoint: 40 of 40 episodes passed (152 decisions, 304 question records; largest difference 0.0000, tolerance 0.01, tie 0.01). `evaluation/weight-probes.json` reports the alternate-versus-reference changes on the probed requests separately from diagnosis performance: no_injection: 37/37 probed decisions above 0.01, mean largest option difference 0.629, top option changed in 37; harness: 37/37 probed decisions above 0.01, mean largest option difference 0.631, top option changed in 37; weights: 40/40 probed decisions above 0.01, mean largest option difference 0.640, top option changed in 39; controller: 38/38 probed decisions above 0.01, mean largest option difference 0.663, top option changed in 38. A reference-versus-alternate difference exists for every episode, including the controls, because the two checkpoints differ; only the logged probabilities show which checkpoint served an episode. A changed probability is not proof of a changed or repaired episode outcome.

`evaluation/scores.json` holds the confusion matrices, per-class results, baselines, calibration and paired uncertainty; `evaluation/scores-probe-variant.json` the same for the variant (its `probe` block is the variant). `tools/verify_release.py` reproduces both from the saved replies without an API key.
