# REA-Issac Exp 1 formal results

Eight of 12 independent starts were comparable under the frozen limits. System 2 and all four simple selectors had mean raw regret of zero on the comparable starts. Every paired mean regret difference was zero, with a paired 95% interval of `[0, 0]`, including after Bonferroni adjustment. The zero-width intervals reflect identical observed differences in eight groups. The sample provides no observed System 2 advantage.

| Selector | Comparable starts | Mean raw regret | Mean wall seconds | Mean gain per 1,000 wall seconds |
| --- | ---: | ---: | ---: | ---: |
| System 2 | 8 | 0 | 845.2 | 0.04193 |
| Round-robin | 8 | 0 | 847.4 | 0.05933 |
| Fixed alternation | 8 | 0 | 829.7 | 0.05933 |
| UCB | 8 | 0 | 927.0 | 0.05430 |
| Always-cheapest | 8 | 0 | 829.7 | 0.05933 |

Wall-clock means include incurred costs across all 12 starts. The normalized gain averages use records with an available gain. The archived hindsight table reports choices, per-method gains and costs, gate verdicts, the keep-current arm, and missing values. The original report was reproduced field for field with the [offline scorer](score-comparison.py) and archived inputs.

## Missing comparisons

| Start | Original recorded failure |
| --- | --- |
| `two-room-1` | The first incumbent gate reached the native tick limit and the full command exhausted 240 seconds. Its missing gate score prevented both repair comparisons. |
| `two-room-3` | The GEPA development baseline exhausted its game command budget before saving the comparison receipt. SFT's gate matched the incumbent. |
| `two-room-4` | The GEPA candidate exhausted 260 seconds and the first SFT gate exhausted the 240-second game limit. |
| `warden-1` | Incomplete incumbent gate and report pairs left the incumbent, GEPA and SFT comparison unavailable. |

The formal run saved 130 audited game receipts and no confirmed `controller` wrong-door event. Eleven clean controls finished with comparable native records. Their pass counts were 3/4 for single-room, 2/4 for two-room, and 2/3 for Warden. The fourth Warden control timed out. A separate CPU review examined complete replays and saved prefixes from timed-out commands and found no confirmed wrong-door event in the material reviewed.

[Follow-up runs](FOLLOW_UP.md) used longer limits and retain separate reports. See the [runbook](RUNBOOK.md) for the original report, costs, recorded attempts, and logs.
