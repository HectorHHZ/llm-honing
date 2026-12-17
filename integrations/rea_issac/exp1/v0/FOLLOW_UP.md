# REA-Issac Exp 1 extended-time follow-up

The 600-second run repeated the four starts with incomplete formal comparisons. It kept the original scenarios, seeds, checkpoints, and chooser choices. The full episode limit increased from 240 to 600 wall seconds, and the GEPA candidate command increased from 260 to 600. Three of four groups became comparable in that run. A separate repeat of the one remaining SFT report episode used 1,200 wall seconds. The [formal result](RESULTS.md) retains the original eight comparable starts and four missing comparisons.

| Start | GEPA | SFT |
| --- | --- | --- |
| `two-room-1` | No candidate passed the development criterion. | Gate 2/2 versus incumbent 1/2. Both report arms scored 1/2. |
| `two-room-3` | No candidate passed the development criterion. | SFT and the incumbent each passed 1/2 gate games. The incumbent was kept. |
| `two-room-4` | No candidate passed the development criterion. | Gate 1/2 versus incumbent 0/2. The first report game failed and the second exhausted the 600-second limit. |
| `warden-1` | Gate 0/2 for both arms. The incumbent was kept. | Gate 2/2 versus incumbent 0/2. Both report arms scored 1/2. |

The final `two-room-4` SFT episode kept report seed `925637889` and checkpoint SHA-256 `840346b1524b9c3865892cd67c3a344e2dfab27bb0699a788623559f3b0a4d75`. The command took 780.5 seconds and the task passed at tick 528 with four health. The cross-limit SFT pair scored 1/2 against the incumbent's 2/2, a gain of −0.5. This paired result combines the first episode from the 600-second follow-up and the final episode from the 1,200-second run.

The 600-second report contains 38 newly audited games and no confirmed wrong-door event. The final episode matched 74/74 entries and has zero `controller` cases. The saved prefix of the earlier 600-second timeout reaches tick 834, with no confirmed wrong-door event in that prefix. [Report and log locations](RUNBOOK.md)
