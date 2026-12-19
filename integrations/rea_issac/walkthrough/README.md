# Where do the first three hearts come from?

Open REA-Issac and the player starts with three full hearts. The agent sees
`health = 6`. A second entry in the same configuration lists `baseHP` as
`"10"`. Which number would you give an agent deciding whether to pick up a heart?

We followed one value from a local installation of *The Binding of Isaac:
Afterbirth+* to the first frame of our independent simulator. Then we watched
what the agent saw after the first hit.

## What we asked REA

The first hurdle was getting a complete Steam installation. We ran REA through
a coding assistant, pointed it at the game directory on macOS x86_64 and
started with the files we had there. The executable alone would have left out
the resource archives and the official `ResourceExtractor`.

Our first pass left us without a usable game-state interface. An early
inspection of the executable also produced implausible pseudocode, so we
set it aside. We narrowed the request until we could check the answer
against a file and a running example.

These prompts reconstruct the questions we worked through. The original
session transcript, REA version and exact extraction command are absent
from the [investigation notes][notes].

> Inspect the installation directory. Which program reads the resource
> archives, and how does it find a configuration file?

> Trace the starting health for a new player. Show the evidence for the
> value. Which fields would an agent need at reset and after taking damage?

REA and Ghidra helped us trace [three functions in the extractor][archive].
`Archive::open` led to a header beginning with `ARCH000` and a table of
entries. Each entry gives a name hash, offset, length and checksum.
`Archive::extract` and `Archive::Unscramble` helped explain how the tool
reads the data. We checked the official extractor's SHA-256 and ran a copy
in a separate workspace to extract selected XML files. The installation
stayed intact.

![The official extractor reads local archives. A recorded health value crosses into the independent simulator and its agent loop.](health-path.svg)

*Figure 1. The upper row shows the original files and the investigation.
The lower row shows the simulator and agent interfaces we built. Only selected
values and file hashes cross that boundary.* [Editable diagram](health-path.svg)

## Which value reaches the screen?

The player defaults from `players.xml` give a starting health of 6. We kept
the [XML hash and selected values][facts] in `source_facts.json`. The separate
`entities.player.baseHP` entry explains where a reader might find 10.
We can settle which one the simulator uses by reading
[the source loader][loader] and [the two assignments at reset][init].

```python
"health": SOURCE["player"]["health"],
"max_health": SOURCE["player"]["health"],
```

The [browser display][hud] allocates one heart for every two units of
maximum health. Each unit fills half a heart. The [rule agent][pickup]
checks `health < max_health` before it will pursue a heart pickup in a
room with no enemies. A full player can leave a heart on the floor.

![The animation highlights the extractor, player.health, the engine lookup and three full hearts. After contact, the last heart is half full.](starting-health.gif)

*Figure 2. At reset, six units fill three hearts. Contact at tick 241 costs
one unit. The next recorded observation, at tick 243, shows two and a half
hearts.* [Still image at reset](starting-health.png)

The animation uses the integration's room renderer and a captioned health
display drawn from the recorded player fields. It skips from the opening
room to the first hit in Dust Chapel.

## Watch one decision twice

We implemented the room layout, movement, attack timing, collisions, drops
and graphics. We also built the interface that was missing from the first
pass. [`Engine.observe()`][observe] exposes the player, current room and
discovered map. Honing's [match loop][match] passes that observation to
[`Baseline.act()`][policy] and applies the returned input through
[`Engine.step()`][step]. This run uses a rule agent on a CPU. It makes
zero model calls.

[Watch the agent and the replay (MP4, 34 seconds)](dust-chapel.mp4)
 · [Download the actions for the browser UI](seed-7.replay.json)

*Figure 3. The brackets follow the player. The first pass renders recorded
observations. The second renders the states returned by the UI after it
loads the saved actions. Both pause at the same decisions. The clip ends
when the doors reopen at tick 288.*

At tick 63 the agent sees two chasers. The closer one is to its left and
slightly below it. The agent chooses to move up and fire left. The simulator
holds that input for three ticks, a tenth of a second. At tick 66 the
player's vertical coordinate has fallen from 214.5 to 200.7, and one shot
is now visible to the player's left. The first shot misses. The first hit
on an enemy appears in the observation at tick 234.

By tick 288 both chasers are gone. The player has four health units left,
and a heart lies near the center of the room. At tick 375 the recorded
health is back to six. That pickup puts the distinction between current
and maximum health to work.

## Reproduce the run

Start at the repository root with Python 3.10 or newer. We used Python
3.12 and [revision `7889ffa`][revision] for the recording. The simulation
and replay need only Python's standard library. The original game files and
analysis tools stay outside the demo.

```bash
demo=integrations/rea_issac
run=$(mktemp -d)/seed7
python3 "$demo/scripts/match.py" --policy baseline --seed 7 \
  --max-ticks 6000 --decision-frames 3 --out "$run"
python3 "$demo/scripts/verify_replay.py" "$run"
```

To inspect the same moments as the figures, run this in the same shell.

```bash
python3 - "$run" <<'PY'
import json
import sys
from pathlib import Path

for line in (Path(sys.argv[1]) / "steps.jsonl").read_text().splitlines():
    state = json.loads(line)["observation"]
    if state["tick"] in (0, 63, 66, 243, 288, 375):
        p = state["player"]
        print(state["tick"], state["room"]["name"], p["health"],
              p["max_health"], len(state["room"]["enemies"]), len(state["bullets"]))
PY
```

| Tick | Room | Health | Maximum | Enemies | Projectiles |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Threshold | 6 | 6 | 0 | 0 |
| 63 | Dust Chapel | 6 | 6 | 2 | 0 |
| 66 | Dust Chapel | 6 | 6 | 2 | 1 |
| 243 | Dust Chapel | 5 | 6 | 2 | 3 |
| 288 | Dust Chapel | 4 | 6 | 0 | 2 |
| 375 | Dust Chapel | 6 | 6 | 0 | 0 |

To see the full run, start the UI and open [the local game](http://127.0.0.1:4183/).
Select **Open replay** and choose the printed `replay.json` path or the
download from Figure 3. To watch the controller make fresh decisions,
start a **New descent** and select **Watch baseline**.

```bash
echo "$run/replay.json"
python3 "$demo/scripts/play.py" --port 4183 --seed 7
```

The [replay verifier][audit] recomputes the baseline's actions and checks
the observations and full-state hashes. The agent defeated the Warden at
tick 1,761 after 587 decisions. Verification returned `"verified": true`
and this final state hash.

```text
79eb55c11fcda55a8e1def26913b2e2ba39635dc88d9195ebfcaa9f625460d81
```

The same inputs reproduced this simulation. A comparison with the native
game would require a working native run, matched inputs and observations of
damage and pickups at known times. The [native startup crash][native]
remained unresolved. The [separate Honing experiments][results] address
how different selectors performed under fixed budgets.

[notes]: https://github.com/HectorHHZ/llm-honing/blob/7889ffac66ac7839bbb7c2b1df5566d094159b03/integrations/rea_issac/ANALYSIS.md
[archive]: https://github.com/HectorHHZ/llm-honing/blob/7889ffac66ac7839bbb7c2b1df5566d094159b03/integrations/rea_issac/ANALYSIS.md#L8-L22
[facts]: https://github.com/HectorHHZ/llm-honing/blob/7889ffac66ac7839bbb7c2b1df5566d094159b03/integrations/rea_issac/source_facts.json#L3-L23
[loader]: https://github.com/HectorHHZ/llm-honing/blob/7889ffac66ac7839bbb7c2b1df5566d094159b03/integrations/rea_issac/engine.py#L13-L15
[init]: https://github.com/HectorHHZ/llm-honing/blob/7889ffac66ac7839bbb7c2b1df5566d094159b03/integrations/rea_issac/engine.py#L80-L88
[hud]: https://github.com/HectorHHZ/llm-honing/blob/7889ffac66ac7839bbb7c2b1df5566d094159b03/integrations/rea_issac/web/app.js#L152-L164
[pickup]: https://github.com/HectorHHZ/llm-honing/blob/7889ffac66ac7839bbb7c2b1df5566d094159b03/integrations/rea_issac/policy.py#L103-L113
[observe]: https://github.com/HectorHHZ/llm-honing/blob/7889ffac66ac7839bbb7c2b1df5566d094159b03/integrations/rea_issac/engine.py#L441-L496
[match]: https://github.com/HectorHHZ/llm-honing/blob/7889ffac66ac7839bbb7c2b1df5566d094159b03/honing/backends/rea_issac/match.py#L64-L97
[policy]: https://github.com/HectorHHZ/llm-honing/blob/7889ffac66ac7839bbb7c2b1df5566d094159b03/integrations/rea_issac/policy.py#L46-L67
[step]: https://github.com/HectorHHZ/llm-honing/blob/7889ffac66ac7839bbb7c2b1df5566d094159b03/integrations/rea_issac/engine.py#L404-L439
[revision]: https://github.com/HectorHHZ/llm-honing/commit/7889ffac66ac7839bbb7c2b1df5566d094159b03
[audit]: https://github.com/HectorHHZ/llm-honing/blob/7889ffac66ac7839bbb7c2b1df5566d094159b03/honing/backends/rea_issac/replay.py#L68-L113
[native]: https://github.com/HectorHHZ/llm-honing/blob/7889ffac66ac7839bbb7c2b1df5566d094159b03/integrations/rea_issac/ANALYSIS.md#L30-L32
[results]: https://github.com/HectorHHZ/llm-honing/blob/7889ffac66ac7839bbb7c2b1df5566d094159b03/integrations/rea_issac/exp1/v0/RESULTS.md
