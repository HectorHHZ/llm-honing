# Gameplay demos

This page collects 18 recorded runs from eight games, chosen from about 240 videos made between 2026-11-01 and
2026-11-30. Each entry says what happens on screen, who chose the inputs and how the harness turned those choices into
play. The source videos are in [honinglab/gameplay-demos][hf] on Hugging Face at their recorded resolution.
The eight selections in the [project README](../../README.md#game-scenarios) also have public copies in
[honinglab/readme-demos](https://huggingface.co/datasets/honinglab/readme-demos). Entries 2, 11, 13, 14, 15, 16, 17 and
18 play from those public copies. Other videos and the uncut runs require access to the private source collection.
Click a picture to play the cut. Most entries also link the uncut run, so you can see what the cut left out.

| # | Game | Run | Inputs chosen by | Harness | Shown |
| --- | --- | --- | --- | --- | --- |
| [1](#1-the-game-a-scripted-tour-of-the-opening) | Hollow Knight (ForestDango) | Tour of the opening | key script | none | 62 s |
| [2](#2-behaviour-menu-laya-beats-the-false-knight) | Hollow Knight (ForestDango) | Beats the False Knight | Laya | behaviour menu | 39 s |
| [3](#3-same-fight-first-option-control-the-harness-wins-alone) | Hollow Knight (ForestDango) | Beats the False Knight | first-option control | behaviour menu | 42 s |
| [4](#4-near-raw-keys-layas-first-run-under-the-new-rule) | Hollow Knight (ForestDango) | King's Pass to a dead end | Laya | near-raw keys | 64 s |
| [5](#5-same-harness-random-keys) | Hollow Knight (ForestDango) | Stays near the start | random choice | near-raw keys | 63 s |
| [6](#6-another-decision-model-startlux-decision-27b-climbs-to-a-ledge) | Hollow Knight (ForestDango) | Climbs to a ledge | StartLux-Decision 27B | near-raw keys | 13 s |
| [7](#7-an-exp-0-attempt-laya-reaches-the-goal-in-19-decisions) | Hollow Knight (ForestDango) | Exp 0 attempt reaches its goal | Laya | near-raw keys | 16 s |
| [8](#8-rule-baseline-from-a-new-game-to-the-forgotten-crossroads) | Hollow Knight (ForestDango) | New game to the Forgotten Crossroads | `reader3` rules | near-raw keys | 13 s |
| [9](#9-near-raw-keys-laya-kills-a-buzzer) | Hollow Knight (ForestDango) | Kills a Buzzer | Laya | near-raw keys | 4 s |
| [10](#10-no-harness-yet-laya-reads-the-raw-grid) | Hollow Knight imitation | Stays at the spawn point | Laya | none (11 native inputs) | 12 s |
| [11](#11-behaviour-menu-laya-clears-both-levels-in-one-run) | Hollow Knight imitation | Clears both levels | Laya | behaviour menu | 75 s |
| [12](#12-the-game-the-first-boss-duncan-with-scripted-keys) | hallowdale | First boss, Duncan | key script | none | 23 s |
| [13](#13-behaviour-menu-laya-gets-through-five-doors-to-the-cave) | hallowdale | Five doors to the cave | Laya | behaviour menu | 30 s |
| [14](#14-an-exp-0-attempt-laya-flips-gravity-past-the-spike-room) | VVVVVV | Exp 0 attempt crosses the spike room | Laya | none (6 native inputs) | 15 s |
| [15](#15-soul-knight-student-project-three-answers-per-decision) | Soul Knight student project | First connection | Laya | none (native inputs) | 12 s |
| [16](#16-celeste-classic-one-dash) | Celeste Classic | First connection | Laya | none (native inputs) | 8 s |
| [17](#17-hurrican-shooting-in-place) | Hurrican | First connection | Laya | none (native inputs) | 8 s |
| [18](#18-taisei-three-moves-up) | Taisei | First connection | Laya | none (native inputs) | 6 s |

## How to read these videos

In the runs with a model, each decision works the same way: the harness (or, where there is none, the game's
integration) writes a request in text, and the decision model returns a probability for every option in one forward pass
(see [Decision models supported](../../README.md#decision-models-supported)). The model never receives pixels. In the
Hollow Knight, Hollow Knight imitation and hallowdale runs, the harness reads only what a player can see on the screen
and the HUD, never the game's hidden state; its text can also recall what was seen earlier in the run. Unless an entry
says otherwise, the model is Laya (`convaiinnovations/laya-typed-decisions` at `1a793eb`), frozen and never trained on
any of these games, and the option with the highest probability is played.

A cut keeps the whole run and speeds parts of it up, unless the entry says something was removed. A clip is a short
excerpt of a longer run. Where a video has captions, they show the choice at each decision and what happened, in several
videos also the model's probability.

### Two ways to split the work between harness and model

In Hollow Knight, the Hollow Knight imitation and hallowdale, entries 2 to 9, 11 and 13 use one of two harness designs,
and entries 1, 10 and 12 have none. The design decides how much of what you see is the model's doing.

The behaviour menu (harness v8 and its copies, used until 2026-11-23) asks the model to pick a behaviour, such as
`advance_right`, `fight_nearest_enemy` or `explore_ledge_up`, from a menu written for the current situation. The harness
then plays the chosen behaviour key by key for up to several seconds and plans the jumps and strikes itself. Reflexes
inside every behaviour act without asking the model, for example striking a projectile, stepping out from under a
falling object or keeping clear of a boss's jump. The harness also leaves options it judges pointless off the menu and
lists the rest in its own order of preference. Play looks skilled, and most of that skill is the harness's: a control
that always takes the first menu option clears the same levels and wins the same boss fight.

Near-raw keys (harness `v9_keys` and later versions, from 2026-11-25) follow a rule made on 2026-11-23: the model makes
every real decision, its options stay close to a player's keys, and the harness only adds information. Tank War version
4's dodge assistance, which replaces the model's move when a shell is about to hit, is the kind of help this rule
excludes. At every decision the model answers two questions:

- move: left, right or no direction, each with no jump, a short jump or a long jump (9 options);
- attack: none, strike forward, strike up, strike down or focus (5 options).

The harness presses those keys for one short window and then asks again. All 14 options are offered every time in the
same order. Nothing is hidden, ranked or recommended, and no reflex acts without the model. What the harness adds is
text: what is on screen, what the knight has already seen and done, and for each option a forecast, such as where the
knight would land or what a strike would hit. The first versions computed forecasts from the game's measured physics.
From `v15` on, a setting can take them from copies of the game instead; in entries 8 and 9 the copies use a different
random seed, so a forecast shows one possible outcome and cannot know the random choices the real game will make. Play
is rougher, and everything the knight does follows from the model's choices.

### Controls and other players

Some runs have no decision model:

- First-option control: always plays the first option. On a behaviour menu that is the harness's own top choice, so the
  run shows what the harness does alone.
- Random choice: a random option for each question, with a fixed seed.
- `reader3` rules: fixed rules that read the same request text and choose options. They are the rule baseline for the
  near-raw key harness.
- Key script: key presses written in advance, with no model and no harness. Entry 12's script is timed and never looks
  at the game; entry 1's waits for game states and, in the crawler fight, reads the enemy's position from a debug
  helper. Scripted or replayed keys also bring the knight to the start of entries 6, 7 and 9.

## Hollow Knight (ForestDango)

[ForestDango/Hollow-Knight-Demo](https://github.com/ForestDango/Hollow-Knight-Demo) is a Unity remake of the opening of
Hollow Knight: King's Pass, Dirtmouth, the Forgotten Crossroads and the False Knight. Its bridge is in
[`integrations/hollow-knight-forestdango/`](../../integrations/hollow-knight-forestdango/README.md). The runs are
roughly in the order they were made, so together they show how the harness changed.

### 1. The game: a scripted tour of the opening

[![Eight frames from the cut of entry 1](posters/01-hollow-knight-tour.jpg)][c01]

The tour goes from the title screen through King's Pass, where the knight breaks open three gates and takes a hit from a
crawler, to Dirtmouth and down its well into the Forgotten Crossroads. A key script plays it, with no model and no
harness. The script reaches Dirtmouth through a debug teleport, which a label in the top right of the frame marks. The
captions of this video are in Chinese.

[Cut][c01], 62 s: the 98 s recording with parts at 2x or 4x (the lower left shows the speed), nothing removed. [Uncut
run][u01], 98 s. Recorded 2026-11-18.

### 2. Behaviour menu: Laya beats the False Knight

[![Eight frames from the cut of entry 2](posters/02-hollow-knight-false-knight-laya.jpg)][c02]

The knight fights the False Knight, the first boss, and wins in 62 s of game time without taking a hit. The run starts
inside the boss arena (a debug start). When the boss is down, Laya picks `advance_right` and walks into the next room.

Laya made 9 decisions. Each picks a behaviour from the harness's menu, such as `fight_nearest_enemy`, `back_off` or
`wait` (`heal` is offered only after a hit, and none came here), and the harness plays it for up to 10 s. A fight
behaviour closes in, strikes and waits for the boss to land after each jump. Reflexes inside it act without asking Laya:
in this run they kept clear of the boss's jumps six times and stepped out from under a falling object once. The harness,
`v8f_boss`, is the behaviour menu tuned for this fight; its reflexes for jumping over the boss's shock wave and
following it down through the floor did not fire in this run. Laya and the first-option control (entry 3) fought three
times each and won all six fights.

[Cut][c02], 39 s: the whole run at 2x, nothing removed. [Uncut run][u02], 78 s. Recorded 2026-11-19.

### 3. Same fight, first-option control: the harness wins alone

[![Eight frames from the cut of entry 3](posters/03-hollow-knight-false-knight-first-option.jpg)][c03]

This run has the same fight and harness, with Laya replaced by a rule that always plays the first menu option, the
harness's own top-ranked behaviour. It also wins without taking a hit; the boss's death begins at 80 s of game time. Its
other two fights were wins too. Next to entry 2, this shows that the win comes from the harness. The rule of 2026-11-23
(see near-raw keys above) is meant to stop exactly this: a harness that plays so much that the model's choices hardly
matter.

[Cut][c03], 42 s: the run at 2x and repeated decisions at 6x, nothing removed. [Uncut run][u03], 90 s. Recorded
2026-11-19.

### 4. Near-raw keys: Laya's first run under the new rule

[![Eight frames from the cut of entry 4](posters/04-hollow-knight-keys-laya.jpg)][c04]

This run starts a new game in King's Pass with `v9_keys`, the first near-raw key harness. Every 0.3 s of game time Laya
answers the move and attack questions. Laya walks right, breaks open gates and wall blocks, wounds a crawler and jumps
up a step, and around decision 113 reaches a dead end in the lower right (x 166.7). It does not find the way on. The run
stops at decision 344, after 200 decisions without reaching a new place, with no deaths and one hit taken.

In this version the harness computes each move option's forecast from the game's measured physics (walking speed, jump
speed, gravity) and also reports what each strike would touch, what is on screen and where the knight has been.

[Cut][c04], 64 s: decisions 1 to 150 at normal speed, the rest about 3x faster (the caption says x4), nothing removed.
[Uncut run][u04], 103 s. Recorded 2026-11-25.

### 5. Same harness, random keys

[![Eight frames from the cut of entry 5](posters/05-hollow-knight-keys-random.jpg)][c05]

This run started at the same time as entry 4, on the same harness, with each question answered by a random option (seed
1). The knight hops around the start and never gets past x 44.2, where Laya reached x 166.7. Once the harness stops
playing for the model, the model's choices change how far the knight gets. These are single runs, so the gap is an
example and has not been measured. The run records also suggest that Laya does not read the movement forecasts: it went
right here when the forecast for walking right said 2.0 units and the one for walking left 1.9, and on later versions,
where the two were equal, it went left and stayed near the start.

[Cut][c05], 63 s: decisions 1 to 144 at normal speed, the rest about 3x faster (the caption says x4), nothing removed.
[Uncut run][u05], 101 s. Recorded 2026-11-25.

### 6. Another decision model: StartLux-Decision 27B climbs to a ledge

[![Eight frames from the clip of entry 6](posters/06-hollow-knight-startlux-27b-climb.jpg)][c06]

Here the same kind of request goes to StartLux-Decision 27B (`startlux-models/StartLux-Decision-27B` at `95e31cd`), a
decision model never trained on Hollow Knight. The run starts after a 29-step key script that walks the knight to the
first enemy (the first 9 s of the uncut run), and the decision numbers count those steps. In this clip it climbs from a
pit in the lower right of King's Pass to the upper-left ledge, one platform at a time, picking jumps whose forecast
names a higher ledge. In that round of model comparisons it was the only run in which a decision model reached this
ledge from below. Over its 150 decisions it lost one mask and stayed in King's Pass.

The harness is `v10_sword_cadence`: `v9_keys` with a decision every 0.43 s, so the sword is ready for every strike, and
with forecasts that list the ledges a jump can still land on.

[Clip][c06], 13 s: decisions 118 to 146 at normal speed, with captions partly in Chinese. [Uncut run][u06], 74 s.
Recorded 2026-11-25.

### 7. An Exp 0 attempt: Laya reaches the goal in 19 decisions

[![Eight frames from the cut of entry 7](posters/07-hollow-knight-exp0-clean-attempt.jpg)][c07]

This attempt is the clean control (no fault injected) of one reset group in the Hollow Knight Exp 0 v0 dataset
([#185](https://github.com/HectorHHZ/llm-honing/issues/185) under
[#174](https://github.com/HectorHHZ/llm-honing/issues/174),
[results](../../integrations/hollow-knight-forestdango/exp0/v0/RESULTS.md)). A key script first walks the knight along a
reference route to the start state; all four attempts of the group share this prefix, shown at 4x. Then Laya chooses for
19 decisions with the `v12_standing` harness, which asks the same two questions as entry 4, and lands on the goal: the
next foothold on the route, about 3.9 units to the left and 4 up. A rule written in advance picked this attempt: the
first group whose clean attempt reached its goal.

[Cut][c07], 16 s: the prefix at 4x, then the decisions at normal speed and a 2 s result card. The [second file][u07] has
only Laya's 19 decisions (8 s). Recorded 2026-11-26.

### 8. Rule baseline: from a new game to the Forgotten Crossroads

[![Eight frames from the clip of entry 8](posters/08-hollow-knight-rule-baseline-to-crossroads.jpg)][c08]

No model in this run. Every input comes from the `reader3` rules, which choose among the same near-raw key options, and
the run starts from a new game with no scripted prefix. The harness, `v31_held_visits`, is a later near-raw key version.
This run turns on six of its optional settings, which add text about rooms and places already visited, keep asking while
the knight is off screen and use the game's own room camera; the harness asks the attack question before the move
question and takes its forecasts from re-seeded copies of the game. The rules enter Dirtmouth at decision 589 and drop
down the well into the Forgotten Crossroads at decision 764, with no deaths in 2,400 decisions. It is the one run of
this setting that left King's Pass: with game seeds 17 and 71, or with both questions asked in one request, the same
rules stayed there. The run shows how far the information in this harness can carry a player that only follows rules.

[Clip][c08], 13 s: three moments (decisions 586 to 590, 761 to 765 and 819 to 822) at 0.8x, joined by cuts. [Uncut
run][u08], 18 min 41 s. Recorded 2026-11-30.

### 9. Near-raw keys: Laya kills a Buzzer

[![Eight frames from the clip of entry 9](posters/09-hollow-knight-laya-kills-buzzer.jpg)][c09]

Laya fights an enemy on its own and kills it. In this version (`v37_sword_meter`) the harness writes next to each attack
option how the SOUL meter would change. SOUL is the gauge on the HUD that fills when a strike lands, so a rising meter
in the forecast means the strike would hit. The forecast comes from a re-seeded copy of the game. Laya strikes again and
again and kills a flying Buzzer at decision 147.

The run first replays the keys of an earlier Laya run up to decision 142 to reach the same spot; from decision 143 Laya
chooses live. From that spot, the same harness without the meter text got no kill and lost two masks; with it, Laya got
this kill and lost one mask.

[Clip][c09], 4 s: decisions 142 to 148 at 0.8x, nothing removed. [Uncut run][u09], 78 s. Recorded 2026-11-30.

## Hollow Knight imitation

[Hollow-Knight-Imitation](https://github.com/DanielDFY/Hollow-Knight-Imitation) by DanielDFY has two short levels with
saws, spikes, moving platforms and shooters. The bridge and the full harness v8 experiment are in
[`integrations/hollow-knight/`](../../integrations/hollow-knight/README.md).

### 10. No harness yet: Laya reads the raw grid

[![Eight frames from entry 10](posters/10-hk-imitation-no-harness.jpg)][c10]

This is the starting point, before any harness work. Laya reads the visible screen as a 48×27 grid of text with the
objects and HUD (about 1,150 tokens) and picks one of the game's 11 native inputs, each held for 12 frames. It picks
`attack_down` 29 times out of 30 and never leaves the spawn point. Harness versions v1 to v8 grew from runs like this
one.

[Recording][c10], 12 s, uncut. Recorded 2026-11-15.

### 11. Behaviour menu: Laya clears both levels in one run

[![Eight frames from the cut of entry 11](posters/11-hk-imitation-two-levels.jpg)][c11]

With harness v8 ([experiment README](../../integrations/hollow-knight/experiments/harness-v8/README.md)), Laya goes from
the start of `Level1` to the Victory sign at the end of `Level2`, the end of the game, in one run with no deaths and a
lowest health of 4 of 5. Each of its 47 decisions picks a behaviour, and the behaviours do the hard parts:
`pass_hazard_right` waits for a saw to roll by and then jumps, `cross_spikes_right` bounces across the spikes on down
strikes in the air, and `advance_right`, with one `drop_and_look_right` (step off an edge to look below), gets the
knight across the moving platforms and past the shooters. Reflexes strike incoming projectiles and step out of a saw's
way. A control that always takes the first menu option also clears both levels.

[Cut][c11], 75 s: normal stretches at 2x and 15 waits at 8x, nothing removed. [Uncut run][u11], 163 s. Recorded
2026-11-17.

## hallowdale

[hallowdale](https://github.com/mega-dean/hallowdale) by mega-dean is an OCaml platformer that calls itself an homage to
Hollow Knight. Its artwork is shared under CC BY-NC 4.0. The bridge is in
[`integrations/hallowdale/`](../../integrations/hallowdale/README.md).

### 12. The game: the first boss, Duncan, with scripted keys

[![Eight frames from the cut of entry 12](posters/12-hallowdale-duncan-scripted.jpg)][c12]

A key script plays the unmodified release build, with no model and no harness. A hand-made save puts the player at the
door of the boss room in the state of a new game (5 health, the old nail, no abilities). The script walks in, the
dialogue plays, and the script fights without seeing the screen until Duncan kills the player about 11 s into the fight.

[Cut][c12], 23 s: walking in at 1.5x, the dialogue at 3x, the fight at normal speed and the death at 2x; the last 14 s
(reloading) are removed. [Uncut run][u12], 54 s. Recorded 2026-11-18.

### 13. Behaviour menu: Laya gets through five doors to the cave

[![Eight frames from the cut of entry 13](posters/13-hallowdale-behaviour-menu.jpg)][c13]

Here harness v8 is ported to hallowdale as `v8h`: the same menu of behaviours, with hallowdale's physics constants,
screen size and the meaning of its doors and jars. In 13 decisions Laya gets past five doors, two penguins and a pit
into the cave of Dean's Pass. At decision 19 it reaches a dead end at the end of a passage under the right wall, and its
later choices repeat there. No deaths, full health.

[Cut][c13], 30 s: decisions 1 to 30 at 2x with repeated decisions at 8x; decisions 31 to 63 (168 s, mostly repeats) are
removed, and an end card says so. [Uncut run][u13], 3 min 55 s. Recorded 2026-11-18.

## VVVVVV

### 14. An Exp 0 attempt: Laya flips gravity past the spike room

[![Eight frames from the cut of entry 14](posters/14-vvvvvv-exp0-clean-attempt.jpg)][c14]

This attempt is the clean control (no fault injected) of one reset group in the VVVVVV Exp 0 v0 dataset
([#185](https://github.com/HectorHHZ/llm-honing/issues/185) under
[#174](https://github.com/HectorHHZ/llm-honing/issues/174), [results](../../integrations/vvvvvv/exp0/v0/RESULTS.md)).
There is no added harness: the request is the one the [VVVVVV integration](../../integrations/vvvvvv/README.md) builds
(the rules and the bridge's observation as text), and Laya picks one of 6 native inputs (wait, left, right, flip, flip
left, flip right), each held for 15 ticks. The input is sampled from Laya's probabilities with a fixed seed. From the
start of the Space Station 1 time trial in "Welcome Aboard", the player goes back and forth between two rooms, dies
three times, and at decision 71 crosses the spike room "Conundrum" into the next room, which counts as reaching the
goal. The caption shows the chosen input, Laya's top input and its probability.

[Cut][c14], 15 s: 13 s of play at 3x and a 2 s end card. [Uncut run][u14], 39 s. Recorded 2026-11-26.

## Four more integrations

These are the short demo recordings made when each game was first connected to a decision server. They show that the
connection works and say nothing about how well a model plays. Laya picks among each game's native inputs, with no
harness of the kind described above.

### 15. Soul Knight student project: three answers per decision

[![Eight frames from entry 15](posters/15-soul-knight.jpg)][c15]

The integration is in [`integrations/soul-knight/`](../../integrations/soul-knight/README.md)
([#132](https://github.com/HectorHHZ/llm-honing/pull/132)). At each decision Laya answers three questions: where to
move, which button to press and where to aim. In 12 decisions it walks north, then east along a wall, and presses the
skill button. It never attacks.

[Recording][c15], 12 s, with the answers in the caption. The [second file][u15] is the same run without captions.
Recorded 2026-11-01.

### 16. Celeste Classic: one dash

[![Eight frames from entry 16](posters/16-celeste-classic.jpg)][c16]

The integration in [`integrations/celeste-classic/`](../../integrations/celeste-classic/README.md)
([#162](https://github.com/HectorHHZ/llm-honing/pull/162)) runs a C source port of the 2015 game. Laya picks one of 14
native move, jump and dash combinations, each held for 12 ticks. It picks `dash_up` all 20 times. Only the first press
dashes, because holding the button does not dash again.

[Recording][c16], 8 s, uncut. Recorded 2026-11-08.

### 17. Hurrican: shooting in place

[![Eight frames from entry 17](posters/17-hurrican.jpg)][c17]

The integration is in [`integrations/hurrican/`](../../integrations/hurrican/README.md)
([#161](https://github.com/HectorHHZ/llm-honing/pull/161)). Laya picks one of 10 native run, jump and shoot
combinations, each held for 40 updates. It picks `shoot` all 12 times: the shots fly, and the player stays where it
started.

[Recording][c17], 8 s, uncut. Recorded 2026-11-08.

### 18. Taisei: three moves up

[![Eight frames from entry 18](posters/18-taisei.jpg)][c18]

The integration is in [`integrations/taisei/`](../../integrations/taisei/README.md)
([#160](https://github.com/HectorHHZ/llm-honing/pull/160)). Laya picks one of 9 movement directions, each held for 120
ticks. The controller holds the fire and focus keys for the whole run, so firing is not the model's choice. Laya picks
up all 3 times, and the player flies from the bottom of the screen to the top without losing a life.

[Recording][c18], 6 s, uncut. Recorded 2026-11-08.

## Files

All 32 source videos (the 18 shown first and 14 second files) are in [honinglab/gameplay-demos][hf] as recorded:
H.264, 423 MB in total. This collection is private. The eight public README selections are unchanged copies in
[honinglab/readme-demos](https://huggingface.co/datasets/honinglab/readme-demos).
To download the complete archive, first sign in to Hugging Face with an account that has access:

```python
from huggingface_hub import snapshot_download

snapshot_download("honinglab/gameplay-demos", repo_type="dataset", local_dir="gameplay-demos")
```

Each picture on this page is eight evenly spaced frames from the video it links to. Harness v8 for the imitation and the
`v12_standing` snapshot are in this repository. The other harness versions named here, and the run records behind the
numbers on this page, are in the author's workspace.

The videos show each game's own artwork, which belongs to its authors. Each game's README links its source; most also
state its license.

[hf]: https://huggingface.co/datasets/honinglab/gameplay-demos
[c01]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/01-hollow-knight-tour.mp4
[u01]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/01-hollow-knight-tour-uncut.mp4
[c02]: https://huggingface.co/datasets/honinglab/readme-demos/resolve/main/videos/02-hollow-knight-false-knight-laya.mp4
[u02]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/02-hollow-knight-false-knight-laya-uncut.mp4
[c03]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/03-hollow-knight-false-knight-first-option.mp4
[u03]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/03-hollow-knight-false-knight-first-option-uncut.mp4
[c04]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/04-hollow-knight-keys-laya.mp4
[u04]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/04-hollow-knight-keys-laya-uncut.mp4
[c05]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/05-hollow-knight-keys-random.mp4
[u05]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/05-hollow-knight-keys-random-uncut.mp4
[c06]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/06-hollow-knight-startlux-27b-climb.mp4
[u06]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/06-hollow-knight-startlux-27b-climb-uncut.mp4
[c07]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/07-hollow-knight-exp0-clean-attempt.mp4
[u07]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/07-hollow-knight-exp0-clean-attempt-decisions-only.mp4
[c08]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/08-hollow-knight-rule-baseline-to-crossroads.mp4
[u08]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/08-hollow-knight-rule-baseline-to-crossroads-uncut.mp4
[c09]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/09-hollow-knight-laya-kills-buzzer.mp4
[u09]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/09-hollow-knight-laya-kills-buzzer-uncut.mp4
[c10]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/10-hk-imitation-no-harness.mp4
[c11]: https://huggingface.co/datasets/honinglab/readme-demos/resolve/main/videos/11-hk-imitation-two-levels.mp4
[u11]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/11-hk-imitation-two-levels-uncut.mp4
[c12]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/12-hallowdale-duncan-scripted.mp4
[u12]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/12-hallowdale-duncan-scripted-uncut.mp4
[c13]: https://huggingface.co/datasets/honinglab/readme-demos/resolve/main/videos/13-hallowdale-behaviour-menu.mp4
[u13]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/13-hallowdale-behaviour-menu-uncut.mp4
[c14]: https://huggingface.co/datasets/honinglab/readme-demos/resolve/main/videos/14-vvvvvv-exp0-clean-attempt.mp4
[u14]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/14-vvvvvv-exp0-clean-attempt-uncut.mp4
[c15]: https://huggingface.co/datasets/honinglab/readme-demos/resolve/main/videos/15-soul-knight.mp4
[u15]: https://huggingface.co/datasets/honinglab/gameplay-demos/resolve/main/videos/15-soul-knight-no-captions.mp4
[c16]: https://huggingface.co/datasets/honinglab/readme-demos/resolve/main/videos/16-celeste-classic.mp4
[c17]: https://huggingface.co/datasets/honinglab/readme-demos/resolve/main/videos/17-hurrican.mp4
[c18]: https://huggingface.co/datasets/honinglab/readme-demos/resolve/main/videos/18-taisei.mp4
