# REA-Issac

Game code is in this directory. Honing runners, graders and model adapters are
in `honing/backends/rea_issac/`. See [the directory layout](../README.md) for
imports, installation and recording compatibility.

REA-Issac is an independent Isaac-inspired room-combat scenario for Honing.
It provides a deterministic CPU simulation, a real-time browser UI, action
replay, a public state/action interface, seeded tasks, and a model episode
runner using the existing typed decision service. No original game installation,
REA/Ghidra runtime, game assets, GPU or third-party Python packages are needed
for the simulation and UI. A model server is needed only for model play.

This is not the original Isaac engine. REA helped inspect the installed game's
resource extractor; a few factual XML values inform the simulation. Room
layouts, combat behavior, physics, timing, items and all graphics are independent
implementations. See [ANALYSIS.md](ANALYSIS.md) for the source and scope of that work.

[Where do the first three hearts come from?](walkthrough/README.md) follows
the starting health value from the extractor investigation to a recorded
agent run and its replay.

## Research scope

Primary category: **Roguelikes**. Capability tags: room navigation, combat, resource use.

Explore connected rooms and defeat the Warden in the independent Isaac-inspired
simulation.

| Component | Responsibility in this configuration |
| --- | --- |
| Model | Choose move, shoot and bomb actions. |
| Harness | Build current-room and discovered-map context with configured history. Validate choices, hold inputs for fixed ticks and pause during inference. |
| Engine and other policies | Apply room transitions, enemy behavior, collisions, damage and resource costs. The rule baseline acts separately from the model. |

The integration has seeded tasks, a runner, grading and deterministic replay.
It uses its own simulation and assets. Protocol checks alone do not establish
model performance.

Suggested evaluation: Measure Warden success, room progress, damage and
resource use. Compare the model with the rule baseline on matched seeds and the
same observation configuration.

See the [game research index](../README.md#research-categories) for the
classification method and the shared model/harness responsibility matrix.

## Play with the UI

Run from the repository root on macOS or Linux (Python 3.10+):

```bash
python3 integrations/rea_issac/scripts/play.py --port 4183 --seed 7
```

Open <http://127.0.0.1:4183/>. Use **WASD** to move, **arrow keys** to shoot,
**Space** for bombs and **P** to pause. Movement and shooting are independent.
Select **Watch baseline** to watch the built-in controller. The speed control
changes playback/baseline speed. **New descent** saves the previous run first.
Only one unpaused browser tab should drive a session's clock.

The server binds to loopback. When running in a Linux VM, forward port 4183
through VS Code Remote SSH, then open the forwarded address on the host.

## Run and replay a baseline

```bash
python3 integrations/rea_issac/scripts/match.py --policy baseline --seed 7 --max-ticks 6000
```

The last line prints the new run directory under `./runs/rea_issac/` in the current working directory.
In the UI, select **Open replay** and choose that directory's `replay.json`.
The UI verifies the final state hash before importing it, then reproduces the
recorded actions. No video encoder is needed. To verify the full recording:

```bash
python3 integrations/rea_issac/scripts/verify_replay.py /path/to/run-directory
```

Every run uses a unique directory; explicit `--out` refuses an existing path.
A headless run records `manifest.json`, `harness/`, `steps.jsonl`,
`decisions.jsonl`, `result.json` and `replay.json`. The public state, executed
actions, model requests/replies, latencies and full simulation hashes are
recorded. Ctrl+C stops a CLI run with a partial replay and `error.json`;
incomplete runs do not produce a completed evaluation result. UI runs record
an action log, periodic public states, replay and a result with its save reason.
UI recordings are demonstrations, not graded model trajectories.

## Connect a decision model

Serve a supported model with Honing's existing decision service (see the
[RA2 guide](../ra2/README.md#using-a-decision-server)), then run:

```bash
python3 integrations/rea_issac/scripts/match.py --policy model \
  --decision-server http://127.0.0.1:8080 --seed 7 \
  --max-ticks 6000 --decision-frames 3
```

`GET /v1/health` must report `ready: true` and model metadata.
`POST /v1/decide` receives the standard `id`, `parts`, and `questions` object.
The three choice questions are `move`, `shoot` (NONE/N/NE/E/SE/S/SW/W/NW), and
`bomb` (NO/YES). A reply includes a normalized probability for every option,
its maximizing choice, the matching ID, the complete `stateText`, `trimmed: []`
and `tokenAudit`. The adapter rejects missing options and truncated context;
model errors stop the run rather than substitute a rule action. If the server
requires authentication, set `HONING_TOKEN`; it is not written to the run files.

Each decision holds its action for `--decision-frames` ticks (default 3,
maximum 30). There are 30 simulation ticks per game second. The game clock
pauses during model inference, so inference latency changes wall time, not the
simulated action duration. The model receives only the current room and discovered
map, not hidden rooms or RNG state. Bomb placement is edge-triggered: choose
NO before a later YES to place another bomb.

The model connection is tested with a local protocol stand-in and the actual
simulation. No real model win rate or gameplay capability is claimed yet.

## Use as a Honing scenario

Implementation: `honing/backends/rea_issac/`. The integration follows the
existing `HarnessSpec`, `EpisodeRunner`, `PolicyEndpoints` and `TaskGrader`
contracts without a new core protocol. Component factories are available at
`honing.backends.rea_issac.e2e:{tasks,harness_seed,episode_runner,grader}`.
The application supplies the `endpoints` component with runtime `jev_decision`.

`tasks/suite.jsonl` has disjoint train, validation and held-out seeds. Each task
fixes its seed, tick budget and decision cadence. The score is 1 for defeating
the Warden and 0 for death or timeout. Kills, rooms, health and latency are
reported separately. The grader re-simulates the trajectory and checks model
answers against the actual public states and saved harness. It refuses rule
baseline recordings as model evaluations. Local logs are not signed model-server
attestations; a server operator is responsible for checkpoint identity.

Harness experiments may edit `config/questions.json`, history length in
`config/controller.json`, or add instruction files through `HarnessSpec`.
They cannot change the task budget, action options, physics or scoring. Keep
seeds, cadence and budgets fixed when comparing models or harness versions.
The initial six seeds are a smoke suite, not a benchmark-quality evaluation.

## Public state and actions

Python: `Engine(seed, max_ticks)`, `observe()`, `step(action, frames)`,
`result()` and `digest()`. Start a new engine instance to reset. Terminal states
are `won`, `lost` and `truncated`; subsequent steps do not advance the clock.

The local UI server also exposes:

| Route | Behavior |
| --- | --- |
| `GET /api/state` | Read public state; does not advance time |
| `POST /api/step` | Apply an action and step 1..300 ticks |
| `POST /api/reset` | Start a new seeded run and save the old one |
| `POST /api/controller` | Choose human or rule baseline |
| `GET /api/export` | Save and return a replay |
| `POST /api/replay` | Validate a replay, then enter playback mode |

Example step body:

```json
{"action": {"move_x": 1, "move_y": 0, "shoot_x": 0, "shoot_y": -1, "bomb": false}, "frames": 3}
```

Axes accept only integers -1/0/1; diagonal vectors are normalized. The HTTP
interface is for local interactive tools. Headless model evaluations use the
isolated runner, so a UI tab cannot change their game clock.

## Observe and control from an AI process

Run the JSON Lines controller from the repository root. Send one object per
line on stdin and read one reply on stdout. `observe` reads the current state
without advancing the clock. `step` applies an action and returns the next
observation. Replies contain `ok: true` and `observation`, or `ok: false` and
`error` for an invalid request. Close stdin to end the session.

```bash
printf '%s\n' '{"op":"observe"}' \
  '{"op":"step","action":{"move_x":1,"shoot_x":1},"frames":3}' |
  python3 -m integrations.rea_issac.agent --seed 7 --max-ticks 6000
```

`schema_version` is `1`. The `map` contains the current room, obstacles,
doors and the discovered room grid in `known_rooms`. A door carries its
destination, screen position and open state. Room positions in `known_rooms`
are dungeon grid coordinates. Within a room, `x` points right and `y` points
down in pixels. Obstacles are `[x, y, width, height]` rectangles. The engine's
public map marks unvisited room kinds as `unknown`. Set the world seed with
`--seed` for a repeatable session. Observations omit the seed.

`player`, `enemies`, `projectiles`, `bombs`, `pickups` and `events` describe
the current run. `clock.value` counts ticks at 30 ticks per simulation second.
`action_space` describes movement and shooting axes, fire and bomb readiness
on the next tick, and the allowed `frames` range (1 to 300, default 1). An
empty action `{}` waits. Set `bomb` to `false` before trying to place another
bomb. `done` is true after victory, death or the tick limit.

Python callers can pass an `Engine` to `observe_for_ai(engine)` and
`step_for_ai(engine, action, frames)` from `integrations.rea_issac.agent`.

## Checks

```bash
python3 -m pytest tests/test_rea_issac*.py
```

Checks exercise real combat/collision rules, seeded determinism, strict action
validation, UI import/export, local HTTP model decisions, completed and failed
runs, harness delivery, component factories, replay tampering and grading.
Replay verification requires matching recorded simulation source/configuration;
the manifest stores their hashes. Retain a code revision with each experiment.
