// Play one Tank War round between an agent and the planner opponent, headless and in lockstep, and record it.
//
// node scripts/match.mjs --seed=2001 --seat=blue --decision-server=http://127.0.0.1:8080 --out=runs/m1 \
//     [--harness-dir=DIR] [--seconds=30] [--interval-ms=200] [--opponent=planner] [--opponent-interval-ms=300] \
//     [--sample-seed=N] [--teacher] [--reef-tags=JSON] [--controller-fault-file=FILE]
//
// The game clock stops while a seat waits for its decision, so the result depends on the model's answers and
// never on inference latency: the same seed, harness, and answers replay the same round. The agent's seat is
// asked every --interval-ms of game time; the opponent every --opponent-interval-ms.
//
// --harness-dir holds the Honing harness: index.json lists every file as {path, kind}. tank/controller.json
// (settings) and tank/questions.json (instructions) configure the controller and the question text; every
// other file is shown to the model before the state as an operating note. Without it, config/ is used.
// --sample-seed draws each policy choice from the model's probabilities (an on-policy rollout) instead of
// taking the most probable one. --teacher plays the agent's seat with the planner teacher and needs no server.
// --reef-tags is a JSON object of Reef tags (TAG_NAMES below); every decision request carries them as
// x-reef-tag-<name> headers, so a decision server that records in Reef tags its records with them (#223), and the
// manifest keeps them under "reef_tags". Its "episode" tag must be new for every attempt of every episode, since
// the record ids are derived from it. Follows Reef's x-reef-tag-* headers (with_request_tags, reef/api/wire.py,
// Reef bc8c150).
// --controller-fault-file is a test-only switch (scripts/controller-faults.mjs) that breaks how the agent's
// selected action is executed; the fault library (#171) uses it. The manifest records only the file's SHA-256,
// and private_fault_events.jsonl records each decision it changed.
//
// states.jsonl holds what a decision was rendered from: a header line with the harness files' text and the
// platform that recorded the round, then one line per agent decision with the raw game state
// (web/game/snapshot.js), its SHA-256, and the motion the weapon question was asked about. decisions.jsonl rows
// name their decision by `decision`. scripts/raw-states.mjs re-renders, replays, and labels a run from these
// files. A row also names the branch its request was in (`branch`, null for a request of its own), as the decision
// server's Reef record does, and its `action` (scripts/actions.mjs): how the choice was drawn, the action applied,
// and the controller's reason when they differ (#259). Its `reply` is what the decision server's reply says the
// model was given (decideReply below), the same three the server's Reef record keeps.
//
// --out (which must not exist) receives manifest.json, decisions.jsonl (one row per question set the agent was
// asked, with the state, questions, answers, and executed choice), events.jsonl, and result.json; a run that
// stops on an error writes error.json and exits 1. When the round ends, the manifest is written again with the
// SHA-256 of decisions.jsonl, events.jsonl, result.json and states.jsonl under "outputs", so a reader can refuse a
// run whose files changed.
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile, appendFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { adapter } from "../web/game/adapter.js";
import { rng, blocked } from "../web/game/engine.js";
import { strategyFrom } from "../web/game/strategies.js";
import { plannerTeacher, TEACHER_MODEL } from "../web/game/teacher.js";
import { snapshotGame, canonicalJSON } from "../web/game/snapshot.js";
import {
    parseControllerFault,
    beforeControllerApply,
    afterControllerApply,
} from "./controller-faults.mjs";
import { decisionActions } from "./actions.mjs";
import {
    decide,
    healthFor,
    upstream,
    validateRequest,
    validateQuestions,
    DEFAULT_QUESTIONS,
} from "../model-bridge.mjs";

export const CONTROLLER_PATH = "tank/controller.json";
export const QUESTIONS_PATH = "tank/questions.json";
export const SEATS = ["blue", "red"];
export const OPPONENTS = ["planner"];
const ROOT = new URL("../", import.meta.url);
const STEP = 1 / 60;
const CONTROLLER_KEYS = {
    controllerMode: (v) => ["plans", "raw"].includes(v),
    contextVersion: (v) => ["full", "arena-v1"].includes(v),
    assistEnabled: (v) => typeof v === "boolean",
    assistProfile: (v) => ["light", "standard", "strong"].includes(v),
    fireGuardEnabled: (v) => typeof v === "boolean",
    strategy: () => true,
};
// What the opponent plays with: the published planned steering and the default dodge assist.
const OPPONENT_SEAT = Object.freeze({
    controllerMode: "plans",
    contextVersion: "full",
    decisionVersion: "baseline",
    assistEnabled: true,
    assistProfile: "light",
    fireGuardEnabled: false,
});
// Events where geometry or dodge assist overrode what the seat asked for.
const INTERVENTIONS = [
    "assist",
    "assist_fire_cancel",
    "plan_revalidate",
    "plan_veto",
    "plan_intent_retained",
];
// The tags Honing's Reef records carry: TAG_NAMES in honing/backends/reef/records.py.
export const TAG_NAMES = [
    "episode",
    "task",
    "release",
    "harness",
    "policy",
    "game",
    "split",
];
// What an episode was played for: SPLITS in honing/backends/reef/records.py.
export const SPLITS = ["train", "val", "heldout", "demonstration"];
const sha256 = (text) => createHash("sha256").update(text).digest("hex");
// What a decision row keeps of the reply to its request, as decide_reply in honing/backends/reef/records.py keeps
// it in the server's Reef record (#259): the SHA-256 of the state text the model was given (the row's contextParts
// hold the text), what packing trimmed, and the per-question token audit. null when the reply does not say.
export const decideReply = (call) =>
    typeof call.stateText === "string" &&
    call.trimmed != null &&
    call.tokenAudit != null
        ? {
              stateTextSha256: sha256(call.stateText),
              trimmed: call.trimmed,
              tokenAudit: call.tokenAudit,
          }
        : null;
// The match asks with no network delay: game time stops while a seat waits.
const RTT_MS = 0;
// states.jsonl: a header line with the harness the round was played under,
// then the raw state behind each agent decision (see web/game/snapshot.js).
export const STATES_FILE = "states.jsonl",
    RAW_STATES_FORMAT = "tank-raw-states",
    RAW_STATES_VERSION = 1;
// The files whose SHA-256 the manifest records once the round finishes.
export const OUTPUTS = [
    "decisions.jsonl",
    "events.jsonl",
    "result.json",
    STATES_FILE,
];
// The platform a round is recorded or replayed on. The engine's Math results can
// differ in the last bits between operating systems, CPUs and Node versions, so
// a replay is bit exact on the platform that recorded the round.
export const PLATFORM = {
    os: process.platform,
    arch: process.arch,
    node: process.versions.node,
};
export const stateHash = (state) => sha256(canonicalJSON(state));

// --reef-tags, checked: a JSON object of TAG_NAMES to non-empty strings without surrounding spaces, with any
// split one of SPLITS.
export function parseTags(text) {
    let tags;
    try {
        tags = JSON.parse(text);
    } catch (e) {
        throw Error(`--reef-tags is not JSON: ${e.message}`);
    }
    if (!tags || typeof tags !== "object" || Array.isArray(tags))
        throw Error("--reef-tags must be a JSON object");
    for (const [name, value] of Object.entries(tags)) {
        if (!TAG_NAMES.includes(name))
            throw Error(
                `--reef-tags has unknown tag ${name}; the tags are ${TAG_NAMES}`,
            );
        if (typeof value !== "string" || !value || value !== value.trim())
            throw Error(
                `--reef-tags: ${name} must be a non-empty string without surrounding spaces`,
            );
    }
    if ("split" in tags && !SPLITS.includes(tags.split))
        throw Error(`--reef-tags: split ${tags.split} is not one of ${SPLITS}`);
    return tags;
}

// The controller settings a harness asks for, checked; throws on anything a match would misread.
export function parseController(text) {
    let c;
    try {
        c = JSON.parse(text);
    } catch (e) {
        throw Error(`${CONTROLLER_PATH} is not JSON: ${e.message}`);
    }
    if (!c || typeof c !== "object" || Array.isArray(c))
        throw Error(`${CONTROLLER_PATH} must be a JSON object`);
    for (const [key, value] of Object.entries(c)) {
        if (!CONTROLLER_KEYS[key])
            throw Error(`${CONTROLLER_PATH} has unknown setting ${key}`);
        if (!CONTROLLER_KEYS[key](value))
            throw Error(
                `${CONTROLLER_PATH} setting ${key} has invalid value ${JSON.stringify(value)}`,
            );
    }
    const seat = {
        controllerMode: c.controllerMode ?? "plans",
        contextVersion: c.contextVersion ?? "full",
        assistEnabled: c.assistEnabled ?? true,
        assistProfile: c.assistProfile ?? "light",
        fireGuardEnabled: c.fireGuardEnabled ?? false,
    };
    if (seat.controllerMode === "plans") {
        if (seat.contextVersion !== "full")
            throw Error("Planned steering requires contextVersion full");
        if (seat.fireGuardEnabled)
            throw Error(
                "The raw shot guard does not apply to planned steering",
            );
        seat.strategy = strategyFrom(c.strategy ?? "baseline");
        seat.decisionVersion = seat.strategy.id;
    } else {
        if (c.strategy !== undefined)
            throw Error("A strategy applies to planned steering only");
        seat.decisionVersion = "raw";
    }
    return seat;
}

// The harness in a directory written by Honing's runner, or the integration's defaults.
export async function loadHarness(dir) {
    const files = dir
        ? JSON.parse(await readFile(join(dir, "index.json"), "utf8"))
        : [
              {
                  path: CONTROLLER_PATH,
                  kind: "settings",
                  source: "config/controller.json",
              },
              {
                  path: QUESTIONS_PATH,
                  kind: "instructions",
                  source: "config/questions.json",
              },
          ];
    if (!Array.isArray(files))
        throw Error("index.json must list the harness files");
    const contents = [];
    for (const file of files)
        contents.push({
            path: file.path,
            kind: file.kind,
            content: await readFile(
                dir ? join(dir, file.path) : new URL(file.source, ROOT),
                "utf8",
            ),
        });
    return harnessFrom(contents);
}

// The harness its files make, each {path, kind, content}. `contents` keeps them.
export function harnessFrom(contents) {
    let seat = parseController("{}"),
        questions = DEFAULT_QUESTIONS;
    const notes = [],
        manifest = [];
    for (const { path, kind, content } of contents) {
        let role = "note";
        if (path === CONTROLLER_PATH) {
            seat = parseController(content);
            role = "controller";
        } else if (path === QUESTIONS_PATH) {
            let parsed;
            try {
                parsed = JSON.parse(content);
            } catch (e) {
                throw Error(`${QUESTIONS_PATH} is not JSON: ${e.message}`);
            }
            questions = validateQuestions(parsed);
            role = "questions";
        } else notes.push(`OPERATING NOTES (${path}):\n${content.trim()}`);
        manifest.push({ path, kind, role, sha256: sha256(content) });
    }
    return {
        seat,
        questions,
        notes: notes.join("\n\n"),
        files: manifest,
        contents: contents.map(({ path, kind, content }) => ({
            path,
            kind,
            content,
        })),
    };
}

// A choice drawn from the allowed options in proportion to their probabilities.
function sampler(seed) {
    const random = rng(seed);
    return (head, probabilities, allowed) => {
        const total = allowed.reduce((s, k) => s + probabilities[k], 0);
        if (!(total > 0)) return allowed[0];
        let x = random() * total;
        for (const k of allowed) if ((x -= probabilities[k]) < 0) return k;
        return allowed.at(-1);
    };
}

// Every file a match loads, hashed into its manifest, so a round names the exact code that played it.
// tests/match.test.mjs checks this against the imports of this file.
export const SOURCES = [
    "web/game/engine.js",
    "web/game/planner.js",
    "web/game/adapter.js",
    "web/game/strategies.js",
    "web/game/teacher.js",
    "web/game/snapshot.js",
    "web/game/context.js",
    "web/shared/collision.js",
    "web/shared/model-client.js",
    "web/shared/seat-config.js",
    "model-bridge.mjs",
    "scripts/match.mjs",
    "scripts/controller-faults.mjs",
    "scripts/actions.mjs",
];

async function sources() {
    return Object.fromEntries(
        await Promise.all(
            SOURCES.map(async (f) => [
                f,
                sha256(await readFile(new URL(f, ROOT))),
            ]),
        ),
    );
}

export async function playMatch({
    seed,
    seat,
    out,
    decisionServer,
    harnessDir,
    seconds = 30,
    intervalMs = 200,
    opponent = "planner",
    opponentIntervalMs = 300,
    sampleSeed,
    teacher = false,
    token,
    reefTags,
    controllerFaultFile,
}) {
    if (!Number.isInteger(seed) || seed < 0)
        throw Error("--seed must be a non-negative integer");
    if (!SEATS.includes(seat)) throw Error(`--seat must be one of ${SEATS}`);
    if (!OPPONENTS.includes(opponent))
        throw Error(`--opponent must be one of ${OPPONENTS}`);
    for (const [name, v] of [
        ["--seconds", seconds],
        ["--interval-ms", intervalMs],
        ["--opponent-interval-ms", opponentIntervalMs],
    ])
        if (!(Number.isFinite(v) && v > 0))
            throw Error(`${name} must be positive`);
    if (!teacher && !decisionServer)
        throw Error("--decision-server is required unless --teacher");
    if (existsSync(out)) throw Error(`--out ${out} already exists`);
    await mkdir(out, { recursive: true });
    const harness = await loadHarness(harnessDir).catch((error) => {
        // A harness the match cannot read is the harness's fault, not the run's.
        error.harness = true;
        throw error;
    });
    const faultText = controllerFaultFile
        ? await readFile(controllerFaultFile, "utf8")
        : null;
    const controllerFault = faultText ? parseControllerFault(faultText) : null;
    let model, ask;
    if (teacher) {
        if (harness.seat.controllerMode !== "plans")
            throw Object.assign(
                Error("The planner teacher plays planned steering only"),
                { harness: true },
            );
        model = { model: TEACHER_MODEL };
    } else {
        const backend = {
            url: decisionServer.replace(/\/$/, ""),
            token,
            transport: "honing",
            headers: Object.fromEntries(
                Object.entries(reefTags ?? {}).map(([name, value]) => [
                    "x-reef-tag-" + name,
                    value,
                ]),
            ),
        };
        model = (
            await healthFor(backend, "tank-war", AbortSignal.timeout(60000))
        ).metadata;
        ask = (request) =>
            upstream(
                backend,
                "/v1/decide",
                request,
                AbortSignal.timeout(300000),
            );
    }
    const kind = teacher
        ? "teacher-demonstration"
        : sampleSeed !== undefined
          ? "rollout"
          : "evaluation";
    const manifest = {
        kind,
        edition: "tank-war",
        seed,
        seat,
        opponent,
        seconds,
        interval_ms: intervalMs,
        opponent_interval_ms: opponentIntervalMs,
        sample_seed: sampleSeed ?? null,
        decision_server: teacher ? null : decisionServer,
        reef_tags: reefTags ?? null,
        model,
        harness: harness.files,
        agent_seat: { ...harness.seat },
        opponent_seat: OPPONENT_SEAT,
        controller_fault_sha256: faultText && sha256(faultText),
        sources: await sources(),
        node: process.version,
        created_at: new Date().toISOString(),
    };
    await writeFile(
        join(out, "manifest.json"),
        JSON.stringify(manifest, null, 2),
    );

    await writeFile(
        join(out, STATES_FILE),
        JSON.stringify({
            format: RAW_STATES_FORMAT,
            version: RAW_STATES_VERSION,
            seed,
            seat,
            platform: PLATFORM,
            harness: harness.contents,
        }) + "\n",
    );
    const choose = sampleSeed !== undefined ? sampler(sampleSeed) : undefined;
    const agent = teacher
        ? ({ body, observed }) =>
              decide(
                  {
                      model: TEACHER_MODEL,
                      agentIds: ["planner", "planner"],
                      contextLimit: null,
                      ask: plannerTeacher(observed),
                  },
                  body,
                  { questions: harness.questions, notes: harness.notes },
              )
        : ({ body }) =>
              decide(
                  {
                      model: model.model,
                      agentIds: ["agent", "agent"],
                      contextLimit: null,
                      branches: model.branches,
                      ask,
                  },
                  body,
                  {
                      questions: harness.questions,
                      notes: harness.notes,
                      choose,
                  },
              );
    async function record({
        decision,
        body,
        response,
        applied,
        state,
        time,
        round,
    }) {
        const executed =
            body.protocol === "plans-v1"
                ? {
                      motion: response.policy_motion_id,
                      weapon: response.weapon_choice,
                  }
                : response.chosen;
        const actions = decisionActions(body, response, applied, kind);
        const rows = response.honing_results.map((call, index) => ({
            time,
            round,
            protocol: body.protocol,
            request_id: call.id,
            branch: call.branch ?? null,
            contextParts: {
                essential: [call.stateText],
                details: [],
                memory: [],
                logs: [],
            },
            questions: call.questions,
            answers: call.answers,
            // The planner teacher is not a model: it was given no packed text and has no token audit (#305).
            reply: teacher ? null : decideReply(call),
            chosen: Object.fromEntries(
                Object.keys(call.questions).map((head) => [
                    head,
                    executed[head],
                ]),
            ),
            constraints: response.constraints ?? null,
            applied,
            action: actions[index],
            decision,
        }));
        await appendFile(
            join(out, "decisions.jsonl"),
            rows.map((r) => JSON.stringify(r) + "\n").join(""),
        );
        await appendFile(
            join(out, STATES_FILE),
            JSON.stringify({
                decision,
                request_id: body.id,
                time,
                player: body.player,
                interval_ms: intervalMs,
                rtt_ms: RTT_MS,
                motion: response.motion_id ?? null,
                state_sha256: stateHash(state),
                game: state,
            }) + "\n",
        );
    }
    const { game, decisions, faultEvents } = await playRound({
        seed,
        seat,
        harness,
        seconds,
        intervalMs,
        opponentIntervalMs,
        agent,
        record,
        controllerFault,
    });
    if (faultEvents.length)
        await writeFile(
            join(out, "private_fault_events.jsonl"),
            faultEvents.map((e) => JSON.stringify(e) + "\n").join(""),
        );
    const result = roundResult(game, { seed, seat, opponent, decisions });
    await writeFile(
        join(out, "events.jsonl"),
        game.events.map((e) => JSON.stringify(e) + "\n").join(""),
    );
    await writeFile(join(out, "result.json"), JSON.stringify(result, null, 2));
    manifest.outputs = Object.fromEntries(
        await Promise.all(
            OUTPUTS.map(async (f) => [f, sha256(await readFile(join(out, f)))]),
        ),
    );
    await writeFile(
        join(out, "manifest.json"),
        JSON.stringify(manifest, null, 2),
    );
    return result;
}

// One round in lockstep from `seed`: the agent's seat plays under `harness`
// against the planner opponent. For each agent decision, `agent({ body,
// observed, state, decision })` returns decide()'s response, and `record` sees
// it once it is applied. `state` is the raw state behind the decision
// (snapshotGame), read before the observation, which leaves the game unchanged.
// `controllerFault` (scripts/controller-faults.mjs) changes how the agent's
// selected action is executed; `faultEvents` lists each decision it changed.
export async function playRound({
    seed,
    seat,
    harness,
    seconds,
    intervalMs,
    opponentIntervalMs,
    agent,
    record,
    controllerFault = null,
}) {
    const me = SEATS.indexOf(seat),
        them = 1 - me;
    const game = new adapter.Game(seed);
    adapter.initialize(game);
    game.timeLeft = seconds;
    const seats = [];
    seats[me] = { ...harness.seat, interval: intervalMs };
    seats[them] = { ...OPPONENT_SEAT, interval: opponentIntervalMs };
    seats.forEach((s, i) =>
        game.setPlayerSettings(i, {
            assistEnabled: s.assistEnabled,
            assistProfile: s.assistProfile,
            fireGuardEnabled: s.fireGuardEnabled,
        }),
    );
    game.start();
    const next = [0, 0],
        decisions = [0, 0],
        faultEvents = [];
    let serial = 0;

    async function turn(player) {
        const state = player === me ? snapshotGame(game) : null,
            s = seats[player],
            observed = adapter.observe(game, player, { ...s, rtt: RTT_MS }),
            body = {
                ...observed.request,
                id: `${seat}-${seed}-${++serial}`,
                player,
                round_id: game.roundSerial,
                map_revision: game.maze.revision,
            };
        validateRequest(body, "tank-war");
        const response =
            player === me
                ? await agent({
                      body,
                      observed,
                      state,
                      decision: decisions[me],
                  })
                : await decide(
                      {
                          model: TEACHER_MODEL,
                          agentIds: ["planner", "planner"],
                          contextLimit: null,
                          ask: plannerTeacher(observed),
                      },
                      body,
                      {},
                  );
        if (!adapter.validControls(response, observed))
            throw Error("The decision has invalid controls");
        const projected =
            player === me
                ? beforeControllerApply(response, observed, controllerFault)
                : null;
        const applied = adapter.apply(
            game,
            player,
            projected?.response ?? response,
            s,
        );
        const executed =
            player === me
                ? afterControllerApply(game, player, applied, controllerFault)
                : null;
        if (projected || executed)
            faultEvents.push({
                decision: decisions[player],
                kind: controllerFault.kind,
                instance: controllerFault.instance,
                before: (projected ?? executed).before,
                after: (projected ?? executed).after,
            });
        decisions[player]++;
        if (player === me)
            await record({
                decision: decisions[me] - 1,
                body,
                response,
                applied,
                state,
                time: Math.round(game.elapsed * 1000) / 1000,
                round: game.round,
            });
    }

    const limit = Math.ceil((seconds + 1) / STEP);
    for (let frame = 0; game.phase === "running" && frame < limit; frame++) {
        for (const player of [me, them])
            if (game.elapsed >= next[player]) {
                next[player] = game.elapsed + seats[player].interval / 1000;
                await turn(player);
            }
        game.step(STEP);
        for (const t of game.tanks)
            if (blocked(game.maze, t.x, t.y)) throw Error("Wall penetration");
    }
    if (game.phase === "running")
        throw Error("The round did not end within its time limit");
    return { game, decisions, faultEvents };
}

// What result.json records about a finished round.
export function roundResult(game, { seed, seat, opponent, decisions }) {
    const round = game.events.find((e) => e.type === "round"),
        kills = game.events.filter((e) => e.type === "kill"),
        winner = game.result === null ? null : SEATS[game.result];
    return {
        seed,
        seat,
        opponent,
        map: game.maze.name,
        map_revision: game.maze.revision,
        winner,
        reason: round.reason,
        outcome: Object.fromEntries(
            SEATS.map((s) => [s, winner === null ? 0 : winner === s ? 1 : -1]),
        ),
        ended: round.reason !== "timeout",
        truncated: round.reason === "timeout",
        sim_seconds: Math.round(game.elapsed * 1000) / 1000,
        decisions: Object.fromEntries(SEATS.map((s, i) => [s, decisions[i]])),
        shots: Object.fromEntries(SEATS.map((s, i) => [s, game.shots[i]])),
        self_hits: kills.filter((k) => k.self).map((k) => SEATS[k.victim]),
        enemy_hits: kills.filter((k) => !k.self).map((k) => SEATS[k.player]),
        interventions: Object.fromEntries(
            SEATS.map((s, i) => [
                s,
                game.events.filter(
                    (e) => e.player === i && INTERVENTIONS.includes(e.type),
                ).length,
            ]),
        ),
    };
}

function parse(argv) {
    const args = {};
    for (const a of argv) {
        const m = /^--([a-z-]+)(?:=(.*))?$/.exec(a);
        if (!m) throw Error(`Unrecognized argument ${a}`);
        args[m[1]] = m[2] ?? true;
    }
    const number = (k) => (args[k] === undefined ? undefined : Number(args[k]));
    const known = [
        "seed",
        "seat",
        "out",
        "decision-server",
        "harness-dir",
        "seconds",
        "interval-ms",
        "opponent",
        "opponent-interval-ms",
        "sample-seed",
        "teacher",
        "reef-tags",
        "controller-fault-file",
    ];
    const unknown = Object.keys(args).filter((k) => !known.includes(k));
    if (unknown.length) throw Error(`Unknown option --${unknown[0]}`);
    if (!args.out) throw Error("--out is required");
    return {
        seed: number("seed"),
        seat: args.seat,
        out: resolve(args.out),
        decisionServer: args["decision-server"],
        harnessDir: args["harness-dir"] && resolve(args["harness-dir"]),
        seconds: number("seconds"),
        intervalMs: number("interval-ms"),
        opponent: args.opponent,
        opponentIntervalMs: number("opponent-interval-ms"),
        sampleSeed: number("sample-seed"),
        teacher: args.teacher === true,
        token: process.env.HONING_TOKEN,
        reefTags:
            args["reef-tags"] === undefined
                ? undefined
                : parseTags(args["reef-tags"]),
        controllerFaultFile:
            args["controller-fault-file"] &&
            resolve(args["controller-fault-file"]),
    };
}

if (import.meta.url === pathToFileURL(process.argv[1] || "").href) {
    let options;
    try {
        options = parse(process.argv.slice(2));
        const defined = Object.fromEntries(
            Object.entries(options).filter(([, v]) => v !== undefined),
        );
        console.log(JSON.stringify(await playMatch(defined)));
    } catch (error) {
        console.error(error.stack || String(error));
        if (options?.out && existsSync(options.out))
            await writeFile(
                join(options.out, "error.json"),
                JSON.stringify(
                    {
                        error: String(error.message || error),
                        kind: error.harness ? "harness" : "match",
                    },
                    null,
                    2,
                ),
            );
        process.exitCode = 1;
    }
}
