// Read one JSON job per line. Each seed runs one round, with the player
// in seat seed % 2. The game decides when a round ends, including timeouts.
import { createHash } from "node:crypto";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";
import {
    Game,
    SPEED,
    TURN_SPEED,
    angleDelta,
    blocked,
    cellOf,
    center,
    clamp,
    rng,
    route,
} from "../../../integrations/tank-war/web/game/engine.js";

const DT = 1 / 60;
const STEP_TURN = TURN_SPEED * DT;
const STEP_MOVE = SPEED * DT;
const PLAYER_FRAMES = 15;
const DRIVES = ["forward", "stop", "reverse"];
const TURNS = ["none", "left", "right"];
const TURN_SIGNS = [0, -1, 1];
const { min, max, abs, round, cos, sin, sqrt, atan2 } = Math;
const norm = (x, y) => sqrt(x * x + y * y);
const distance = (a, b) => norm(a.x - b.x, a.y - b.y);

// For the observation, expand each wall by the required clearance. A
// segment tangent to a wall can pass. The engine checks the actual motion.
function clear(maze, x, y, endX, endY, radius) {
    const invX = 1 / (endX - x || 1e-9);
    const invY = 1 / (endY - y || 1e-9);
    for (const wall of maze.walls) {
        const left = (wall.x - x - radius) * invX;
        const right = (wall.x + wall.w + radius - x) * invX;
        const top = (wall.y - y - radius) * invY;
        const bottom = (wall.y + wall.h + radius - y) * invY;
        const enter = max(0, min(left, right), min(top, bottom));
        const exit = min(1, max(left, right), max(top, bottom));
        if (enter < exit) return false;
    }
    return true;
}

function waypoint(maze, tank, enemy, nearest = false) {
    const start = cellOf(tank);
    let goal = center(start);
    for (const cell of route(maze, start, cellOf(enemy))) {
        const point = center(cell);
        if (!clear(maze, tank.x, tank.y, point.x, point.y, 21.8)) break;
        goal = point;
        if (nearest) break;
    }
    return goal;
}

// Estimate the closest approach over 0.45 seconds at constant velocity.
function bulletRisk(game, tank, vx, vy) {
    let risk = 0;
    for (const bullet of game.bullets) {
        const x = bullet.x - tank.x,
            y = bullet.y - tank.y;
        const dx = bullet.vx - vx,
            dy = bullet.vy - vy;
        const t = clamp(
            -(x * dx + y * dy) / (dx * dx + dy * dy + 1e-7),
            0,
            0.45,
        );
        if (
            bullet.owner === tank.id &&
            bullet.age + t < 0.15 &&
            bullet.bounces === 0
        )
            continue;
        const squared = (x + t * dx) ** 2 + (y + t * dy) ** 2;
        if (squared < 25 ** 2) return 2;
        if (squared < 38 ** 2) risk = 1;
    }
    return risk;
}

// Fire at the end of the turn. The intercept edit leads a moving opponent
// and requires clearance for the first 80 pixels of shell travel.
function shotEffect(maze, tank, enemy, motion, intercept) {
    const { turnX, turnY, ax, ay, delay } = motion;
    if (
        tank.cooldown > delay + DT + 0.0001 ||
        blocked(maze, turnX + ax * 23, turnY + ay * 23, 4)
    )
        return 0;
    let dx = enemy.x - turnX,
        dy = enemy.y - turnY;
    if (intercept) {
        const speed =
            enemy.executedDrive === "forward"
                ? SPEED
                : enemy.executedDrive === "reverse"
                  ? -SPEED
                  : 0;
        const lead = 0.18 * speed * min(0.6, delay + norm(dx, dy) / 290);
        dx += lead * cos(enemy.angle);
        dy += lead * sin(enemy.angle);
        if (!clear(maze, turnX, turnY, turnX + ax * 80, turnY + ay * 80, 4))
            return 0;
    }
    const along = dx * ax + dy * ay;
    const miss = abs(dx * ay - dy * ax);
    const travel = max(20, along - 19);
    if (
        along < 20 ||
        miss > 34 ||
        !clear(maze, turnX, turnY, turnX + ax * travel, turnY + ay * travel, 3)
    )
        return 0;
    return miss < 21 ? 3 : 2;
}

function alignment(error) {
    const angle = abs(error);
    if (angle < 0.065) return 4;
    if (angle < 0.28) return 3;
    if (angle < 0.64) return 2;
    return angle < 1.4 ? 1 : 0;
}

// Approximate the arc by a segment along its middle heading. The tank
// continues along the final heading until the drive duration expires.
function project(tank, drive, turn, turnFrames, driveFrames) {
    const rotation = turnFrames * TURN_SIGNS[turn] * STEP_TURN;
    const yaw = tank.angle + rotation;
    const ax = cos(yaw),
        ay = sin(yaw);
    const arc = STEP_MOVE * (1 - drive) * min(turnFrames, driveFrames);
    const straight = (1 - drive) * STEP_MOVE * max(0, driveFrames - turnFrames);
    const turnX = tank.x + arc * cos(tank.angle + rotation * 0.5);
    const turnY = tank.y + arc * sin(tank.angle + rotation * 0.5);
    return {
        turnX,
        turnY,
        ax,
        ay,
        yaw,
        rotation,
        delay: turnFrames * DT,
        x: turnX + straight * ax,
        y: turnY + straight * ay,
    };
}

function observe(game, id, frames, h, edit, checkRisk = true) {
    const tank = game.tanks[id],
        enemy = game.tanks[1 - id];
    const maze = game.maze;
    const visible = clear(maze, tank.x, tank.y, enemy.x, enemy.y, 3);
    const goal = visible ? enemy : waypoint(maze, tank, enemy);
    const range = distance(tank, goal);
    const driveFrames = visible
        ? frames
        : clamp(round(range / STEP_MOVE), 1, frames);
    const heading = atan2(goal.y - tank.y, goal.x - tank.x);
    const error = angleDelta(heading, tank.angle);
    const toward = clamp(round(abs(error) / STEP_TURN), 1, frames - 1);
    const away = min(frames - 1, 9);
    const turnFrames = [
        0,
        error < 0 ? toward : away,
        error > 0 ? toward : away,
    ];
    const nearby =
        edit === 1 && !visible ? waypoint(maze, tank, enemy, true) : enemy;
    const codes = [];
    for (let drive = 0; drive < DRIVES.length; drive++) {
        for (let turn = 0; turn < TURNS.length; turn++) {
            const motion = project(
                tank,
                drive,
                turn,
                turnFrames[turn],
                driveFrames,
            );
            const { x, y, turnX, turnY, yaw, rotation } = motion;
            const obstructed =
                drive !== 1 &&
                (blocked(maze, x, y, 21.8) ||
                    blocked(maze, turnX, turnY, 21.8));
            const gain = range - distance(goal, motion);
            let progress = obstructed
                ? 0
                : clamp(
                      round(3 + (gain * 3) / (STEP_MOVE * driveFrames)),
                      0,
                      6,
                  );
            // At close range the player benefits from opening space.
            if (visible && range < 170 && !obstructed)
                progress = clamp(
                    3 + round((-gain * 2) / (frames * STEP_MOVE)),
                    1,
                    5,
                );
            const bearing = visible ? atan2(goal.y - y, goal.x - x) : heading;
            let aim = alignment(angleDelta(bearing, yaw));
            const risk = checkRisk
                ? bulletRisk(
                      game,
                      tank,
                      (x - tank.x) / (frames * DT),
                      (y - tank.y) / (frames * DT),
                  )
                : 0;
            let effect = shotEffect(maze, tank, enemy, motion, false);

            // Each intervention changes one sensor. Edits use only public
            // geometry and motion, independent of the intervention number.
            if (h === 1 && !visible) progress = 6 - progress;
            if (h === 2)
                aim = alignment(angleDelta(heading, tank.angle - rotation));
            if (h === 3 && effect > 1) effect = 0;
            if (h === 4 && !effect && drive !== 1) effect = 3;
            if (edit === 1) {
                const advance =
                    distance(tank, nearby) - distance(nearby, motion);
                progress = obstructed
                    ? 0
                    : clamp(
                          round(3 + (advance * 3.6) / (STEP_MOVE * frames)),
                          0,
                          6,
                      );
            }
            if (edit === 2) {
                const gap = abs(angleDelta(heading, yaw));
                aim = clamp(4 - Math.ceil(max(0, gap - 0.055) / 0.24), 0, 4);
            }
            if (edit === 3)
                effect = shotEffect(maze, tank, enemy, motion, true);

            // The policy has 7 x 5 x 3 x 4 scores. Always offer hold before
            // fire, including when the muzzle is blocked.
            const base = ((progress * 5 + aim) * 3 + risk) * 4;
            codes.push(base + 1, base + effect);
        }
    }
    return { codes, turnFrames, visible, driveFrames };
}

function choose(codes, table, temperature, random) {
    let best = -Infinity,
        index = -1;
    for (let i = 0; i < codes.length; i++) {
        // Gumbel noise samples the softmax. Zero temperature keeps the
        // first maximum and consumes no random numbers.
        let score = table[codes[i]];
        if (temperature > 0)
            score -= temperature * Math.log(-Math.log(max(1e-15, random())));
        if (score > best) {
            best = score;
            index = i;
        }
    }
    return index;
}

function apply(game, id, index, frames, observation) {
    // Action index = 6 * drive + 2 * turn + fire.
    const turn = Math.floor(index / 2) % 3;
    const controls = {
        drive: DRIVES[Math.floor(index / 6)],
        turn: TURNS[turn],
        fire: Boolean(index % 2),
    };
    game.setControls(id, controls, frames * DT + 0.00001);
    // setPlan enables the engine's shot veto. Use raw timed controls so
    // that the selected action reaches the game without that extra filter.
    const tank = game.tanks[id];
    tank.turnUntil = game.elapsed + observation.turnFrames[turn] * DT;
    tank.pendingFireAt = tank.turnUntil;
}

function publicState(game, id, observation) {
    const tank = game.tanks[id],
        enemy = game.tanks[1 - id];
    const nearest = game.bullets.length
        ? round(min(...game.bullets.map((b) => distance(tank, b))))
        : -1;
    return [
        round(tank.x),
        round(tank.y),
        round((tank.angle * 180) / Math.PI),
        round(enemy.x),
        round(enemy.y),
        round((enemy.angle * 180) / Math.PI),
        game.shots[id],
        game.shots[1 - id],
        game.bullets.length,
        nearest,
        Number(observation.visible),
        observation.turnFrames[1],
        observation.turnFrames[2],
        observation.driveFrames,
    ];
}

const opponentTable = Array.from({ length: 420 }, (_, code) => {
    const effect = code % 4;
    const risk = Math.floor(code / 4) % 3;
    const aim = Math.floor(code / 12) % 5;
    const progress = Math.floor(code / 60);
    return (
        1.4 * progress +
        [0, 1, 3, 6, 8][aim] -
        [0, 5, 19][risk] +
        [-11, 0, 4, 10][effect]
    );
});

// The public trace rounds positions and omits pending commands. Hash the
// full precision physics state before either player issues a new command.
function stateKey(game, stopAt) {
    const snapshot = {
        walls: game.maze.walls,
        links: game.maze.links,
        elapsed: game.elapsed,
        timeLeft: game.timeLeft,
        shots: game.shots,
        stopAt,
        tanks: game.tanks.map((t) => [
            t.id,
            t.x,
            t.y,
            t.angle,
            t.alive,
            t.cooldown,
            t.executedDrive,
            t.executedTurn,
            t.drive,
            t.turn,
            t.commandUntil,
            t.turnUntil,
            t.pendingFire,
            t.pendingFireAt,
        ]),
        bullets: game.bullets.map((b) => [
            b.owner,
            b.x,
            b.y,
            b.vx,
            b.vy,
            b.age,
            b.bounces,
        ]),
    };
    return createHash("sha256").update(JSON.stringify(snapshot)).digest("hex");
}

export function run(
    seed,
    {
        hard = 0,
        h = 0,
        edit = 0,
        table,
        log = false,
        explore = 0,
        rng: rollSeed = 0,
        inspect_at: inspectAt,
        override,
    },
) {
    const game = new Game(seed);
    const id = seed % 2,
        opponent = 1 - id;
    const random = rng((rollSeed + seed) >>> 0);
    const trace = [];
    const stopAt = [0, 0];
    let inspection;
    let steps = 0,
        visibleSteps = 0,
        nextOpponent = 0;
    let nearest = distance(game.tanks[0], game.tanks[1]);
    game.start();
    for (let tick = 0; game.phase === "running"; tick++) {
        // Both players observe the same frame before either command takes effect.
        const own =
            tick % PLAYER_FRAMES === 0
                ? observe(game, id, PLAYER_FRAMES, h, edit)
                : null;
        const late = tick > 270;
        const frames = hard ? (late ? 6 : 24) : late ? 8 : 30;
        const other =
            tick === nextOpponent
                ? observe(game, opponent, frames, 0, 0, hard || late)
                : null;
        if (own) {
            // inspect_at counts player decisions from zero, even with logging
            // off. Each edit reads the same state and leaves play unchanged.
            if (steps === inspectAt) {
                const reports = (variant) =>
                    observe(game, id, PLAYER_FRAMES, h, variant).codes;
                inspection = {
                    state_key: stateKey(game, stopAt),
                    variants: {
                        path: reports(1),
                        aim: reports(2),
                        danger: reports(3),
                    },
                };
            }
            nearest = min(nearest, distance(game.tanks[0], game.tanks[1]));
            if (own.visible) visibleSteps++;
            const index =
                steps === inspectAt && override !== undefined
                    ? override
                    : choose(own.codes, table, explore, random);
            if (log)
                trace.push([
                    tick,
                    own.codes,
                    index,
                    publicState(game, id, own),
                ]);
            steps++;
            apply(game, id, index, PLAYER_FRAMES, own);
            stopAt[id] = tick + own.driveFrames;
        }
        if (other) {
            const index = choose(other.codes, opponentTable, 0, random);
            apply(game, opponent, index, frames, other);
            stopAt[opponent] = tick + other.driveFrames;
            nextOpponent += frames;
        }
        for (const tank of game.tanks) {
            if (tick >= stopAt[tank.id]) tank.drive = "stop";
        }
        game.step(DT);
    }
    const win = Number(game.result === id);
    const draw = Number(game.result === null);
    const score =
        0.8 * win +
        0.3 * draw +
        0.08 * clamp(1 - nearest / 720, 0, 1) +
        0.06 * min(1, game.shots[id] / 2) +
        0.06 * min(visibleSteps / 6, 1);
    return {
        win,
        score,
        outcome: win ? "win" : draw ? "draw" : "loss",
        steps,
        trace,
        ...inspection,
    };
}

if (
    process.argv[1] &&
    import.meta.url === pathToFileURL(process.argv[1]).href
) {
    const lines = createInterface({
        input: process.stdin,
        crlfDelay: Infinity,
    });
    for await (const line of lines) {
        const job = JSON.parse(line);
        if (job.table.length !== 420 || !job.table.every(Number.isFinite))
            throw Error("expected 420 finite scores");
        console.log(JSON.stringify(job.seeds.map((seed) => run(seed, job))));
    }
}
