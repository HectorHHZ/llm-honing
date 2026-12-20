"""Run REA-Issac games with a fixed table of action scores.

Each JSON line contains one batch of seeds and the arguments to run().
Each response lists the episodes in seed order.
"""

from __future__ import annotations

import json
import random
import sys
from collections import deque
from collections.abc import Sequence
from math import exp, hypot

from integrations.rea_issac.engine import CX, CY, DIRECTIONS, FPS, HEIGHT, WIDTH, Action, Engine

MOVES = ((0, 0), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
SHOTS = (MOVES[0], *MOVES[1::2])
UNIT = tuple((dx / max(1, hypot(dx, dy)), dy / max(1, hypot(dx, dy))) for dx, dy in MOVES)
DOOR = ((CX, 0), (WIDTH, CY), (CX, HEIGHT), (0, CY))
TICKS = 1800
FRAME = 8
Point = tuple[float, float]
Graph = dict[str, list[tuple[str, int]]]


def setup(seed: int, hard: int) -> Engine:
    """Start a dungeon at the entrance. Hard mode adds a chaser to each combat room."""
    game = Engine(seed, TICKS)
    if hard:
        for room in game.rooms.values():
            if room["kind"] == "combat":
                room["enemies"].append(game._enemy("chaser", 355, 165))
            for enemy in room["enemies"]:
                enemy["speed"] *= 1.12
    return game


def _route(game: Engine, graph: Graph) -> Point:
    """Take a visible boss door or follow the shortest known route to an unvisited room."""
    state = game.observe()
    options = []
    for door in state["doors"]:
        index = tuple(DIRECTIONS).index(door["direction"])
        if door["style"] == "boss":
            return DOOR[index]
        options.append((door["destination"], index))
    graph[game.current] = options
    visited = {room["id"] for room in state["map"] if room["visited"]}
    todo = deque(options)
    seen = {game.current}
    while todo:
        dest, index = todo.popleft()
        if dest in seen:
            continue
        if dest not in visited:
            return DOOR[index]
        seen.add(dest)
        todo.extend((neighbor, index) for neighbor, _ in graph.get(dest, []))
    return DOOR[options[0][1]]


def _select(ids: list[int], table: Sequence[float], temperature: float, rnd: random.Random) -> int:
    if not temperature:
        return max(range(len(ids)), key=lambda i: table[ids[i]])
    top = max(table[x] for x in ids)
    weights = [exp((table[x] - top) / temperature) for x in ids]
    return rnd.choices(range(len(ids)), weights=weights)[0]


def _waypoint(game: Engine, door: Point) -> Point:
    player = game.player
    x, y = player["x"], player["y"]
    tx, ty = door
    for drop in game.room["pickups"]:
        heal = drop["kind"] == "heart" and player["health"] < player["max_health"]
        upgrade = drop["kind"] == "upgrade" and player["coins"] >= drop.get("price", 0)
        if heal or upgrade:
            tx, ty = drop["x"], drop["y"]
            break
    # Every rock layout leaves the center axes clear.
    if game.room["rocks"] and min(abs(tx - x), abs(ty - y)) > 35 and max(abs(x - CX), abs(y - CY)) > 35:
        return CX, CY
    return tx, ty


def _distances(game: Engine, target: Point, step: float) -> list[float]:
    x, y = game.player["x"], game.player["y"]
    tx, ty = target
    ranks = [hypot(tx - x - dx * step, ty - y - dy * step) for dx, dy in UNIT]
    if game.room["rocks"]:
        for i, (mx, my) in enumerate(UNIT[1:], 1):
            for t in (0.34, 0.66, 1):
                xx = max(43, min(597, x + mx * t * step))
                yy = max(51, min(365, y + my * t * step))
                if game.blocked(xx, yy, 10):
                    ranks[i] += 120
                    break
    return ranks


def _report(progress: int, alignment: int, risk: int = 0, opportunity: int = 1) -> int:
    """Pack the four feature grades into one of 7 x 5 x 3 x 4 table rows."""
    return progress * 60 + alignment * 12 + risk * 4 + opportunity


def _navigation(game: Engine, target: Point, step: float) -> tuple[list[int], list[int]]:
    x, y = game.player["x"], game.player["y"]
    tx, ty = target
    # Near a door a full step can hit the wall before it triggers the exit.
    # A diagonal move reduces the distance along the exit axis.
    if tx in (0, WIDTH) and abs(x - tx) < 48 and abs(y - ty) < 28:
        outward = 3 if tx == WIDTH else 7
        diagonal = outward + ((1 if y < ty else -1) * (1 if tx == WIDTH else -1))
        return [diagonal], [_report(6, 4)]
    if ty in (0, HEIGHT) and abs(y - ty) < 56 and abs(x - tx) < 28:
        diagonal = (2 if x < tx else 8) if ty == 0 else (4 if x < tx else 6)
        return [diagonal], [_report(6, 4)]
    ranks = _distances(game, target, step)
    opts = sorted(range(1, 9), key=ranks.__getitem__)
    cutoff = min(hypot(tx - x, ty - y) - 2, ranks[opts[0]] + 9)
    valid = sorted(i for i in opts[:3] if ranks[i] < cutoff) or opts[:1]
    ids = []
    for i in valid:
        diff = ranks[i] - ranks[opts[0]]
        progress = 6 if diff < 2 else 5 if diff < 5 else 4
        ids.append(_report(progress, 4 if diff < 3 else 3))
    return valid, ids


def _lane(game: Engine, target: Point, gap: float) -> tuple[Point, bool]:
    """Find a firing position on a horizontal or vertical line through the target."""
    x, y = game.player["x"], game.player["y"]
    tx, ty = target
    dx, dy = tx - x, ty - y
    horizontal = abs(dx) > abs(dy)
    across = (tx - (gap if dx > 0 else -gap), ty)
    vertical = (tx, ty - (gap if dy > 0 else -gap))
    gx, gy = across if horizontal else vertical
    if game.blocked(gx, gy, 10) or hypot(dx, dy) < 58:
        gx, gy = vertical if horizontal else across
    gx = max(60, min(580, gx))
    gy = max(70, min(346, gy))

    def clear(ax: float, ay: float) -> bool:
        return not any(
            min(ax, tx) < rx + rw + 5 and max(ax, tx) > rx - 5 and min(ay, ty) < ry + rh + 5 and max(ay, ty) > ry - 5
            for rx, ry, rw, rh in game.room["rocks"]
        )

    lane_clear = clear(x, ty) if horizontal else clear(tx, y)
    if lane_clear:
        return (gx, gy), False
    options = [
        (tx + i * gap, ty + j * gap)
        for i, j in SHOTS[1:]
        if not game.blocked(tx + i * gap, ty + j * gap, 10) and clear(tx + i * gap, ty + j * gap)
    ]
    if options:
        gx, gy = min(options, key=lambda pos: hypot(pos[0] - x, pos[1] - y))
    if abs(gx - x) > abs(gy - y) and abs(y - CY) > 30:
        gx, gy = x, CY
    elif abs(gy - y) >= abs(gx - x) and abs(x - CX) > 30:
        gx, gy = CX, y
    return (gx, gy), True


def _hazards(game: Engine, edits: tuple[int, ...]) -> list[tuple[float, float, float]]:
    hazards = [(e["x"], e["y"], e["radius"] + e["speed"] * 0.26) for e in game.room["enemies"] if e["contact_damage"]]
    for seconds in ((0.27, 0.48) if 3 in edits else (0.27,)):
        hazards.extend(
            (b["x"] + b["vx"] * seconds, b["y"] + b["vy"] * seconds, 4) for b in game.bullets if b["hostile"]
        )
    return hazards


def _risk(clearance: float, blocked: bool, h: int, edits: tuple[int, ...]) -> int:
    if blocked:
        return 2
    if 3 in edits:
        return 2 if clearance < 26 else 1 if clearance < 48 else 0
    risk = 2 if clearance < 21 else 1 if clearance < 38 else 0
    return 2 - risk if h == 4 else risk


def _progress(gain: float, distance: float, gap: float, h: int, edits: tuple[int, ...]) -> int:
    if 1 in edits:
        error = abs(distance - gap)
        return 6 if error < 35 else 4 if error < 75 else 2 if distance > 75 else 0
    grade = round(3 + 3 * gain)
    return 6 - grade if h == 1 else grade


def _alignment(miss: float, radius: float, blocked_lane: bool, h: int, edits: tuple[int, ...]) -> int:
    if 2 in edits:
        return max(0, 4 - round(miss / 17))
    grade = 2 if blocked_lane else sum(miss < radius + margin for margin in (1, 12, 28, 57))
    return 4 - grade if h == 2 else grade


def _moves(
    game: Engine, target: Point, radius: float, gap: float, step: float, h: int, edits: tuple[int, ...]
) -> list[int]:
    x, y = game.player["x"], game.player["y"]
    tx, ty = target
    (gx, gy), blocked_lane = _lane(game, target, gap)
    initial = hypot(x - gx, y - gy)
    hazards = _hazards(game, edits)
    ids = []
    for mx, my in UNIT:
        nx = x + mx * step
        ny = y + my * step
        gain = (initial - hypot(nx - gx, ny - gy)) / step
        progress = _progress(gain, hypot(nx - tx, ny - ty), gap, h, edits)
        miss = min(abs(nx - tx), abs(ny - ty))
        alignment = _alignment(miss, radius, blocked_lane, h, edits)
        clearance = min((hypot(ex - nx, ey - ny) - r for ex, ey, r in hazards), default=999)
        risk = _risk(clearance, game.blocked(nx, ny, 10), h, edits)
        ids.append(_report(progress, alignment, risk))
    return ids


def _shots(dx: float, dy: float, radius: float, h: int, edits: tuple[int, ...]) -> list[int]:
    distance = max(1, hypot(dx, dy))
    near = distance < 88 + 1.5 * radius
    shots = [_report(3, 0)]
    for sx, sy in SHOTS[1:]:
        along = (sx * dx + sy * dy) / distance
        off = abs(dx * sy - dy * sx)
        if 2 in edits:
            alignment = max(0, round(4 * along))
            opportunity = 3 if along > 0 and off < radius + 10 else 2 if along > 0.55 else 0
        else:
            alignment = sum(along > threshold for threshold in (0.0, 0.4, 0.68, 0.9))
            if h == 2:
                alignment = 4 - alignment
            opportunity = 3 if along > 0 and off <= radius + 5 else 2 if along > 0.65 else 0
            if near:
                opportunity = 1
            elif h == 3:
                opportunity = 3 - opportunity
        shots.append(_report(3, alignment, opportunity=opportunity))
    return shots


def _candidates(
    game: Engine, door: Point, h: int, edits: tuple[int, ...]
) -> tuple[Point, list[int], list[int], list[int]]:
    """Return the target, move reports, shot reports and move indices without advancing the game."""
    player = game.player
    x, y = player["x"], player["y"]
    enemies = game.room["enemies"]
    step = player["speed"] * FRAME / FPS
    if not enemies:
        target = _waypoint(game, door)
        valid, ids = _navigation(game, target, step)
        return target, ids, [], valid
    enemy = min(enemies, key=lambda e: (e["x"] - x) ** 2 + (e["y"] - y) ** 2)
    tx, ty = enemy["x"], enemy["y"]
    gap = 155 if enemy["kind"] == "boss" else 115
    ids = _moves(game, (tx, ty), enemy["radius"], gap, step, h, edits)
    shots = _shots(tx - x, ty - y, enemy["radius"], h, edits)
    return (tx, ty), ids, shots, list(range(len(MOVES)))


def _score(game: Engine) -> float:
    if game.status == "won":
        return 1.0
    cleared = sum(room["kind"] == "combat" and room["cleared"] for room in game.rooms.values())
    boss = game.room["kind"] == "boss"
    damage = 0.0
    if boss:
        enemies = game.room["enemies"]
        damage = 1 - enemies[0]["health"] / 125 if enemies else 1.0
    return (
        0.1 * min(1.0, game.metrics["kills"] / 12)
        + 0.1 * min(1.0, game.metrics["hits"] / 54)
        + cleared * 0.05
        + 0.1 * boss
        + 0.2 * damage
    )


def _override(i: int, j: int, steps: int, has_shot: bool, at: int | None, target: int | None) -> tuple[int, int]:
    """Intervene on one stream. Preserve any other decision in the same tick."""
    if target is not None:
        if at == steps:
            return target, j
        if has_shot and at == steps + 1:
            return i, target
    return i, j


def run(
    seed: int,
    hard: int,
    h: int,
    edit: int,
    table: Sequence[float],
    log: bool = False,
    explore: float = 0.0,
    rng: int = 0,
    inspect_at: int | None = None,
    override: int | None = None,
) -> dict[str, object]:
    """Play one dungeon. Each combat action includes a move and a separate shot decision.

    The harness fault h reverses progress (1), alignment (2), ranged opportunity
    (3) or risk (4). An edit estimates progress from distance (1), estimates aim
    from angle (2) or extends the risk forecast (3). Zero disables each change.

    inspect_at uses the zero-based decision index even when log is false.
    Each variant applies one additional edit before the selected action.
    Navigation keeps the same feasible moves and reports for all edits.
    """
    if hard not in (0, 1) or h not in range(5) or edit not in range(4):
        raise ValueError("expected hard in 0..1, h in 0..4 and edit in 0..3")
    if len(table) < 420 or explore < 0:
        raise ValueError("expected at least 420 scores and a nonnegative exploration temperature")
    if inspect_at is not None and (type(inspect_at) is not int or inspect_at < 0):
        raise ValueError("inspect_at must be a nonnegative decision index")
    inspection: dict[str, object] = {}
    game = setup(seed, hard)
    rnd = random.Random(seed + rng)
    trace: list[list[object]] = []
    graph: Graph = {}
    last = None
    steps = 0
    while game.status == "running":
        player = game.player
        x, y = player["x"], player["y"]
        if game.current != last:
            door = _route(game, graph)
            last = game.current
        (tx, ty), ids, shots, valid = _candidates(game, door, h, (edit,))
        if inspect_at == steps or (shots and inspect_at == steps + 1):
            # Both decisions precede the same engine step. Only their candidate lists differ.
            variants = {}
            for change, name in enumerate(("path", "aim", "danger"), 1):
                _, moves, attacks, _ = _candidates(game, door, h, (edit, change))
                variants[name] = attacks if inspect_at != steps else moves
            inspection = {"state_key": game.digest(), "variants": variants}
        i = _select(ids, table, explore, rnd)
        j = _select(shots, table, explore, rnd) if shots else 0
        i, j = _override(i, j, steps, bool(shots), inspect_at, override)
        steps += 1 + int(bool(shots))
        if log:
            public: list[object] = [
                game.current,
                round(x),
                round(y),
                player["health"],
                len(game.room["enemies"]),
                game.metrics["kills"],
                round(tx),
                round(ty),
                sum(1 for bullet in game.bullets if bullet["hostile"]),
            ]
            if not shots:
                public.append(valid)
            trace.append([game.tick, ids, i, public])
            if shots:
                trace.append([game.tick, shots, j, public])
        game.step(Action(*MOVES[valid[i]], *SHOTS[j]), FRAME)
    if inspect_at is not None and not inspection:
        raise ValueError(f"decision {inspect_at} exceeds episode length of {steps} decisions")
    return {
        "win": int(game.status == "won"),
        "score": _score(game),
        "outcome": {"won": "win", "truncated": "timeout", "lost": "loss"}[game.status],
        "steps": steps,
        "trace": trace,
        **inspection,
    }


def serve() -> None:
    for line in sys.stdin:
        request = json.loads(line)
        seeds = request.pop("seeds")
        results = [run(seed, **request) for seed in seeds]
        print(json.dumps(results, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    serve()
