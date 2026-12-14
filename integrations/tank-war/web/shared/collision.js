// The complete ink silhouette, including the barrel, fits inside this disk.
export const TANK_RADIUS = 22;
export const SHELL_RADIUS = 3;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
export function circleTouchesWall(x, y, radius, wall) {
    const dx = x - clamp(x, wall.x, wall.x + wall.w);
    const dy = y - clamp(y, wall.y, wall.y + wall.h);
    return dx * dx + dy * dy < radius * radius - 1e-8;
}

// Walls by grid cell, so a circle is tested only against the walls in the cells its bounding box overlaps
// instead of against all of them. A wall is listed in every cell its rectangle overlaps. A circle touches a wall
// only at a point of the wall closer than its radius, which lies inside the circle's bounding box and so in a cell
// of both: the walls skipped are walls the full scan finds clear too, and every answer is the one
// `walls.some(...)` gives. A shell's step then tests about 2 walls instead of 36, which is most of a round's time.
const GRID_CELL = 32;
const grids = new WeakMap();

// The grid of `walls`, rebuilt when the array's length changes, since makeMaze pushes walls while it builds.
export function wallGrid(walls) {
    const known = grids.get(walls);
    if (known && known.count === walls.length) return known;
    let x0 = Infinity,
        y0 = Infinity,
        x1 = -Infinity,
        y1 = -Infinity;
    for (const w of walls) {
        x0 = Math.min(x0, w.x);
        y0 = Math.min(y0, w.y);
        x1 = Math.max(x1, w.x + w.w);
        y1 = Math.max(y1, w.y + w.h);
    }
    const cols = walls.length ? Math.floor((x1 - x0) / GRID_CELL) + 1 : 0,
        rows = walls.length ? Math.floor((y1 - y0) / GRID_CELL) + 1 : 0,
        cells = Array.from({ length: cols * rows }, () => []);
    for (const w of walls)
        for (
            let cy = Math.floor((w.y - y0) / GRID_CELL);
            cy <= Math.floor((w.y + w.h - y0) / GRID_CELL);
            cy++
        )
            for (
                let cx = Math.floor((w.x - x0) / GRID_CELL);
                cx <= Math.floor((w.x + w.w - x0) / GRID_CELL);
                cx++
            )
                cells[cy * cols + cx].push(w);
    const grid = { count: walls.length, x0, y0, cols, rows, cells };
    grids.set(walls, grid);
    return grid;
}

// Whether touches(x, y, r, wall) holds for a wall of the grid. `touches` must be false for a wall farther than r
// from (x, y) on either axis, as circleTouchesWall and the engine's circleWall are.
export function nearWall(grid, x, y, r, touches) {
    const cx0 = Math.max(0, Math.floor((x - r - grid.x0) / GRID_CELL)),
        cx1 = Math.min(
            grid.cols - 1,
            Math.floor((x + r - grid.x0) / GRID_CELL),
        ),
        cy0 = Math.max(0, Math.floor((y - r - grid.y0) / GRID_CELL)),
        cy1 = Math.min(
            grid.rows - 1,
            Math.floor((y + r - grid.y0) / GRID_CELL),
        );
    for (let cy = cy0; cy <= cy1; cy++)
        for (let cx = cx0; cx <= cx1; cx++)
            for (const w of grid.cells[cy * grid.cols + cx])
                if (touches(x, y, r, w)) return true;
    return false;
}

export function moveTankPosition(maze, tank, dx, dy, dt, other, speed) {
    if (!Number.isFinite(dt) || dt <= 0) return;
    const length = Math.max(1, Math.hypot(dx, dy));
    const mx = (dx / length) * speed * dt,
        my = (dy / length) * speed * dt;
    // Bound spatial travel, not frame duration: a delayed frame cannot skip a wall.
    const steps = Math.max(1, Math.ceil(Math.hypot(mx, my) / 2));
    const grid = wallGrid(maze.walls);
    const free = (x, y) =>
        !nearWall(grid, x, y, TANK_RADIUS, circleTouchesWall) &&
        (!other?.alive ||
            Math.hypot(x - other.x, y - other.y) >= TANK_RADIUS * 2 - 1e-8);
    for (let i = 0; i < steps; i++) {
        const x = tank.x + mx / steps;
        if (free(x, tank.y)) tank.x = x;
        const y = tank.y + my / steps;
        if (free(tank.x, y)) tank.y = y;
    }
}
export function advanceShell(shell, dt, walls, onBounce = () => {}) {
    if (!Number.isFinite(dt) || dt <= 0) return shell;
    const steps = Math.max(
        1,
        Math.ceil((Math.hypot(shell.vx, shell.vy) * dt) / 2),
    );
    const step = dt / steps;
    const grid = wallGrid(walls);
    for (let i = 0; i < steps; i++) {
        let x = shell.x + shell.vx * step;
        if (nearWall(grid, x, shell.y, SHELL_RADIUS, circleTouchesWall)) {
            shell.vx *= -1;
            x = shell.x;
            shell.bounces++;
            onBounce(shell);
        }
        let y = shell.y + shell.vy * step;
        if (nearWall(grid, x, y, SHELL_RADIUS, circleTouchesWall)) {
            shell.vy *= -1;
            y = shell.y;
            shell.bounces++;
            onBounce(shell);
        }
        shell.x = x;
        shell.y = y;
        shell.age += step;
    }
    return shell;
}
