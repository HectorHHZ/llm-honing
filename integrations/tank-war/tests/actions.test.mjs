import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, readFile, readdir, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { decisionActions } from "../scripts/actions.mjs";
import { playMatch } from "../scripts/match.mjs";

const lines = async (file) =>
    (await readFile(file, "utf8"))
        .split("\n")
        .filter(Boolean)
        .map((l) => JSON.parse(l));

// A plans-v1 response as decide() gives it, for policy motion `policy`
// projected to `motion`, and weapon choice `weapon` (`permitted` or not).
function plansResponse({
    policy = "forward_none",
    motion = policy,
    weapon = "hold",
    permitted = true,
}) {
    return {
        policy_motion_id: policy,
        motion_id: motion,
        weapon_choice: weapon,
        constraints: {
            policy_motion_changed: policy !== motion,
            fire_permitted: permitted,
            fire_vetoed: weapon === "fire" && !permitted,
        },
        honing_results: [
            { id: "d:motion", questions: { motion: {} } },
            { id: "d:weapon:" + motion, questions: { weapon: {} } },
        ],
    };
}
const applied = (motion, fire, extra = {}) => {
    const [drive, turn] = motion.split("_");
    return { motion_id: motion, controls: { drive, turn, fire }, ...extra };
};
const PLANS = { protocol: "plans-v1" };
const actions = (response, done, kind = "rollout") =>
    decisionActions(PLANS, response, done, kind);

test("an action applied as selected has no override, and records the options and the raw controls", () => {
    const [motion, weapon] = actions(
        plansResponse({ weapon: "fire" }),
        applied("forward_none", true),
    );
    assert.deepEqual(motion, {
        sampled_from: "model",
        applied: {
            options: { motion: "forward_none" },
            controls: { drive: "forward", turn: "none", fire: true },
        },
        override: null,
        ack: null,
        eligibility: "behavior",
        eligibility_reason: null,
    });
    assert.deepEqual(weapon.applied.options, { weapon: "fire" });
    assert.equal(weapon.override, null);
});

test("a safety-projected motion is a safety projection, when decided and when applied", () => {
    const [decided] = actions(
        plansResponse({ policy: "forward_left", motion: "stop_none" }),
        applied("stop_none", false),
    );
    assert.equal(decided.override.kind, "safety_projection");
    assert.match(decided.override.detail, /forward_left is not admissible/);
    assert.deepEqual(decided.applied.options, { motion: "stop_none" });
    const [revalidated] = actions(
        plansResponse({ policy: "forward_left" }),
        applied("reverse_none", false, {
            revalidated: {
                requested: "forward_left",
                executed: "reverse_none",
            },
        }),
    );
    assert.equal(revalidated.override.kind, "safety_projection");
    assert.match(revalidated.override.detail, /failed revalidation/);
    // Both in one decision: the detail gives each step.
    const [both] = actions(
        plansResponse({ policy: "forward_left", motion: "stop_none" }),
        applied("reverse_none", false, {
            revalidated: { requested: "stop_none", executed: "reverse_none" },
        }),
    );
    assert.equal(both.override.kind, "safety_projection");
    assert.equal(both.override.detail.split("; ").length, 2);
});

test("a fire veto is a permission veto, when decided and when applied", () => {
    const [, decided] = actions(
        plansResponse({ weapon: "fire", permitted: false }),
        applied("forward_none", false),
    );
    assert.deepEqual(decided.applied.options, { weapon: "hold" });
    assert.equal(decided.override.kind, "permission_veto");
    assert.match(decided.override.detail, /not permitted after motion/);
    const [, vetoed] = actions(
        plansResponse({ weapon: "fire" }),
        applied("forward_none", false, {
            fire_veto: {
                requested_motion: "forward_none",
                reason: "fresh_shot_unavailable",
            },
        }),
    );
    assert.equal(vetoed.override.kind, "permission_veto");
    assert.match(vetoed.override.detail, /fresh_shot_unavailable/);
});

test("a change the controller did not report is an override of no kind, with no detail", () => {
    const unexplained = { kind: null, detail: null };
    // A motion swapped after the decision, a turn swapped after apply, a fire dropped after apply.
    const [moved] = actions(plansResponse({}), applied("reverse_none", false));
    const [turned] = actions(
        plansResponse({ policy: "forward_left" }),
        applied("forward_right", false),
    );
    const [, dropped] = actions(
        plansResponse({ weapon: "fire" }),
        applied("forward_none", false),
    );
    // A revalidation or a veto of a request other than the one decided: something changed the request first.
    const [revalidated] = actions(
        plansResponse({}),
        applied("stop_none", false, {
            revalidated: { requested: "reverse_none", executed: "stop_none" },
        }),
    );
    const [, vetoed] = actions(
        plansResponse({ weapon: "fire" }),
        applied("reverse_none", false, {
            fire_veto: { requested_motion: "reverse_none", reason: "x" },
        }),
    );
    // A projection that does not lead to what was applied explains nothing.
    const [projected] = actions(
        plansResponse({ policy: "forward_left", motion: "stop_none" }),
        applied("reverse_none", false),
    );
    for (const action of [
        moved,
        turned,
        dropped,
        revalidated,
        vetoed,
        projected,
    ])
        assert.deepEqual(action.override, unexplained);
});

test("the round's kind says how the choice was drawn and whether it trains", () => {
    const one = (kind) =>
        actions(plansResponse({}), applied("forward_none", false), kind)[0];
    assert.deepEqual(
        [one("rollout").sampled_from, one("rollout").eligibility],
        ["model", "behavior"],
    );
    assert.deepEqual(
        [
            one("evaluation").sampled_from,
            one("evaluation").eligibility,
            one("evaluation").eligibility_reason,
        ],
        // An evaluation measures the policy, so it never trains, not even as a label (#259).
        ["greedy", "ineligible", "evaluation"],
    );
    assert.deepEqual(
        [
            one("teacher-demonstration").sampled_from,
            one("teacher-demonstration").eligibility,
            one("teacher-demonstration").eligibility_reason,
        ],
        ["greedy", "label", "teacher"],
    );
    assert.throws(() => one("scripted"), /Unknown round kind/);
});

test("a controls-v3 row's applied action is unknown, so it has no override", () => {
    const [row] = decisionActions(
        { protocol: "controls-v3" },
        {
            chosen: { drive: "forward", turn: "left", weapon: "fire" },
            honing_results: [
                { id: "c", questions: { drive: {}, turn: {}, weapon: {} } },
            ],
        },
        { controls: { drive: "forward", turn: "left", fire: true } },
        "rollout",
    );
    assert.deepEqual([row.applied, row.override], [null, null]);
});

// A recorded teacher round on `seed`, with the controller fault `kind` if given.
async function round(seed, kind, seconds = 20) {
    const dir = await mkdtemp(join(tmpdir(), "tank-actions-"));
    let controllerFaultFile;
    if (kind) {
        controllerFaultFile = join(dir, "fault.json");
        await writeFile(
            controllerFaultFile,
            JSON.stringify({
                layer: "controller",
                kind,
                instance: `${kind}-v1`,
            }),
        );
    }
    const out = join(dir, "out");
    await playMatch({
        seed,
        seat: "blue",
        out,
        teacher: true,
        seconds,
        controllerFaultFile,
    });
    return { out, rows: await lines(join(out, "decisions.jsonl")) };
}

test("a real round's apply-time overrides carry the controller's reason, and none is unexplained", async () => {
    const { out, rows } = await round(2003, null);
    const overrides = rows.map((row) => row.action.override).filter(Boolean);
    const kinds = new Set(overrides.map((o) => o.kind));
    assert.ok(kinds.has("safety_projection") && kinds.has("permission_veto"), [
        ...kinds,
    ]);
    assert.ok(overrides.every((o) => o.kind !== null));
    assert.ok(overrides.some((o) => /failed revalidation/.test(o.detail)));
    assert.ok(overrides.some((o) => /when applied/.test(o.detail)));
    // Each apply-time reason is one the game logged for that decision's plan.
    const events = (await lines(join(out, "events.jsonl"))).map((e) => e.type);
    assert.ok(
        events.includes("plan_revalidate") && events.includes("plan_veto"),
    );
    for (const row of rows) {
        assert.equal(row.action.eligibility, "label");
        if (row.action.override === null)
            assert.deepEqual(row.action.applied.options, row.chosen);
        else assert.notDeepEqual(row.action.applied.options, row.chosen);
    }
});

for (const kind of [
    "swap_selected_turn",
    "drop_fire_after_selection",
    "wrong_legal_projection",
]) {
    test(`an injected ${kind} shows only as applied != selected, and no recorded row names it`, async () => {
        const { out, rows } = await round(2002, kind, 10);
        const faults = await lines(join(out, "private_fault_events.jsonl"));
        assert.ok(faults.length > 0);
        // A decision the fault changed has a row whose applied action differs from the selection with no reason.
        const unexplained = new Set(
            rows
                .filter(
                    (row) =>
                        row.action.override?.kind === null &&
                        row.action.override.detail === null,
                )
                .map((row) => row.decision),
        );
        assert.ok(unexplained.size > 0);
        assert.ok(
            [...unexplained].every((d) => faults.some((f) => f.decision === d)),
        );
        // The fault's name is only in its private events: no other output of the round holds it.
        for (const file of await readdir(out)) {
            if (file === "private_fault_events.jsonl") continue;
            const text = await readFile(join(out, file), "utf8");
            assert.ok(
                !text.includes(kind) && !text.includes(`${kind}-v1`),
                file,
            );
        }
    });
}
