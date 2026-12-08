// What each decisions.jsonl row records about its action (#259): the
// distribution the selected action was drawn from, the action the controller
// applied, and why the two differ.
//
// `selected` is the row's `chosen`. `applied` is in the question's option space
// (a motion id, or fire/hold after any veto), with the game's raw controls. An
// override names only what the controller itself reported: the safety
// projection of a motion (decide()'s `constraints.policy_motion_changed`, or
// applyPlanDecision's `revalidated`) and the fire veto
// (`constraints.fire_vetoed`, or applyPlanDecision's `fire_veto`). Anything
// else that changed the action, an injected controller fault included, shows
// only as applied != selected with an override of kind null: the row never
// says what caused it. The shape is DecisionAction's
// (honing/backends/reef/records.py).

// How the round chose: a rollout samples the model's own probabilities, and is
// a behavior sample. A teacher's answer trains as a label only. An evaluation
// takes the most probable option (of the admissible motions, for a motion) to
// measure the policy, and never trains: how a choice was made does not make an
// evaluation's round training data (#259). The episode's split, which Honing's
// data provider checks as well, says whether it was played for training.
const POLICY = {
    rollout: { sampled_from: "model", eligibility: "behavior" },
    evaluation: {
        sampled_from: "greedy",
        eligibility: "ineligible",
        eligibility_reason: "evaluation",
    },
    "teacher-demonstration": {
        sampled_from: "greedy",
        eligibility: "label",
        eligibility_reason: "teacher",
    },
};

const motionOf = (controls) => `${controls.drive}_${controls.turn}`;

// The override of one question, from the option the reported overrides lead
// to (`explained`, with their `reasons`) and the option actually applied.
function override(selected, explained, actual, kind, reasons) {
    if (actual === selected) return null;
    if (actual === explained && reasons.length)
        return { kind, detail: reasons.join("; ") };
    return { kind: null, detail: null };
}

function motionAction(response, applied) {
    const selected = response.policy_motion_id,
        reasons = [];
    let explained = selected;
    if (response.motion_id !== selected) {
        reasons.push(
            `motion ${selected} is not admissible, projected to ${response.motion_id}`,
        );
        explained = response.motion_id;
    }
    // A revalidation of another motion than the one decided is no override of
    // this decision's: something else changed the request first.
    const revalidated = applied.revalidated;
    if (revalidated && revalidated.requested === explained) {
        reasons.push(
            `motion ${revalidated.requested} failed revalidation, executed ${revalidated.executed}`,
        );
        explained = revalidated.executed;
    } else if (revalidated) explained = null;
    const actual = motionOf(applied.controls);
    return {
        applied: { motion: actual },
        override: override(
            selected,
            explained,
            actual,
            "safety_projection",
            reasons,
        ),
    };
}

function weaponAction(response, applied) {
    const selected = response.weapon_choice,
        reasons = [];
    let explained = selected;
    if (response.constraints.fire_vetoed) {
        reasons.push(
            `fire is not permitted after motion ${response.motion_id}`,
        );
        explained = "hold";
    }
    const veto = applied.fire_veto;
    if (veto && veto.requested_motion === response.motion_id) {
        reasons.push(`fire vetoed when applied: ${veto.reason}`);
        explained = "hold";
    } else if (veto) explained = null;
    const actual = applied.controls.fire ? "fire" : "hold";
    return {
        applied: { weapon: actual },
        override: override(
            selected,
            explained,
            actual,
            "permission_veto",
            reasons,
        ),
    };
}

// The `action` of each row `response` makes, in the order of its
// `honing_results`. `kind` is the round's manifest kind, and `applied` what
// the controller returned, after anything that changed it since. A
// controls-v3 row's applied action is null (unknown): the assist can change
// the drive and turn frame by frame after the decision, and the row does not
// see what it executed.
export function decisionActions(body, response, applied, kind) {
    const policy = POLICY[kind];
    if (!policy) throw Error(`Unknown round kind ${kind}`);
    return response.honing_results.map((call) => {
        const heads = Object.keys(call.questions);
        let action = { applied: null, override: null };
        if (body.protocol === "plans-v1") {
            if (heads.length !== 1 || !["motion", "weapon"].includes(heads[0]))
                throw Error(`A plans-v1 call asks ${heads.join(", ")}`);
            const one =
                heads[0] === "motion"
                    ? motionAction(response, applied)
                    : weaponAction(response, applied);
            action = {
                applied: {
                    options: one.applied,
                    controls: { ...applied.controls },
                },
                override: one.override,
            };
        }
        return {
            sampled_from: policy.sampled_from,
            applied: action.applied,
            override: action.override,
            ack: null,
            eligibility: policy.eligibility,
            eligibility_reason: policy.eligibility_reason ?? null,
        };
    });
}
