# REA-Issac ASCII map ablation (pilot)

This experiment changes only the model-visible REA-Issac maps. It branches from
the clean Kev-4B baseline at `5f96de02`; the game, public observation, model
checkpoint, harness, controller, actions, and three-tick decision duration are
unchanged. The selected checkpoint checksum is
`6f7043d0702a16292d5f6de947eb7b5237faa17d40fb0cf9900125effcebb8eb`.

| Input profile | Third map | Warden in room maps |
| --- | --- | --- |
| `ascii-v6` | Existing player-centered nearby view | One `B` cell |
| `ascii-v6-full-detail` | Entire room, 20 px per cell, with the same symbols and overlay order | One `B` cell |
| `ascii-v6-boss-footprint` | Existing nearby view | 3×3 `B` footprint |
| `ascii-v6-full-detail-boss-footprint` | Entire room detail | 3×3 `B` footprint |

The floor map and whole-room map remain present, so every condition has three
maps. The Warden keeps its existing `B` symbol. Its engine collision radius is
26 px, making a 3×3 footprint reasonable on the 20 px grid. A projectile
overlapping the footprint remains visible as `X`, following the existing
overlap convention. The full-room detail map uses fixed room coordinates like
the second map; its contents retain the third map's entity symbols and overlay
order. Combat actions remain the model's selections.

## Method

Use the same verified Kev checkpoint and frozen game with the same harness,
controller, 1,800-tick limit, and seeds for all four profiles. For each profile:

```sh
python -m honing.backends.rea_issac_agent.model_preflight \
  --decision-server "$DECISION_SERVER" \
  --out "work/rea-issac-map-ablation/$PROFILE" \
  --seeds 67 74 --observation-profile "$PROFILE"
```

Seeds 67 and 74 were chosen because the saved baseline reached and defeated
Warden in both. Seed 67 also contains the observed stationary segment in the
east combat room. This is a selected two-seed pilot, not a win-rate estimate.
Each run was checked with native replay and the agent audit. No model-visible
request was truncated and no combat action was overridden. GPU 1 ran seed 67;
GPU 6 ran seed 74, within the two-GPU limit. Both model services were stopped
afterward.

## Results

All eight valid games won. Warden contact and near-35 counts are tick counts
over the Warden fight. A surface gap of zero means collision boundaries touch.

| Seed | Input | Damage taken | Warden contact / combat ticks | Warden <35 px / combat ticks | Median surface gap | Longest stationary segment in east room |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 67 | Base | 6 | 20 / 229 | 129 / 229 | 26.4 px | 15 decisions |
| 67 | Full detail | 5 | 55 / 225 | 129 / 225 | 23.0 px | 8 decisions |
| 67 | Boss footprint | 6 | 17 / 223 | 127 / 223 | 24.1 px | 15 decisions |
| 67 | Both | 5 | 54 / 219 | 123 / 219 | 25.8 px | 8 decisions |
| 74 | Base | 8 | 34 / 299 | 167 / 299 | 31.0 px | 10 decisions |
| 74 | Full detail | 6 | 21 / 295 | 58 / 295 | 51.7 px | 10 decisions |
| 74 | Boss footprint | 7 | 28 / 291 | 185 / 291 | 10.0 px | 10 decisions |
| 74 | Both | 7 | 68 / 295 | 150 / 295 | 33.3 px | 10 decisions |

The saved v6 runs reproduced the prior seed-67 and seed-74 final state hashes
exactly. In a separate same-state check, the original request probabilities
reproduced with maximum error **0.0** across the 15 seed-67 decisions at ticks
324–366. Replacing only the third map lowered the probability of `NONE`
movement in **15/15** states and changed the top movement choice at ticks
**324, 333, 360, and 366**. The full-game stationary segment shortened from
15 to 8 decisions, but those rollouts diverged before the segment, so the
same-state checks are the more direct evidence of an input effect.

The full detail map changed behavior and reduced damage in these two games,
but its Warden contact result went in opposite directions across seeds. The
3×3 Warden footprint did not consistently increase separation. Neither change
is promoted to the clean #184 baseline on this pilot alone.

## Evidence and exclusions

The ignored local `work/rea-issac-map-ablation-20261205/` directory contains
all eight valid games, native replay and agent audit files, the 15 raw
same-state requests and replies, and the first attempts. The first
footprint implementation hid projectile marks inside its 3×3 area. Its two
runs are retained with the old renderer source but excluded from the table;
the corrected implementation renders projectile overlaps as `X`. An initial
full-detail-only run was also superseded by a rerun under the corrected source
version and is retained outside the table.

SHA-256: `summary.json`
`c8831e7b663aed2191eca27e97cda13f4f2d160696332baa647d00454017e7e9`;
`same-state-full-detail-s67-t324-366.json`
`f6a8d7a0971858bb52753aa6e87c701b9f1c07dd73ddd69288653421d522f2d9`.
These run files are not published by this branch, and the checkpoint still
needs a public download location for independent replication.
