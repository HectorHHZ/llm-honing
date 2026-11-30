# The GPU check

CI on GitHub's runners has no GPU. Every pull request also needs `check.sh` to pass on a GPU machine before
it merges, whatever it changes. It runs two lanes at once on six GPUs, in about 16 minutes:

1. `nanojev_strict.py` on the pinned NanoJev: every server reports the checksum it serves, a replay makes the
   same choices and states, a second GPU answers within 0.01, the rounds re-render and replay from their raw
   states, sft twice gives one checksum and moves toward the teacher's labels, and the fire edit raises p(fire)
   without turning a fire into a hold.
2. the tests marked `gpu`, then the tank direction edit (`configs/e2e/tank_direction_edit.json`), whose train
   move must publish, then the runner checks of the tank and workspace runners with Qwen3-0.6B served by SGLang.

The nightly check of `main` runs with `FULL=1` and adds the #171 fault library, gated, and the #177 and #170
checks on it (`scripts/e2e/tank_corrected.py`), which take hours.

## Asking for it

A reviewer with write access comments `/gpu` on the pull request. The `gpu` workflow labels it `gpu-queued`,
and the commit status `gpu` reads "Queued". The runner then sets it to running and to the result, and comments
the summary. A push after that sets the status back to pending, so the check that merges ran on the commit that
merges. Only branches of this repository run, never forks, since the runner executes the pull request's code.

## The runner

Any machine with six free GPUs can be one. It polls for `gpu-queued` pull requests, and for each:

1. checks that the latest `/gpu` comment's author has write access and the head is a branch of this repository,
2. moves the label to `gpu-running` and sets the status to running,
3. downloads the head commit as a tarball (no credentials on the GPU machine), then runs
   `scripts/gpu/setup.sh <env-dir>`, sources `<env-dir>/env.sh` and runs
   `scripts/gpu/check.sh <out-dir> <gpu> <gpu> <gpu> <gpu> <gpu> <gpu>`,
4. sets the status to success or failure, comments `summary.md`, and removes the label.

A pull request older than these scripts runs `main`'s copy of them. Today the runner is Xuan's, on Orchard H100s.

## By hand

```bash
scripts/gpu/setup.sh ~/honing-gpu
source ~/honing-gpu/env.sh
scripts/gpu/check.sh runs/gpu-check 0 1 2 3 4 5
```

When the runner is down, an admin who ran this on the pull request's head commit
can set the status by hand, linking the log:

```bash
gh api repos/HectorHHZ/llm-honing/statuses/<head sha> -f context=gpu -f state=success \
  -f description="check.sh by hand on <host>" -f target_url=<log link>
```
