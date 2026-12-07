# REA-Issac Exp 0 v0 runbook

These commands use the pinned NanoJev configuration. For a Kev-4B experiment
from PR #286, first freeze the clean Kev checkpoint and validate the Kev
weights, harness, and controller interventions. Capture and probe rendering
need to use the Kev adapter's request and audit records.

The collection uses the two NanoJev checkpoints and three interventions in
`FAULT_VALIDATION.md`. The clean checkpoint and the reverse-movement checkpoint
need separately served, accessible `/v1/health` and `/v1/decide` endpoints.
The collector checks each service's revision and weight SHA-256. Both services
can be run by the checkpoint owner on their authorized Linux GPU host. The
person who verifies and scores the exported collection needs only Python 3.12
and the checkout at the revision named by the release receipt. Use the
selected clean checkpoint serving commands in [REPRODUCE.md](REPRODUCE.md).
Start the fault checkpoint in a separate service using its own verified
manifest, a free port, and a project-allocated GPU.

Run from a committed checkout of the collection code. Start the two services
and set `REA_ISSAC_CLEAN_SERVER` and `REA_ISSAC_FAULT_SERVER` to the respective
service URLs. If both endpoints use Honing bearer authentication, supply
`HONING_TOKEN` through the environment. Keep endpoint credentials out of files.

```sh
python -m honing.backends.rea_issac_agent.collect_exp0 preflight \
  --clean-server "$REA_ISSAC_CLEAN_SERVER" \
  --out work/rea-issac-exp0/smoke

python -m honing.backends.rea_issac_agent.collect_exp0 collect \
  --clean-server "$REA_ISSAC_CLEAN_SERVER" \
  --fault-server "$REA_ISSAC_FAULT_SERVER" \
  --out work/rea-issac-exp0/v0
```

The collector first requires a kill and a native room-clear event outside the
starting room on preflight seed 8001. It rejects an existing preflight
receipt that only counted the cleared starting room. It then runs the four
arms on each of the 12 fixed seeds
9101 through 9112, with 1,800 ticks and three ticks per decision. Each arm gets
one attempt per seed. Audit replay and the selected/executed action sidecar,
repeat the first request to check identity at the 0.01 tolerance, and capture
matched-state evidence on up to 16 fixed, evenly spaced decision indices for
the harness and weights arms. The controller arm must have a verified axis-swap
trigger. The four arms within a seed form a single reset group.

Keep the ten eligible groups with the most injected-arm non-success outcomes,
breaking ties by ascending seed. Record the outcome of each selected control
and use the selected clean episode as the paired outcome for that group. These
pairs document outcomes without independently establishing whole-episode loss
causality. The other attempts and exclusion reasons remain in the collection.
Run batches serially. To continue an interrupted batch, use the same command
with `--resume`. A recorded interrupted episode is excluded and retained.

The completed directory includes the pinned code and model identities, native
logs, agent replies, component evidence, episode index, split manifest,
attempt ledger, exclusions, and file hashes. Before sharing, review the ledger
and machine metadata for your dataset destination. Keep the episode index,
matching metadata, fault comparisons, and evaluator-only evidence out of the
diagnoser context. A no-injection episode is a control with a null verified
component label.

Verify the finished directory using its pinned checkout. Verification checks
file coverage, hashes, counts, split groups, and required evidence without
network calls. Exact native replay is performed on the capture host and can
depend on its platform and engine runtime.

```sh
python -m honing.backends.rea_issac_agent.collect_exp0 verify \
  --out work/rea-issac-exp0/v0
```

## Prepare paired diagnosis inputs

Run while the pinned NanoJev services are reachable. For every selected
episode, the input builder picks up to four states at fixed intervals. It
queries the same checkpoint and request to verify identity at tolerance
0.01, then re-renders the saved observation using the clean harness and
queries the clean reference checkpoint with the original request. The
controller input check uses the documented mapping for every arm. The
tool records successful and failed probe calls in `probe-audit.jsonl`.
Only the sampled runtime evidence enters the diagnosis. Keep
`evaluator-map.json` and the raw probe audit outside model context.

```sh
python -m honing.backends.rea_issac_agent.prepare_exp0 \
  --collection work/rea-issac-exp0/v0 \
  --clean-server "$REA_ISSAC_CLEAN_SERVER" \
  --fault-server "$REA_ISSAC_FAULT_SERVER" \
  --out work/rea-issac-exp0/prepared
```

Run the two modes against the same collection with a fixed real API model.
Set `OPENAI_API_KEY` in the environment and pick `EXP0_API_MODEL` before
starting. Set token prices with `--input-rate`, `--cached-input-rate`, and
`--output-rate` in USD per million tokens if available. The runner records
unknown costs explicitly. The default allows one initial call plus up to
two retries for transient failures per case and mode. The request limit and
output token limit are written to the settings file before the first call.
The API supplies its served model identifier in each reply. If that
identifier is an alias, record that an immutable provider revision is
unavailable. To continue an interrupted run, pass `--resume` with the same
settings. Completed calls are reused.

```sh
python -m honing.backends.rea_issac_agent.diagnose_exp0 \
  --collection work/rea-issac-exp0/v0 \
  --prepared work/rea-issac-exp0/prepared \
  --model "$EXP0_API_MODEL" \
  --out work/rea-issac-exp0/diagnosis
```

## Score and reproduce offline

The offline scorer consumes one normalized JSONL reply per selected episode
and mode. Each row has `episode_id`, `mode` (`read` or `probe`), `label`
(`harness`, `weights`, `controller`, or `abstain`), and optional `cost_usd`.
Keep raw API replies, probe transcripts, failures, and usage with the separate
evaluation run record. The scorer rejects incomplete or unpaired inputs and
reports component accuracy, macro-F1, coverage, the control false-positive
rate, costs, and paired uncertainty grouped by reset seed. The interval is
conditional on the existing fault instances.

```sh
python -m honing.backends.rea_issac_agent.score_exp0 \
  --collection work/rea-issac-exp0/v0 \
  --replies work/rea-issac-exp0/diagnosis/normalized-replies.jsonl
```

Stage a local release with the verification and cost records. Review
the staged files for machine paths and private artifacts before upload.
Publish the staged directory under `rea-issac/v0/` in
`honinglab/exp0-data`, then use the resulting fixed HF commit SHA for the
fresh-environment check. The download command needs the Hugging Face
`hf` CLI and dataset access. Offline verification needs neither that CLI
nor a model API key.

```sh
python -m honing.backends.rea_issac_agent.release_exp0 stage \
  --collection work/rea-issac-exp0/v0 \
  --prepared work/rea-issac-exp0/prepared \
  --diagnosis work/rea-issac-exp0/diagnosis \
  --out work/rea-issac-exp0/release

python -m honing.backends.rea_issac_agent.release_exp0 verify \
  --release work/rea-issac-exp0/release

python -m honing.backends.rea_issac_agent.release_exp0 download-and-verify \
  --revision "$EXP0_HF_REVISION" \
  --out work/rea-issac-exp0/fresh-download
```

Record the HF commit, Git source revision, real-model evaluation receipt,
and fresh-download scores for #184 and #174.
