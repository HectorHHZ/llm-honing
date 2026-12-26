#!/usr/bin/env bash
# System 2's server part of the scored run. For each group: play each start's two diagnostic episodes (layouts 2
# and 3), gather the four starts' episodes in <root>/sys2/g<k> by links (the harness start's live in g<k>-harness),
# then write the blinded inputs and the probes with system2.py. The diagnosis itself runs where the Claude CLI is
# logged in (RUNBOOK.md, System 2). A finished step is skipped on a rerun.
# Usage: run-system2.sh "<gpu-index> [<gpu-index> ...]" <root>
#
# Each GPU step takes the first listed GPU with no compute process, waits while none is free, and tries again when
# another process takes the GPU before the step locks it. The log is <root>/sys2/sys2.log.
set -u
cd "$(dirname "$0")/../../../.."
GPUS=$1
R=$(realpath "$2")
PY=${EXP1_PYTHON:-$PWD/integrations/ra2/.cache/nanojev-env/bin/python}
P=integrations/griddly/exp1/v0
LOG=$R/sys2/sys2.log
export NO_PROXY=127.0.0.1  # the decision server listens on localhost, as run-pilot.sh sets it
mkdir -p "$R/sys2"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
idle() {
  local g
  for g in $GPUS; do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$g")" ] && { echo "$g"; return 0; }
  done
  return 1
}
run() {  # run <name> <command...>: once on an idle GPU, again if another process took the GPU first
  local name=$1 g
  shift
  while :; do
    g=$(idle) || { sleep 60; continue; }
    log "start $name on GPU $g"
    if "$@" --gpu "$g" > "$R/sys2/$name.try.log" 2>&1; then
      cat "$R/sys2/$name.try.log" >> "$R/sys2/$name.log"
      log "done $name"
      return 0
    fi
    cat "$R/sys2/$name.try.log" >> "$R/sys2/$name.log"
    if grep -qE "already has a compute process|still have compute processes after" "$R/sys2/$name.try.log"; then
      log "GPU $g taken; waiting"
      sleep 60
      continue
    fi
    log "FAILED $name (sys2/$name.log)"
    return 1
  done
}
log "start; groups 1-8, GPUs $GPUS"
for k in 1 2 3 4 5 6 7 8; do
  W=$R/g$k
  H=$R/g$k-harness
  V=$R/sys2/g$k
  for s in clean weights-early weights-untrained; do
    [ -f "$W/evals/$s-diagnostic/diagnostic-val/evaluation.json" ] || run "g$k-$s-diagnostic" \
      "$PY" $P/pilot.py --work "$W" evaluate --label "$s-diagnostic" --checkpoint "$W/starts/$s/checkpoint" \
      --suite diagnostic --split val || exit 1
  done
  [ -f "$H/evals/harness-diagnostic/diagnostic-val/evaluation.json" ] || run "g$k-harness-diagnostic" \
    "$PY" $P/pilot.py --work "$H" evaluate --label harness-diagnostic --checkpoint "$H/starts/harness/checkpoint" \
    --harness "$H/starts/harness/harness" --suite diagnostic --split val || exit 1
  mkdir -p "$V/evals" "$V/starts"
  for s in clean weights-early weights-untrained; do ln -sfn "$W/evals/$s-diagnostic" "$V/evals/$s-diagnostic"; done
  ln -sfn "$H/evals/harness-diagnostic" "$V/evals/harness-diagnostic"
  # The probes replay each episode under the clean weights (the reference) and the untrained ones (the alternate).
  for s in clean weights-untrained; do ln -sfn "$W/starts/$s" "$V/starts/$s"; done
  if [ ! -f "$V/diagnosis/inputs.jsonl" ]; then
    if "$PY" $P/system2.py --work "$V" --out "$V/diagnosis" inputs --forbidden-terms $P/diagnosis-forbidden-terms.txt \
      >> "$R/sys2/g$k-inputs.log" 2>&1; then
      log "done g$k-inputs"
    else
      log "FAILED g$k-inputs (sys2/g$k-inputs.log)"
      exit 1
    fi
  fi
  [ -f "$V/diagnosis/probe-inputs.jsonl" ] || run "g$k-probes" "$PY" $P/system2.py --work "$V" --out "$V/diagnosis" probes \
    || exit 1
done
log "all groups done"
