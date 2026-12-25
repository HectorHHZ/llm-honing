#!/usr/bin/env bash
# The pilot's GPU stages, one at a time, after pilot.py suites, starts and teacher have run.
# Usage: run-pilot.sh "<gpu-index> [<gpu-index> ...]" <work directory>
# EXP1_PYTHON is the NanoJev environment's interpreter (default: integrations/ra2/.cache/nanojev-env).
#
# Each stage runs on one GPU: the first of the listed GPUs that has no compute process when the stage starts. It
# waits for one as long as the queue's deadline allows: EXP1_QUEUE_HOURS (default 24) after the queue starts, no
# stage starts, and the queue stops. A stage already running then is not stopped. A GPU that another user's job
# takes before the stage locks it costs a retry, until the deadline. Before each training the work directory's disk must have
# 25 GB free. A stage whose result is already there is skipped, so the queue can be started again after a stop.
#
# Order: SFT and direction_edit from each start (train, gate evaluation, gate), then the layout 4 reports of the
# candidates that passed and of their starts, then GRPO the same way. A candidate that fails its gate gains 0 by
# the protocol, so it needs no report, and neither does a start none of whose candidates pass. EXP1_REPORT_TASKS
# sets the report size (default 50). EXP1_METHODS lists the trained methods to run (default "sft direction_edit
# grpo"); a method left out is neither trained nor reported. The harness methods (GEPA and Meta-Harness) run
# elsewhere and are imported as cells (pilot.py import-harness); a cell with a candidate harness is gated and
# reported here, the start's weights playing under the candidate's harness. EXP1_STARTS lists the starts (default "clean
# weights-early weights-untrained"). A start with its own harness (starts/<id>/harness) is evaluated under it,
# and so are its weights candidates. EXP1_AFTER_PID makes the queue wait for that process (another queue) to end
# first, so the two never hold GPUs at once; the deadline counts from when it stops waiting.
# Every stage keeps its own log under logs/, and status.log lists each stage, its GPU and each gate verdict.
#
# A scored group's work directory (one with plan.json, from pilot.py plan) reports on its own report suite, layouts 2
# and 3, and plays each start and candidate it reports on the transfer suite too, layout 4. With EXP1_PRUNE=1 a
# candidate's weights are deleted once its gate rejects it or its reports are done (pilot.py prune).
# The queue holds a GPU for at most EXP1_BUSY_HOURS (default 35) in a row: a stage that would start later waits
# EXP1_BREAK_HOURS (default 8) with no GPU first. The longest stage, SFT, takes a little over 4 hours, so no run of
# the queue holds a GPU for 40 hours. A wait for a free GPU at least as long as the break counts as one.
# EXP1_BUSY_FILE keeps that clock in a file, so queues run one after another share it. EXP1_BUSY_HOURS=none
# turns the break off, where the machine's owner allows a GPU to be held for as long as it is free.
# EXP1_MIN_FREE (default 1) is how many of the listed GPUs must be free for a stage to take one: a second queue
# run beside the first with EXP1_MIN_FREE=2 uses a GPU only when it leaves another free for other users.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
GPUS=$1
W=$(realpath "$2")
PY=${EXP1_PYTHON:-$PWD/integrations/ra2/.cache/nanojev-env/bin/python}
P=integrations/griddly/exp1/v0/pilot.py
LOGS=$W/logs
STATUS=$W/status.log
STARTS=${EXP1_STARTS:-clean weights-early weights-untrained}
if [ -n "${EXP1_AFTER_PID:-}" ]; then
  echo "$(date -u +%FT%TZ) waiting for process $EXP1_AFTER_PID to end" >> "$W/status.log"
  # Until the process is gone or a zombie: an exited child its parent has not reaped still answers kill -0.
  while ps -o stat= -p "$EXP1_AFTER_PID" | grep -qv "^Z"; do sleep 60; done
fi
# The pilot reports on the first EXP1_REPORT_TASKS layout 4 seeds of the report block: a layout 4 decision takes
# about 0.9 s on the server's GPU, so 100 seeds take about 2 h per model. A scored group reports on its whole report suite.
METHODS=${EXP1_METHODS:-sft direction_edit grpo}
QUEUE_HOURS=${EXP1_QUEUE_HOURS:-24}
DEADLINE=$(( $(date +%s) + QUEUE_HOURS * 3600 ))
BUSY_HOURS=${EXP1_BUSY_HOURS:-35}
BREAK_HOURS=${EXP1_BREAK_HOURS:-8}
BUSY_FILE=${EXP1_BUSY_FILE:-}
BUSY_SINCE=
[ -n "$BUSY_FILE" ] && [ -f "$BUSY_FILE" ] && BUSY_SINCE=$(cat "$BUSY_FILE")
busy_since() { BUSY_SINCE=$1; [ -z "$BUSY_FILE" ] || echo "$1" > "$BUSY_FILE"; }
if [ -f "$W/plan.json" ]; then
  REPORT=(--suite report --split heldout)
  REPORT_DIR=report-heldout
else
  REPORT=(--split heldout --limit "${EXP1_REPORT_TASKS:-50}")
  REPORT_DIR=pilot-heldout
fi
TRANSFER=
[ -f "$W/suites/transfer.jsonl" ] && TRANSFER=1
mkdir -p "$LOGS"
log() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; }
field() { python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ''))" "$1" "$2" 2>/dev/null; }

GPU=
rest() {  # a break with no GPU once the queue has held one for BUSY_HOURS in a row
  local now
  [ "$BUSY_HOURS" != none ] || return 0
  now=$(date +%s)
  [ -n "$BUSY_SINCE" ] || busy_since "$now"
  if [ $(( now - BUSY_SINCE )) -ge $(( BUSY_HOURS * 3600 )) ]; then
    log "held a GPU for ${BUSY_HOURS} h in a row; resting ${BREAK_HOURS} h with none"
    sleep $(( BREAK_HOURS * 3600 ))
    DEADLINE=$(( DEADLINE + BREAK_HOURS * 3600 ))
    busy_since "$(date +%s)"
  fi
}
pick_gpu() {  # sets GPU to the first listed GPU with no compute process, once at least MIN_FREE of them have
  # none, waiting until the queue's deadline
  local busy uuid waited free first
  rest
  waited=$(date +%s)
  while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
    free=0
    first=
    for g in $GPUS; do
      uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g")
      if ! printf '%s\n' "$busy" | grep -q "$uuid"; then
        free=$(( free + 1 ))
        [ -n "$first" ] || first=$g
      fi
    done
    if [ "$free" -ge "${EXP1_MIN_FREE:-1}" ]; then
      GPU=$first
      # A wait for a GPU as long as a break was one.
      [ $(( $(date +%s) - waited )) -lt $(( BREAK_HOURS * 3600 )) ] || busy_since "$(date +%s)"
      return 0
    fi
    sleep 30
  done
  log "none of GPUs $GPUS was free before the queue's ${QUEUE_HOURS} h deadline; stopping the queue"
  exit 1
}
disk_ok() {
  local free
  free=$(df --output=avail -B1G "$W" | tail -1 | tr -d ' ')
  [ "$free" -ge 25 ] || { log "only ${free} GB free; stopping the queue"; exit 1; }
}
stage() {  # stage <name> <pilot arguments...>; the word GPU_INDEX in them becomes the stage's GPU
  local name=$1 extra g attempt=0
  shift
  while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    attempt=$(( attempt + 1 ))
    pick_gpu
    extra=()
    if [ "$1" = train ]; then  # training takes another listed GPU if its own is taken once its data is ready
      for g in $GPUS; do [ "$g" = "$GPU" ] || extra+=(--train-gpu "$g"); done
    fi
    log "start $name on GPU $GPU"
    if NO_PROXY=127.0.0.1 $PY $P --work "$W" "${@//GPU_INDEX/$GPU}" "${extra[@]}" >> "$LOGS/$name.log" 2>&1; then
      log "done $name"
      return 0
    fi
    if tail -n 40 "$LOGS/$name.log" | grep -qE "already has a compute process|still have compute processes after"; then
      log "GPU $GPU was taken before $name locked it (try $attempt)"
      continue
    fi
    log "FAILED $name"
    return 1
  done
  log "FAILED $name: its GPU was taken $attempt times before it locked one, until the queue's deadline"
  return 1
}
evaluated() { [ -f "$W/evals/$1/pilot-$2/evaluation.json" ]; }
reported() { [ -f "$W/evals/$1/$2/evaluation.json" ]; }  # reported <label> <REPORT_DIR or transfer-heldout>
prune() {  # prune <start> <method>: with EXP1_PRUNE=1, a weights candidate's weights once nothing plays them
  [ "${EXP1_PRUNE:-0}" = 1 ] || return 0
  case " $HARNESS_METHODS " in *" $2 "*) return 0 ;; esac
  [ -n "$(field "$W/cells/$1/$2/cell.json" checkpoint)" ] || return 0
  if $PY $P --work "$W" prune --start "$1" --method "$2" >> "$LOGS/prune.log" 2>&1; then
    log "pruned $1-$2: $(tail -1 "$LOGS/prune.log")"
  else
    log "not pruned $1-$2: $(tail -1 "$LOGS/prune.log")"
  fi
}
HARNESS=()
CKPT=
HARNESS_METHODS="gepa meta_harness"
start_harness() { HARNESS=(); [ -d "$W/starts/$1/harness" ] && HARNESS=(--harness "$W/starts/$1/harness"); return 0; }
candidate() {  # candidate <start> <method>: sets CKPT and HARNESS to what the method's candidate plays, or fails
  local cell=$W/cells/$1/$2
  [ -f "$cell/cell.json" ] || return 1
  if [ -d "$cell/harness" ]; then  # a harness method's candidate: the start's weights under its own harness
    CKPT=$W/starts/$1/checkpoint
    HARNESS=(--harness "$cell/harness")
  else  # a weights method's candidate: its checkpoint under the start's harness
    CKPT=$(field "$cell/cell.json" checkpoint)
    start_harness "$1"
  fi
  [ -n "$CKPT" ]
}
harness_methods() {  # gate each imported harness cell that holds a candidate
  local s m
  for s in $STARTS; do
    for m in $HARNESS_METHODS; do
      [ -f "$W/cells/$s/$m/cell.json" ] || continue
      candidate "$s" "$m" || { log "$s-$m: $(field "$W/cells/$s/$m/cell.json" status) - no candidate to gate"; continue; }
      evaluated "$s-$m" val || stage "eval-$s-$m-val" evaluate --gpu GPU_INDEX --label "$s-$m" --checkpoint "$CKPT" --split val "${HARNESS[@]}"
      evaluated "$s-$m" val && gate "$s" "$s-$m"
    done
  done
}
gate() {  # gate <start> <candidate label>
  [ -f "$W/gates/$2.json" ] && return 0
  if $PY $P --work "$W" gate --start "$1" --candidate "$2" >> "$LOGS/gate-$2.log" 2>&1; then
    log "gate $2: $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['outcome'], '-', d['reason'], '-', d['candidate_wins'], 'vs', d['start_wins'])" "$W/gates/$2.json")"
  else
    log "FAILED gate $2"
  fi
}
listed() { case " $METHODS " in *" $1 "*) return 0 ;; esac; return 1; }
method() {  # method <name>: train, evaluate and gate it from every start, if EXP1_METHODS lists it
  local m=$1 s checkpoint
  listed "$m" || return 0
  for s in $STARTS; do
    if [ ! -f "$W/cells/$s/$m/cell.json" ]; then
      disk_ok
      stage "train-$s-$m" train --gpu GPU_INDEX --start "$s" --method "$m" || continue
    fi
    checkpoint=$(field "$W/cells/$s/$m/cell.json" checkpoint)
    [ -n "$checkpoint" ] || { log "$s-$m: $(field "$W/cells/$s/$m/cell.json" status) - no candidate to gate"; continue; }
    start_harness "$s"
    evaluated "$s-$m" val || stage "eval-$s-$m-val" evaluate --gpu GPU_INDEX --label "$s-$m" --checkpoint "$checkpoint" --split val "${HARNESS[@]}"
    evaluated "$s-$m" val && gate "$s" "$s-$m"
    [ -f "$W/gates/$s-$m.json" ] && [ "$(field "$W/gates/$s-$m.json" outcome)" != select ] && prune "$s" "$m"
  done
}
reports() {  # reports <method...>: reports of the candidates that passed, each after its start's; in a scored
  # group also on the transfer suite
  local m s verdict
  for m in "$@"; do
    listed "$m" || case " $HARNESS_METHODS " in *" $m "*) ;; *) continue ;; esac
    for s in $STARTS; do
      verdict=$W/gates/$s-$m.json
      [ -f "$verdict" ] && [ "$(field "$verdict" outcome)" = select ] || continue
      start_harness "$s"
      reported "$s" "$REPORT_DIR" || stage "eval-$s-report" evaluate --gpu GPU_INDEX --label "$s" --checkpoint "$W/starts/$s/checkpoint" "${REPORT[@]}" "${HARNESS[@]}"
      [ -z "$TRANSFER" ] || reported "$s" transfer-heldout || stage "eval-$s-transfer" evaluate --gpu GPU_INDEX --label "$s" --checkpoint "$W/starts/$s/checkpoint" --suite transfer --split heldout "${HARNESS[@]}"
      candidate "$s" "$m" || continue
      reported "$s-$m" "$REPORT_DIR" || stage "eval-$s-$m-report" evaluate --gpu GPU_INDEX --label "$s-$m" --checkpoint "$CKPT" "${REPORT[@]}" "${HARNESS[@]}"
      [ -z "$TRANSFER" ] || reported "$s-$m" transfer-heldout || stage "eval-$s-$m-transfer" evaluate --gpu GPU_INDEX --label "$s-$m" --checkpoint "$CKPT" --suite transfer --split heldout "${HARNESS[@]}"
      prune "$s" "$m"
    done
  done
}

log "queue start on GPUs $GPUS, methods $METHODS, deadline $(date -u -d "@$DEADLINE" +%FT%TZ)"
for s in $STARTS; do
  start_harness "$s"
  evaluated "$s" val || stage "eval-$s-val" evaluate --gpu GPU_INDEX --label "$s" --checkpoint "$W/starts/$s/checkpoint" --split val "${HARNESS[@]}"
done
harness_methods
method sft
method direction_edit
reports sft direction_edit $HARNESS_METHODS
method grpo
reports grpo
# A harness method's cell imported while the queue ran is gated and reported now.
harness_methods
reports $HARNESS_METHODS
$PY $P --work "$W" table > "$LOGS/table.log" 2>&1
log "queue finished"
