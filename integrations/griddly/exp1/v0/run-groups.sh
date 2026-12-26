#!/usr/bin/env bash
# The scored run on the server: each listed work directory in turn, set up and then run by run-pilot.sh.
# Usage: run-groups.sh "<gpu-index> [<gpu-index> ...]" <root> <directory> [<directory> ...]
#
# A directory is named for its group and starts:
#   warmup       the warm-up group's clean, weights-early and weights-untrained starts
#   warmup-gem   the warm-up group's gem-hidden start, whose teacher data is played under its own harness
#   g<k>         scored group k's clean, weights-early and weights-untrained starts
#   g<k>-harness scored group k's harness start
# Setting one up writes its plan (pilot.py plan), its suites, its starts and its teacher data, which need no GPU;
# a step already done is checked or skipped. Then run-pilot.sh runs its GPU stages with EXP1_PRUNE=1, and every
# queue shares one busy-hours clock, <root>/busy-since. The driver stops at the first queue that fails.
# EXP1_PILOT names the pilot's work directory, whose starts say where each checkpoint is.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
GPUS=$1
ROOT=$(realpath "$2")
shift 2
PY=${EXP1_PYTHON:-$PWD/integrations/ra2/.cache/nanojev-env/bin/python}
P=integrations/griddly/exp1/v0/pilot.py
PILOT=${EXP1_PILOT:-$HOME/cwx/exp1/pilot}
LOG=$ROOT/groups.log
mkdir -p "$ROOT"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
# The busy-hours clock restarts when the last queue ended at least a break (EXP1_BREAK_HOURS, default 8) ago.
if [ -f "$ROOT/busy-last" ] && [ $(( $(date +%s) - $(cat "$ROOT/busy-last") )) -ge $(( ${EXP1_BREAK_HOURS:-8} * 3600 )) ]; then
  rm -f "$ROOT/busy-since"
fi
source_of() {  # the trained-nanojev manifest a start's checkpoint comes from, as the pilot linked it
  local from=$1
  case $1 in harness | gem-hidden) from=clean ;; esac
  python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['linkedFrom'])" "$PILOT/starts/$from/checkpoint.json"
}
setup() {  # setup <work> <group> <own-harness start or ""> <start...>
  local w=$1 group=$2 own=$3 s links=()
  shift 3
  mkdir -p "$w/logs"
  $PY $P --work "$w" plan --group "$group" >> "$w/logs/setup.log" 2>&1 || return 1
  $PY $P --work "$w" suites >> "$w/logs/setup.log" 2>&1 || return 1
  for s in "$@"; do links+=(--start "$s=$(source_of "$s")"); done
  $PY $P --work "$w" starts "${links[@]}" >> "$w/logs/setup.log" 2>&1 || return 1
  local by=()
  [ -z "$own" ] || by=(--start "$own")
  if [ ! -f "$w/teacher/teacher.json" ]; then
    nice -n 10 $PY $P --work "$w" teacher "${by[@]}" --concurrency 8 >> "$w/logs/teacher.log" 2>&1 || return 1
  fi
  if [ ! -f "$w/noisy-teacher/noisy-teacher.json" ]; then
    nice -n 10 $PY $P --work "$w" noisy-teacher "${by[@]}" --concurrency 8 >> "$w/logs/noisy-teacher.log" 2>&1 || return 1
  fi
}
for name in "$@"; do
  w=$ROOT/$name
  case $name in
    warmup) group=warmup own= starts="clean weights-early weights-untrained" ;;
    warmup-gem) group=warmup own=gem-hidden starts=gem-hidden ;;
    g*-harness) group=${name#g}; group=${group%-harness} own=harness starts=harness ;;
    g*) group=${name#g} own= starts="clean weights-early weights-untrained" ;;
    *) log "unknown directory $name; stopping"; exit 1 ;;
  esac
  log "set up $name (group $group, starts $starts)"
  # shellcheck disable=SC2086
  setup "$w" "$group" "$own" $starts || { log "FAILED to set up $name; see $w/logs; stopping"; exit 1; }
  log "run $name"
  if EXP1_STARTS=$starts EXP1_PRUNE=1 EXP1_BUSY_FILE=$ROOT/busy-since EXP1_QUEUE_HOURS=${EXP1_QUEUE_HOURS:-168} \
    bash integrations/griddly/exp1/v0/run-pilot.sh "$GPUS" "$w" >> "$w/queue.out" 2>&1; then
    date +%s > "$ROOT/busy-last"
    log "done $name: $(grep -c "FAILED" "$w/status.log") stages FAILED; see $w/status.log"
  else
    date +%s > "$ROOT/busy-last"
    log "FAILED $name: $(tail -1 "$w/status.log"); stopping"
    exit 1
  fi
done
log "all listed directories done"
