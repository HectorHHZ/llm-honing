#!/usr/bin/env bash
# GEPA and Meta-Harness from one group's starts on the owner's machine (WSL), one run at a time on the laptop GPU.
# Usage: run-harness-methods.sh <work> <group> <start> [<start> ...]
#
# <work> is the owner's copy of one of the group's work directories, such as ~/exp1-scored/warmup. Setting it up
# writes the group's plan and suites (pilot.py plan and suites; compare their sha256 with the server's) and links
# each start from its trained-nanojev manifest under EXP1_LOCAL_STARTS (default ~/exp1-pilot-local/starts).
# A run's config is the committed one with its suite pointed at <work>/suites: GEPA (configs/gepa.json, or
# gepa-harness.json for a start with its own harness) develops on the development suite and Meta-Harness
# (configs/meta-harness.json) on the meta-harness suite. A start with its own harness starts both methods from it.
# Each run writes <work>/runs/<start>/<method>, and a run whose summary.json is there is skipped. To stop between
# runs, create EXP1_STOP_FILE (default ~/exp1-scored/stop): the run in progress finishes, no other starts, and
# the script exits 3. Copy the runs
# to the server and import them there with pilot.py import-harness.
set -uo pipefail
source /etc/profile.d/honing.sh
[ -f "$HOME/.profile" ] && . "$HOME/.profile"
cd "$(dirname "$0")/../../../.."
W=$1
GROUP=$2
shift 2
LOCAL=${EXP1_LOCAL_STARTS:-$HOME/exp1-pilot-local/starts}
P=integrations/griddly/exp1/v0/pilot.py
C=integrations/griddly/exp1/v0/configs
export HONING_NANOJEV_SOURCE=$NANOJEV_SOURCE_DIR HONING_NANOJEV_GPUS=0
export GRIDDLY_PYTHON=${GRIDDLY_PYTHON:-/opt/honing/venvs/griddly-pr-candidate-e99ea357/bin/python}
# GEPA reflects through the Windows Claude CLI, Meta-Harness proposes through the CLI inside WSL.
export HONING_CLAUDE_CLI=${HONING_CLAUDE_CLI:-/mnt/d/Tools/ClaudeCLI/npm/node_modules/@anthropic-ai/claude-code/bin/claude.exe}
export HONING_CLAUDE_CONFIG_DIR=${HONING_CLAUDE_CONFIG_DIR:-'D:\Tools\ClaudeCLI\data'}
# The Windows CLI keeps its temporary files on D:, not in the user's C: temp. Linux programs use TMPDIR.
mkdir -p /mnt/d/Tools/ClaudeCLI/temp/exp1
export TEMP=/mnt/d/Tools/ClaudeCLI/temp/exp1 TMP=/mnt/d/Tools/ClaudeCLI/temp/exp1
export WSLENV=${WSLENV:+$WSLENV:}TEMP/p:TMP/p
command -v claude > /dev/null || { echo "claude is not on PATH"; exit 1; }
STATUS=$W/harness-methods.status
mkdir -p "$W/logs" "$W/configs"
log() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; }

$NANOJEV_PYTHON $P --work "$W" plan --group "$GROUP" > /dev/null || exit 1
$NANOJEV_PYTHON $P --work "$W" suites >> "$W/logs/setup.log" || exit 1
links=()
for s in "$@"; do
  from=$s
  case $s in harness | gem-hidden) from=clean ;; esac
  links+=(--start "$s=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['linkedFrom'])" "$LOCAL/$from/checkpoint.json")")
done
$NANOJEV_PYTHON $P --work "$W" starts "${links[@]}" >> "$W/logs/setup.log" || exit 1

config() {  # config <template> <suite> <out>: the template with its suite in <work>/suites
  python3 - "$1" "$2" "$3" "$W/suites" << 'EOF'
import json, sys
template, suite, out, suites = sys.argv[1:]
text = open(template, encoding="utf-8").read()
old = f"integrations/griddly/exp1/v0/tasks/{suite}.jsonl"
if old not in text:
    sys.exit(f"{template} does not read {old}")
config = json.loads(text.replace(old, f"{suites}/{suite}.jsonl"))
json.dump(config, open(out, "w", encoding="utf-8"), indent=2)
EOF
}
for s in "$@"; do
  own=
  [ -d "$W/starts/$s/harness" ] && own=$W/starts/$s/harness
  export EXP1_START_CHECKPOINT=$W/starts/$s/checkpoint EXP1_START_HARNESS=$own
  for m in gepa meta_harness; do
    run=$W/runs/$s/$m
    [ -f "$run/summary.json" ] && continue
    if [ -e "${EXP1_STOP_FILE:-$HOME/exp1-scored/stop}" ]; then log "stopped before $s-$m"; exit 3; fi
    case $m in
      gepa) template=$C/gepa.json; [ -n "$own" ] && template=$C/gepa-harness.json; suite=development ;;
      meta_harness) template=$C/meta-harness.json; suite=meta-harness ;;
    esac
    config "$template" "$suite" "$W/configs/$s-$m.json" || { log "FAILED config $s-$m"; exit 1; }
    [ ! -e "$run" ] || mv "$run" "$run.failed-$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$(dirname "$run")"
    log "start $s-$m"
    $NANOJEV_PYTHON scripts/e2e/honing_pipeline.py --config "$W/configs/$s-$m.json" --work-dir "$run" \
      > "$W/logs/$s-$m.log" 2>&1
    code=$?
    if [ -f "$run/summary.json" ]; then log "done $s-$m (exit $code)"; else log "FAILED $s-$m (exit $code)"; fi
  done
done
log "all done"
