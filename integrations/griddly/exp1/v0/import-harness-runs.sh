#!/usr/bin/env bash
# Import one work directory's GEPA and Meta-Harness runs, made on the owner's machine by run-harness-methods.sh,
# as cells on the server. Reads a tar of the directory's runs/ on stdin.
# Usage: ... | import-harness-runs.sh <root> <directory>
#
# The runs are kept under <root>/laptop-runs/<directory>. A directory the drivers have not reached yet is set up
# first (plan, suites and starts only; run-groups.sh adds the teacher data). Each finished run, one with
# summary.json, becomes the cell of its start and method, with every stopped attempt beside it
# (<method>.failed-<time>, one with a commit record) as an earlier run, so the cell keeps their cost too. A cell
# already imported is left alone. The queue gates and reports a candidate the next time it reaches the directory,
# or at its end if it is running it now.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
ROOT=$(realpath "$1")
NAME=$2
PY=${EXP1_PYTHON:-$PWD/integrations/ra2/.cache/nanojev-env/bin/python}
P=integrations/griddly/exp1/v0/pilot.py
PILOT=${EXP1_PILOT:-$HOME/cwx/exp1/pilot}
W=$ROOT/$NAME
L=$ROOT/laptop-runs/$NAME
mkdir -p "$L"
tar -xf - -C "$L" || exit 1
case $NAME in
  warmup) group=warmup starts="clean weights-early weights-untrained" ;;
  warmup-gem) group=warmup starts=gem-hidden ;;
  g*-harness) group=${NAME#g}; group=${group%-harness} starts=harness ;;
  g*) group=${NAME#g} starts="clean weights-early weights-untrained" ;;
  *) echo "unknown directory $NAME"; exit 1 ;;
esac
links=()
for s in $starts; do
  from=$s
  case $s in harness | gem-hidden) from=clean ;; esac
  links+=(--start "$s=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['linkedFrom'])" "$PILOT/starts/$from/checkpoint.json")")
done
mkdir -p "$W/logs"
$PY $P --work "$W" plan --group "$group" > /dev/null || exit 1
$PY $P --work "$W" suites > /dev/null || exit 1
$PY $P --work "$W" starts "${links[@]}" > /dev/null || exit 1
for s in $starts; do
  for m in gepa meta_harness; do
    run=$L/runs/$s/$m
    [ -f "$run/summary.json" ] || { echo "$NAME $s-$m: no finished run"; continue; }
    [ -f "$W/cells/$s/$m/cell.json" ] && { echo "$NAME $s-$m: already imported"; continue; }
    earlier=()
    for e in "$L/runs/$s/$m".failed-*; do
      [ -f "$e/releases/commits.jsonl" ] && earlier+=(--earlier-run "$e")
    done
    $PY $P --work "$W" import-harness --start "$s" --method "$m" --run "$run" "${earlier[@]}" 2>&1 | tail -1
  done
done
