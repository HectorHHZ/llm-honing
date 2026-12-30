#!/usr/bin/env bash
# The GPU check every pull request needs before it merges, from the repository root:
#   check.sh <out-dir> <gpu> <gpu> <gpu> [<gpu>]
# with three or four free GPUs of one machine, by nvidia-smi index, after sourcing the env.sh scripts/gpu/setup.sh
# wrote. More GPUs than four are left alone.
#
# 0. gpu-health: scripts/gpu/health.py probes the GPUs: NVLinks and the errors they take under load, ECC, remapped
#    rows, slowdowns, copy bandwidth. A bad GPU stops the check with exit 3, so the runner moves it to other GPUs
#    instead of failing the pull request. When the probe cannot be built (no nvcc), the check goes on.
# 1. gpu-tests: every test marked gpu, on the fourth GPU, or on the first once step 2 is done when there are three.
#    The step fails when none ran or one was skipped, since a skip here means the machine is missing something.
# 2. tank-direction-edit: configs/e2e/tank_direction_edit.json on a real NanoJev (the first two GPUs serve, the third
#    makes the edit), and its train move must publish.
# 3. sglang-runners: after the gpu tests, on their GPU, the runner checks of the tank and workspace runners with
#    Qwen3-0.6B served by SGLang.
# With a fourth GPU, steps 1 and 3 run beside step 2.
#
# With FULL=1, the nightly check of main, it then runs on the first four GPUs:
# 4. nanojev-strict: scripts/gpu/nanojev_strict.py on the pinned NanoJev (serving, replay, a second GPU, raw
#    states, sft and the direction edit, each against a fixed rule), on the first three GPUs.
# 5. tank-faults: the #171 fault library on NanoJev, gated (configs/e2e/tank_faults_nanojev.json).
# 6. tank-corrected: the #177 weights fixes and the #170 restored field on that library
#    (scripts/e2e/tank_corrected.py).
# Writes <out-dir>/summary.md (a table, then the gate's line) and each step's log, and exits 1 if a step failed, 3 if a
# GPU was bad.
set -uo pipefail
if [ $# -lt 4 ]; then
  echo "usage: check.sh <out-dir> <gpu> <gpu> <gpu> [<gpu>]" >&2
  exit 2
fi
out=$(mkdir -p "$1" && cd "$1" && pwd)
shift
gpus=("${@:1:4}")
test_gpu=${gpus[3]:-${gpus[0]}}
printf '| Step | Result | Time |\n| --- | --- | --- |\n' > "$out/summary.md"

step() {
  # Runs one step into <name>.log and writes its table row to <name>.row; returns 1 when the step failed.
  local name=$1 start=$SECONDS result=pass
  shift
  "$@" > "$out/$name.log" 2>&1 || result=fail
  printf '| %s | %s | %d min |\n' "$name" "$result" $(((SECONDS - start + 30) / 60)) > "$out/$name.row"
  [ "$result" = pass ]
}

gpu_tests() {
  # Only the files with a gpu test: other files skip themselves at import when an optional extra is missing.
  local files=() file
  while IFS= read -r file; do files+=("$file"); done < <(grep -rl --include="*.py" "mark.gpu" tests)
  HONING_CHECK_GPUS=$test_gpu NANOJEV_SOURCE_DIR=$HONING_NANOJEV_SOURCE NANOJEV_GPU=$test_gpu \
    python -m pytest -m gpu -p no:cacheprovider \
    -rs --junitxml="$out/gpu-tests.xml" "${files[@]}" || return 1
  python - "$out/gpu-tests.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

suite = ET.parse(sys.argv[1]).getroot().find("testsuite")
ran, skipped = int(suite.get("tests")), int(suite.get("skipped"))
print(f"{ran} gpu tests, {skipped} skipped")
sys.exit(ran == 0 or skipped > 0)
PY
}

tank_direction_edit() {
  HONING_NANOJEV_GPUS=${gpus[0]},${gpus[1]} HONING_NANOJEV_EDIT_GPU=${gpus[2]} \
    python scripts/e2e/tank_campaign.py --config configs/e2e/tank_direction_edit.json --work-dir "$out/tank" &&
    python scripts/e2e/check_campaign.py "$out/tank" --expect train=published
}

sglang_runners() {
  local config
  for config in tank_runner_check_sglang workspace_runner_check_sglang; do
    HONING_SGLANG_GPUS=$test_gpu python scripts/e2e/check_runner.py --config "configs/e2e/$config.json" \
      --work-dir "$out/$config" || return 1
  done
}

nanojev_strict() {
  python scripts/gpu/nanojev_strict.py --work-dir "$out/strict" --gpus "${gpus[0]},${gpus[1]},${gpus[2]}"
}

nanojev_env() {
  HONING_NANOJEV_GPUS=${gpus[0]},${gpus[1]} HONING_NANOJEV_TRAIN_GPU=${gpus[2]} HONING_NANOJEV_EDIT_GPU=$test_gpu "$@"
}

test_lane() {
  step gpu-tests gpu_tests && step sglang-runners sglang_runners
}

start=$SECONDS
python scripts/gpu/health.py "$out/health" "${gpus[@]}" > "$out/gpu-health.log" 2>&1
health=$?
case $health in 0) result=pass ;; 3) result=bad ;; *) result=skipped ;; esac
printf '| gpu-health | %s | %d min |\n' "$result" $(((SECONDS - start + 30) / 60)) >> "$out/summary.md"
if [ $health -eq 3 ]; then
  grep -hE " bad: |^probe failed" "$out/gpu-health.log" | sed 's/^/\n/' >> "$out/summary.md"
  exit 3
fi

if [ ${#gpus[@]} -eq 4 ]; then
  test_lane &
  tests=$!
  step tank-direction-edit tank_direction_edit
  tank=$?
  wait $tests
  tests=$?
else
  test_lane
  tests=$?
  step tank-direction-edit tank_direction_edit
  tank=$?
fi
full=0
if [ "${FULL:-0}" = 1 ]; then
  step nanojev-strict nanojev_strict || full=1
  step tank-faults nanojev_env python scripts/e2e/tank_faults.py --config configs/e2e/tank_faults_nanojev.json \
    --work-dir "$out/faults" || full=1
  step tank-corrected nanojev_env python scripts/e2e/tank_corrected.py --config configs/e2e/tank_faults_nanojev.json \
    --work-dir "$out/corrected" || full=1
fi
for name in gpu-tests sglang-runners tank-direction-edit nanojev-strict tank-faults tank-corrected; do
  [ -f "$out/$name.row" ] && cat "$out/$name.row" >> "$out/summary.md"
done
grep -h "^train:" "$out/tank-direction-edit.log" | head -1 | sed 's/^/\n/' >> "$out/summary.md"
[ $tests -eq 0 ] && [ $tank -eq 0 ] && [ $full -eq 0 ]
