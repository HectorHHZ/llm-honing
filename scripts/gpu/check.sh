#!/usr/bin/env bash
# The GPU check every pull request needs before it merges, from the repository root:
#   check.sh <out-dir> <gpu> <gpu> <gpu> <gpu> <gpu> <gpu>
# with six free GPUs of one machine, by nvidia-smi index, after sourcing the env.sh scripts/gpu/setup.sh wrote.
#
# Two lanes run at once on three GPUs each, in about 16 minutes:
# 1. nanojev-strict: scripts/gpu/nanojev_strict.py on the pinned NanoJev (serving, replay, a second GPU, raw
#    states, sft and the direction edit, each against a fixed rule).
# 2. gpu-tests: every test marked gpu. The step fails when none ran or one was skipped, since a skip here means
#    the machine is missing something. Then tank-direction-edit: configs/e2e/tank_direction_edit.json on a real
#    NanoJev, and its train move must publish. Then sglang-runners: the runner checks of the tank and workspace
#    runners with Qwen3-0.6B served by SGLang.
#
# With FULL=1, the nightly check of main, it then runs on the first four GPUs:
# 3. tank-faults: the #171 fault library on NanoJev, gated (configs/e2e/tank_faults_nanojev.json).
# 4. tank-corrected: the #177 weights fixes and the #170 restored field on that library
#    (scripts/e2e/tank_corrected.py).
#
# Writes <out-dir>/summary.md (a table, then the gate's line) and each step's log, and exits 1 if a step failed.
set -uo pipefail
out=$(mkdir -p "$1" && cd "$1" && pwd)
gpus=("$2" "$3" "$4" "$5" "$6" "$7")
rm -f "$out/failed"
printf '| Step | Result | Time |\n| --- | --- | --- |\n' > "$out/summary.md"

step() {
  local name=$1 start=$SECONDS result=pass
  shift
  "$@" > "$out/$name.log" 2>&1 || { result=fail; echo "$name" >> "$out/failed"; }
  printf '| %s | %s | %d min |\n' "$name" "$result" $(((SECONDS - start + 30) / 60)) >> "$out/summary.md"
}

gpu_tests() {
  # Only the files with a gpu test: other files skip themselves at import when an optional extra is missing.
  mapfile -t files < <(grep -rl --include="*.py" "mark.gpu" tests)
  NANOJEV_SOURCE_DIR=$HONING_NANOJEV_SOURCE NANOJEV_GPU=${gpus[3]} python -m pytest -m gpu -p no:cacheprovider \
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

nanojev_strict() {
  python scripts/gpu/nanojev_strict.py --work-dir "$out/strict" --gpus "${gpus[0]},${gpus[1]},${gpus[2]}"
}

tank_direction_edit() {
  HONING_NANOJEV_GPUS=${gpus[3]},${gpus[4]} HONING_NANOJEV_EDIT_GPU=${gpus[5]} \
    python scripts/e2e/tank_campaign.py --config configs/e2e/tank_direction_edit.json --work-dir "$out/tank" &&
    python scripts/e2e/check_campaign.py "$out/tank" --expect train=published
}

sglang_runners() {
  local config
  for config in tank_runner_check_sglang workspace_runner_check_sglang; do
    HONING_SGLANG_GPUS=${gpus[3]} python scripts/e2e/check_runner.py --config "configs/e2e/$config.json" \
      --work-dir "$out/$config" || return 1
  done
}

nanojev_env() {
  HONING_NANOJEV_GPUS=${gpus[0]},${gpus[1]} HONING_NANOJEV_TRAIN_GPU=${gpus[2]} HONING_NANOJEV_EDIT_GPU=${gpus[3]} "$@"
}

step nanojev-strict nanojev_strict &
{ step gpu-tests gpu_tests; step tank-direction-edit tank_direction_edit; step sglang-runners sglang_runners; } &
wait
if [ "${FULL:-0}" = 1 ]; then
  step tank-faults nanojev_env python scripts/e2e/tank_faults.py --config configs/e2e/tank_faults_nanojev.json \
    --work-dir "$out/faults"
  step tank-corrected nanojev_env python scripts/e2e/tank_corrected.py --config configs/e2e/tank_faults_nanojev.json \
    --work-dir "$out/corrected"
fi
grep -h "^train:" "$out/tank-direction-edit.log" | head -1 | sed 's/^/\n/' >> "$out/summary.md"
[ ! -f "$out/failed" ]
