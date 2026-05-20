#!/bin/bash
set -u

# Multi-seed robustness runs for narrow-margin and 720-step claims.
# The script reuses the verified commands in scripts/*.sh, changes only
# --seed, --model_id, and --result_path, and asserts the strict protocol:
# --model PACR, --seq_len 96, and --patience 5.

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RESULT_PATH="${RESULT_PATH:-result.txt}"
ROBUSTNESS_LOG_DIR="${ROBUSTNESS_LOG_DIR:-logs/robustness}"
PYTHON_BIN="${PYTHON_BIN:-/home/cuc/miniconda3/envs/mamba128/bin/python}"
mkdir -p "$ROBUSTNESS_LOG_DIR"

if [ -n "${SEEDS:-}" ]; then
    read -r -a SEED_LIST <<< "$SEEDS"
else
    SEED_LIST=(2024 2025 2026 2027 2028)
fi

CASES=(
    "scripts/electricity.sh|ECL_96|ECL_96"
    "scripts/electricity.sh|ECL_192|ECL_192"
    "scripts/electricity.sh|ECL_336|ECL_336"
    "scripts/electricity.sh|ECL_720|ECL_720"
    "scripts/weather.sh|Weather_336|Weather_336"
    "scripts/weather.sh|Weather_192|Weather_192"
    "scripts/weather.sh|Weather_96|Weather_96"
    "scripts/weather.sh|Weather_720|Weather_720"
    "scripts/etth1.sh|ETTh1_96|ETTh1_96"
    "scripts/etth1.sh|ETTh1_192|ETTh1_192"
    "scripts/etth1.sh|ETTh1_336|ETTh1_336"
    "scripts/etth1.sh|ETTh1_720|ETTh1_720"
    "scripts/etth2.sh|ETTh2_96|ETTh2_96"
    "scripts/etth2.sh|ETTh2_192|ETTh2_192"
    "scripts/etth2.sh|ETTh2_336|ETTh2_336"
    "scripts/etth2.sh|ETTh2_720|ETTh2_720"
    "scripts/ettm1.sh|ETTm1_96|ETTm1_96"
    "scripts/ettm1.sh|ETTm1_192|ETTm1_192"
    "scripts/ettm1.sh|ETTm1_336|ETTm1_336"
    "scripts/ettm1.sh|ETTm1_720|ETTm1_720"
    "scripts/ettm2.sh|ETTm2_96|ETTm2_96"
    "scripts/ettm2.sh|ETTm2_192|ETTm2_192"
    "scripts/ettm2.sh|ETTm2_336|ETTm2_336"
    "scripts/ettm2.sh|ETTm2_720|ETTm2_720"
    "scripts/traffic.sh|Traffic_96|Traffic_96"
    "scripts/traffic.sh|Traffic_192|Traffic_192"
    "scripts/traffic.sh|Traffic_336|Traffic_336"
    "scripts/traffic.sh|Traffic_720|Traffic_720"
    "scripts/solar.sh|Solar_96|Solar_96"
    "scripts/solar.sh|Solar_192|Solar_192"
    "scripts/solar.sh|Solar_336|Solar_336"
    "scripts/solar.sh|Solar_720|Solar_720"
)

if [ -n "${CASES_ONLY:-}" ]; then
    FILTERED_CASES=()
    for case_spec in "${CASES[@]}"; do
        IFS="|" read -r _script_path _base_model_id _case_name <<< "$case_spec"
        for wanted in $CASES_ONLY; do
            if [ "$_case_name" = "$wanted" ]; then
                FILTERED_CASES+=("$case_spec")
                break
            fi
        done
    done
    CASES=("${FILTERED_CASES[@]}")
fi

is_success_recorded() {
    local run_id="$1"
    python - "$RESULT_PATH" "$run_id" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
run_id = sys.argv[2]
if not path.exists():
    raise SystemExit(1)

lines = path.read_text(errors="ignore").splitlines()
found = False
block = []
for line in lines + [""]:
    if line == run_id or line.startswith(run_id + "_"):
        if block and block[0] == run_id:
            status_failed = any(x.strip() == "status:failed" for x in block)
            has_metric = any(x.startswith("mse:") or x.startswith("mae:") for x in block)
            if has_metric and not status_failed:
                found = True
                break
        block = [line]
        continue
    if block:
        if line and not line.startswith("==="):
            block.append(line)
        else:
            status_failed = any(x.strip() == "status:failed" for x in block)
            has_metric = any(x.startswith("mse:") or x.startswith("mae:") for x in block)
            if has_metric and not status_failed:
                found = True
                break
            block = []

raise SystemExit(0 if found else 1)
PY
}

build_cmd() {
    local script_path="$1"
    local base_model_id="$2"
    local case_name="$3"
    local seed="$4"
    local python_bin="$5"
    "$PYTHON_BIN" - "$script_path" "$base_model_id" "$case_name" "$seed" "$RESULT_PATH" "$python_bin" <<'PY'
import shlex
import sys
from pathlib import Path

script_path, base_model_id, case_name, seed, result_path, python_bin = sys.argv[1:]
text = Path(script_path).read_text()

commands = []
current = []
for raw in text.splitlines():
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    if current:
        current.append(line.rstrip("\\").strip())
        if not line.endswith("\\"):
            commands.append(" ".join(current))
            current = []
    elif line.startswith("python ") or line.startswith("python3 "):
        current.append(line.rstrip("\\").strip())
        if not line.endswith("\\"):
            commands.append(" ".join(current))
            current = []

matches = [cmd for cmd in commands if f"--model_id {base_model_id}" in cmd]
if len(matches) != 1:
    raise SystemExit(f"expected one command for {base_model_id} in {script_path}, found {len(matches)}")

tokens = shlex.split(matches[0])
if tokens and tokens[0] in {"python", "python3"}:
    tokens[0] = python_bin

def set_arg(flag, value):
    if flag in tokens:
        idx = tokens.index(flag)
        if idx + 1 >= len(tokens):
            raise SystemExit(f"{flag} has no value")
        tokens[idx + 1] = value
    else:
        tokens.extend([flag, value])

def get_arg(flag):
    if flag not in tokens:
        return None
    idx = tokens.index(flag)
    return tokens[idx + 1] if idx + 1 < len(tokens) else None

set_arg("--model_id", f"robust_{case_name}_s{seed}")
set_arg("--seed", str(seed))
set_arg("--result_path", result_path)

checks = {
    "--model": "PACR",
    "--seq_len": "96",
    "--patience": "5",
}
for flag, expected in checks.items():
    actual = get_arg(flag)
    if actual != expected:
        raise SystemExit(f"{case_name}: expected {flag} {expected}, found {actual}")

print(shlex.join(tokens))
PY
}

for case_spec in "${CASES[@]}"; do
    IFS="|" read -r script_path base_model_id case_name <<< "$case_spec"
    for seed in "${SEED_LIST[@]}"; do
        run_id="robust_${case_name}_s${seed}"
        if is_success_recorded "$run_id"; then
            echo "[$(date '+%F %T')] ${case_name} seed=${seed} already recorded; skipping"
            continue
        fi
        cmd="$(build_cmd "$script_path" "$base_model_id" "$case_name" "$seed" "$PYTHON_BIN")"
        log_path="${ROBUSTNESS_LOG_DIR}/${case_name}_s${seed}.log"
        echo "[$(date '+%F %T')] ${case_name} seed=${seed}" | tee "$log_path"
        echo "$cmd" | tee -a "$log_path"
        set +e
        eval "$cmd" 2>&1 | tee -a "$log_path"
        status=${PIPESTATUS[0]}
        set -u
        if [ "$status" -ne 0 ]; then
            {
                echo
                echo "${case_name}_s${seed}"
                echo "pred_len:unknown"
                echo "command:$cmd"
                echo "status:failed"
                echo "log:$log_path"
            } >> "$RESULT_PATH"
        fi
    done
done
