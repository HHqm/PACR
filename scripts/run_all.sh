#!/bin/bash
# Run PACR on all 8 datasets x 4 pred_lens.
# run.py appends every experiment record to result.txt.
set -e
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RESULT_PATH="${RESULT_PATH:-result.txt}"
RUN_LOG="${RUN_LOG:-benchmark_runs/run_all_stdout.log}"
mkdir -p "$(dirname "$RUN_LOG")"

echo "====== PACR Full Benchmark $(date) ======" >> "$RESULT_PATH"

datasets=(etth1 etth2 ettm1 ettm2 weather electricity traffic solar)

for ds in "${datasets[@]}"; do
    echo "==== Running $ds $(date '+%H:%M:%S') ====" | tee -a "$RUN_LOG"
    RESULT_PATH="$RESULT_PATH" bash "scripts/${ds}.sh" 2>&1 | tee -a "$RUN_LOG"
    echo "" >> "$RUN_LOG"
done

echo "====== Finished $(date) ======" >> "$RESULT_PATH"
echo "Experiment records saved to $RESULT_PATH"
echo "Console log saved to $RUN_LOG"
