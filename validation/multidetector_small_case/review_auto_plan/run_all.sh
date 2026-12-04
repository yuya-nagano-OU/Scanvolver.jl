#!/bin/bash
# Claude (2026-12-04): GPU checks of Codex's automatic planner (379a688) on GPU 1.
# Each job starts only when no process is using either GPU (other sessions run there).
set -u
O=/home/penzias/scanvolver_multidet_small_case_results_20261201/review_auto_plan_20261204
W=/home/penzias/scanvolver_auto_pointing_plan_20261203
J="/home/penzias/.juliaup/bin/julia -t 4 --startup-file=no --project=$W/validation/gpu_pointing_geometry"
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1
wait_gpus() {
  while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
    echo "$(date +%T) GPU busy, waiting"; sleep 60
  done
}
run() { local label=$1; shift; wait_gpus; echo "$(date +%T) START $label"; "$@" > $O/logs/$label.log 2>&1; local rc=$?; echo "$(date +%T) END $label rc=$rc"; return $rc; }
cd $O
# The first attempt (large_no_budget/) ran the block but failed writing record.toml (a Symbol).
run large_no_budget_v2 $J scripts/plan_then_run_no_budget.jl $O/large_inputs $O/large_no_budget_v2
for n in 512 2048; do
  for v in default study auto; do
    run d${n}_$v $J scripts/auto_vs_default.jl $O/small_inputs/config.toml $O/small_inputs $O/d$n $n $v || exit 1
  done
done
echo "$(date +%T) ALL_DONE"
