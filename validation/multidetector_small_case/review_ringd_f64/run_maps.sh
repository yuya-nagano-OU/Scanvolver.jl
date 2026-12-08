#!/bin/bash
# Claude (2026-12-08): second GPU queue of the b7c7091 review. Starts after run_review.sh has finished.
# Instantiates b7c7091's validation environment, then reruns Codex's five-ring Float32 case
# twice on GPU 1 (map_rerun.jl), with the same quiet-wait and overlap logging as run_review.sh.
set -u
R=/home/penzias/scanvolver_multidet_small_case_results_20261201/review_ringd_f64_20261208
JL="timeout 7200 /home/penzias/.juliaup/bin/julia --startup-file=no"
export OPENBLAS_NUM_THREADS=1
QUIET=60
others() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader
  pgrep -a julia | grep -v IJulia | awk "{print \$1}"
}
wait_quiet() {
  local since=$(date +%s)
  while true; do
    if [ -n "$(others)" ]; then since=$(date +%s); echo "$(date +%T) busy, waiting"; sleep 30; continue; fi
    [ $(( $(date +%s) - since )) -ge $QUIET ] && return
    sleep 10
  done
}
run() {  # NAME COMMAND...
  local name=$1 pid rc mine; shift
  wait_quiet
  echo "$(date +%T) START $name"
  "$@" > $R/logs/$name.log 2>&1 &
  pid=$!
  : > $R/logs/$name.others
  while kill -0 $pid 2>/dev/null; do
    mine=$(echo $pid; pgrep -P $pid; for c in $(pgrep -P $pid); do pgrep -P $c; for g in $(pgrep -P $c); do pgrep -P $g; done; done)
    others | grep -vxF "$mine" | sed "s/^/$(date +%T) /" >> $R/logs/$name.others
    sleep 5
  done
  wait $pid; rc=$?
  echo "$(date +%T) END $name rc=$rc others=$(sort -u -k2 $R/logs/$name.others | wc -l)"
}
until grep -q ALL_DONE $R/logs_run.log; do sleep 20; done
cd $R || exit 1
P=--project=src_new/validation/gpu_pointing_geometry
run instantiate_validation $JL $P -e 'using Pkg; Pkg.instantiate(); Pkg.status(["CUDA","Falcons","HDF5"])'
export CUDA_VISIBLE_DEVICES=1
run rerun_a $JL -t 4 $P scripts/map_rerun.jl rerun_a $R/maps $R/map_inputs $R/map_warm_inputs
run rerun_b $JL -t 4 $P scripts/map_rerun.jl rerun_b $R/maps $R/map_inputs $R/map_warm_inputs
unset CUDA_VISIBLE_DEVICES
(cd $R && sha256sum map_inputs/* map_warm_inputs/*) > $R/map_inputs_sha_after.txt
echo "$(date +%T) MAPS_DONE"
