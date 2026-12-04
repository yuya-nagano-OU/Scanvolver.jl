#!/bin/bash
# Claude (2026-12-04): the planner comparison again, waiting until other GPU work has finished.
#
# The first queue (run_all.sh) waited only until no process held a GPU. Another session runs its
# jobs back to back, so that check passed in the seconds between two of its jobs, and its next job
# then started during our run. This queue waits until no GPU compute process and no Julia process
# (the idle IJulia kernel aside) has been seen for QUIET consecutive seconds. During each run it
# samples those processes every 5 s; a run during which any process other than its own was seen
# is moved to overlapped/ and repeated (at most 3 attempts).
set -u
O=/home/penzias/scanvolver_multidet_small_case_results_20261201/review_auto_plan_20261204
J="/home/penzias/.juliaup/bin/julia -t 4 --startup-file=no --project=/home/penzias/scanvolver_auto_pointing_plan_20261203/validation/gpu_pointing_geometry"
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1
QUIET=600
cd $O && mkdir -p logs overlapped
others() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader
  pgrep -a julia | grep -v IJulia | awk '{print $1}'
}
wait_quiet() {
  local since=$(date +%s)
  while true; do
    if [ -n "$(others)" ]; then since=$(date +%s); echo "$(date +%T) busy, waiting"; sleep 60; continue; fi
    [ $(( $(date +%s) - since )) -ge $QUIET ] && return
    sleep 30
  done
}
run() {  # COUNT VARIANT
  local n=$1 v=$2 name=d$1_$2 attempt pid rc mine
  for attempt in 1 2 3; do
    wait_quiet
    echo "$(date +%T) START $name attempt $attempt"
    $J scripts/auto_vs_default.jl $O/small_inputs/config.toml $O/small_inputs $O/d$n $n $v > logs/$name.log 2>&1 &
    pid=$!
    : > logs/$name.others
    while kill -0 $pid 2>/dev/null; do
      mine=$(echo $pid; pgrep -P $pid)
      others | grep -vxF "$mine" | sed "s/^/$(date +%T) /" >> logs/$name.others
      sleep 5
    done
    wait $pid; rc=$?
    if [ $rc -ne 0 ]; then echo "$(date +%T) END $name rc=$rc"; return 1; fi
    if [ ! -s logs/$name.others ]; then echo "$(date +%T) END $name rc=0"; return 0; fi
    echo "$(date +%T) OVERLAP $name attempt $attempt: $(sort -u -k2 logs/$name.others | awk '{print $2}' | tr '\n' ' ')"
    mkdir -p overlapped/$name.$attempt
    mv d$n/$v d$n/${v}_warmup logs/$name.log logs/$name.others overlapped/$name.$attempt/
  done
  echo "$(date +%T) END $name rc=9 (overlapped 3 times)"; return 1
}
for n in 512 2048; do for v in default study auto; do run $n $v || exit 1; done; done
echo ALL_DONE
