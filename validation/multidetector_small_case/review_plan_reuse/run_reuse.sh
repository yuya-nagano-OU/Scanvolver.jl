#!/bin/bash
# Claude (2026-12-04): queue for the DevicePlan reuse check (reuse_check.jl), waiting for other GPU work.
#
# Waits until no GPU compute process and no Julia process (the idle IJulia kernel aside) has been
# seen for QUIET_FIRST seconds before the first run and QUIET_NEXT seconds before each later one.
# During each run, those processes are sampled every 5 s; a run during which any process other
# than its own was seen is moved to overlapped/ and repeated (at most 3 attempts). Base and
# reuse runs alternate so that drift in the machine affects both versions alike.
set -u
R=/home/penzias/scanvolver_multidet_small_case_results_20261201/review_plan_reuse_20261204
JL="/home/penzias/.juliaup/bin/julia -t 4 --startup-file=no"
BASE=/home/penzias/scanvolver_auto_pointing_plan_20261203/validation/gpu_pointing_geometry
NEW=/home/penzias/scanvolver_reuse_device_plans_20261204/validation/gpu_pointing_geometry
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1
QUIET_FIRST=600 QUIET_NEXT=120 quiet=600
cd $R && mkdir -p logs overlapped
others() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader
  pgrep -a julia | grep -v IJulia | awk '{print $1}'
}
wait_quiet() {
  local since=$(date +%s)
  while true; do
    if [ -n "$(others)" ]; then since=$(date +%s); echo "$(date +%T) busy, waiting"; sleep 60; continue; fi
    [ $(( $(date +%s) - since )) -ge $quiet ] && return
    sleep 20
  done
}
run() {  # CASE NAME COUNT HWP BUDGET STRESS
  local case=$1 name=$2 count=$3 hwp=$4 budget=$5 stress=$6 attempt pid rc mine project label=$1_$2
  project=$NEW; [ $budget = base ] && project=$BASE
  for attempt in 1 2 3; do
    wait_quiet; quiet=$QUIET_NEXT
    echo "$(date +%T) START $label attempt $attempt"
    $JL --project=$project scripts/reuse_check.jl $R/inputs/config.toml $R/inputs $R/$case/$name $count $hwp $budget $stress > logs/$label.log 2>&1 &
    pid=$!
    : > logs/$label.others
    while kill -0 $pid 2>/dev/null; do
      mine=$(echo $pid; pgrep -P $pid)
      others | grep -vxF "$mine" | sed "s/^/$(date +%T) /" >> logs/$label.others
      sleep 5
    done
    wait $pid; rc=$?
    if [ $rc -ne 0 ]; then echo "$(date +%T) END $label rc=$rc"; return 1; fi
    if [ ! -s logs/$label.others ]; then echo "$(date +%T) END $label rc=0"; return 0; fi
    echo "$(date +%T) OVERLAP $label attempt $attempt"
    mkdir -p overlapped/$label.$attempt
    mv $case/$name logs/$label.log logs/$label.others overlapped/$label.$attempt/
  done
  echo "$(date +%T) END $label rc=9 (overlapped 3 times)"; return 1
}
C=8388608
for spec in "c128_none base1 128 none base false"   "c128_none cached1 128 none $C false" \
            "c128_none base2 128 none base false"   "c128_none cached2 128 none $C false" \
            "c128_none zero 128 none 0 false"       "c128_none partial 128 none 200000 true" \
            "c128_ideal base1 128 ideal base false" "c128_ideal cached1 128 ideal $C false" \
            "c128_ideal partial 128 ideal 200000 true" \
            "c2048_none base1 2048 none base false" "c2048_none cached1 2048 none $C false" \
            "c2048_none base2 2048 none base false" "c2048_none cached2 2048 none $C false" \
            "c2048_none base3 2048 none base false" "c2048_none cached3 2048 none $C false" \
            "c2048_none zero 2048 none 0 false"     "c2048_none partial 2048 none 3145728 true"; do
  run $spec || exit 1
done
echo ALL_DONE
