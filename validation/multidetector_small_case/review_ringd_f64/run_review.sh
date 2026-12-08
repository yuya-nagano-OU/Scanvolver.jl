#!/bin/bash
# Claude (2026-12-08): GPU queue for the review of b7c7091 (ringD in Float64, stored as Float32).
# Waits until no GPU compute process and no other julia (IJulia kernels excepted) has been seen for
# QUIET seconds, then runs each step on GPU 1, logging any other process every 5 s.
#   probe_old / probe_new   ringd_probe.jl on 78a5fd7 / b7c7091
#   pkg_test_new            Pkg.test() of b7c7091
#   negative_old            b7c7091's test_ringd_precision.jl against 78a5fd7 (should fail)
#   reference               explicit-sum reference (CPU only, no wait)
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
cd $R || exit 1
echo "$(date +%T) old $(git -C src_old rev-parse --short HEAD), new $(git -C src_new rev-parse --short HEAD)"
export CUDA_VISIBLE_DEVICES=1
run probe_old $JL --project=src_old scripts/ringd_probe.jl old $R/out
run probe_new $JL --project=src_new scripts/ringd_probe.jl new $R/out
run pkg_test_new $JL --project=src_new -e 'using Pkg; Pkg.test()'
run negative_old $JL --project=src_old src_new/test/test_ringd_precision.jl
unset CUDA_VISIBLE_DEVICES
echo "$(date +%T) START reference"
$JL -t 16 --project=src_new scripts/explicit_reference.jl $R/out > $R/logs/reference.log 2>&1
echo "$(date +%T) END reference rc=$?"
echo "$(date +%T) ALL_DONE"
