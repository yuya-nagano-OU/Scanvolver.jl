#!/bin/bash
# Usage: run_kill.sh CODE_WORKTREE DEVICE NAME
set -u
RES=/home/penzias/scanvolver_multidet_small_case_results_20261201; OUT=$RES/review_p3; S=$OUT/scripts
D=/home/penzias/scanvolver_multidet_small_case_20261201/validation/multidetector_small_case
J=/home/penzias/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia
P=/home/penzias/anaconda3/envs/lbs_subpix/bin/python
echo "code under test: $1 $(git -C $1 rev-parse HEAD) dirty=$(git -C $1 status --short | wc -l)"
$P -I $S/kill_driver.py $J $1/validation/gpu_pointing_geometry $D/config.toml $RES/inputs $OUT/$3 $2 0.05 0.15 0.4 0.8
echo "== rc=$?"
echo ALL_DONE
