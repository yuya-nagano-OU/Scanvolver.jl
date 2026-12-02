#!/bin/bash
# Usage: run_stress2.sh VARIANT TRIALS SEED
set -u
RES=/path/to/scanvolver_multidet_small_case_results_20261201; OUT=$RES/review_p3; S=$OUT/scripts
G=/path/to/scanvolver_gpu_p3_checks_20261202
J=/path/to/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia
P=/path/to/anaconda3/envs/lbs_subpix/bin/python
echo "HDF5 env: $G/validation/gpu_pointing_geometry ($(git -C $G rev-parse HEAD))"
$P -I $S/stress_driver2.py $J $G/validation/gpu_pointing_geometry $OUT/stress2 $1 $2 3145728 32 4 2048 $3
echo "== rc=$?"
echo ALL_DONE
