#!/bin/bash
# Claude review of Codex's Float32 study: 2048 detectors, no HWP, GPU 0, then the recheck.
set -u
RES=/home/penzias/scanvolver_multidet_small_case_results_20261201; OUT=$RES/review_f32; S=$OUT/scripts
G=/home/penzias/scanvolver_gpu_float32_groups_20261202
J=/home/penzias/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia
P=/home/penzias/anaconda3/envs/lbs_subpix/bin/python
echo "code: $G $(git -C $G rev-parse HEAD) dirty=$(git -C $G status --short | wc -l)"
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 $J -t 4 --startup-file=no --project=$G/validation/gpu_pointing_geometry \
  $S/run_more_detectors.jl $G/validation/multidetector_small_case/config.toml $RES/inputs $OUT/runs none 2048
echo "== rc=$?"
$P -I $S/recheck_f32.py $OUT/runs $OUT/recheck_d2048.json none:2048
echo ALL_DONE
