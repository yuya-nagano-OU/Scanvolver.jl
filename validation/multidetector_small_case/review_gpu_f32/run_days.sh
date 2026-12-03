#!/bin/bash
# Claude review of Codex's Float32 study: same hits per pixel as 2048 detectors x 1 day
# with fewer detectors (512 x 4 days, 128 x 16 days), no HWP, GPU 0, then the
# error-vs-hits analysis over all no-HWP cases.
set -u
RES=/home/penzias/scanvolver_multidet_small_case_results_20261201; OUT=$RES/review_f32; S=$OUT/scripts
G=/home/penzias/scanvolver_gpu_float32_groups_20261202
J=/home/penzias/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia
P=/home/penzias/anaconda3/envs/lbs_subpix/bin/python
C=/home/penzias/scanvolver_gpu_float32_groups_results_20261202/study/none
echo "code: $G $(git -C $G rev-parse HEAD) dirty=$(git -C $G status --short | wc -l)"
for spec in "512 4" "128 16"; do
  set -- $spec
  CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 $J -t 4 --startup-file=no --project=$G/validation/gpu_pointing_geometry \
    $S/run_more_detectors.jl $G/validation/multidetector_small_case/config.toml $RES/inputs $OUT/runs none $1 $2
  echo "== $1 x $2 days rc=$?"
done
$P -I $S/f32_error_vs_hits.py $OUT/error_vs_hits_none_all.json $C/d32 $C/d128 $C/d512 $OUT/runs/none/d2048 \
  $OUT/runs/none/d512_days4 $OUT/runs/none/d128_days16
echo ALL_DONE
