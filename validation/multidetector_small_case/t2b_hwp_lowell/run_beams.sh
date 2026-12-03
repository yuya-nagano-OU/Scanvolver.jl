#!/bin/bash
# T2b l<2 follow-up (Claude, 2026-12-02): monopole sky with simplified beams, GPU 1, eca264a.
set -u
RES=/home/penzias/scanvolver_multidet_small_case_results_20261201
OUT=$RES/t2b_hwp_lowell; S=$OUT/scripts
D=/home/penzias/scanvolver_multidet_small_case_20261201/validation/multidetector_small_case
GEO=/home/penzias/scanvolver_gpu_p3_checks_20261202
P=/home/penzias/anaconda3/envs/lbs_subpix/bin/python
JP="/home/penzias/.juliaup/bin/julia --project=$GEO/validation/gpu_pointing_geometry"
cd $GEO
$P -I $S/make_beam_variants.py $OUT/parts/monopole $OUT/parts || exit 1
for v in monopole_beamT monopole_beam00; do
  $JP $D/review_gpu_p2/run_otf.jl $OUT/config.toml $OUT/parts/$v $OUT/parts/${v}_otf 1 k8_b8
done
$P -I $S/mono_flatness.py $OUT/parts/monopole:$OUT/parts/monopole_otf/k8_b8 \
  $OUT/parts/monopole_beamT:$OUT/parts/monopole_beamT_otf/k8_b8 $OUT/parts/monopole_beam00:$OUT/parts/monopole_beam00_otf/k8_b8
echo ALL_DONE
