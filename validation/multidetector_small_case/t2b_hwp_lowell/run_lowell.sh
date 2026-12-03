#!/bin/bash
# T2b-HWP and T2b at l < 2 (Claude, 2026-12-02). GPU 1. Code under test: eca264a.
set -u
RES=/home/penzias/scanvolver_multidet_small_case_results_20261201
OUT=$RES/t2b_hwp_lowell; S=$OUT/scripts
D=/home/penzias/scanvolver_multidet_small_case_20261201/validation/multidetector_small_case
GEO=/home/penzias/scanvolver_gpu_p3_checks_20261202
P=/home/penzias/anaconda3/envs/lbs_subpix/bin/python
JP="/home/penzias/.juliaup/bin/julia --project=$GEO/validation/gpu_pointing_geometry"
step(){ echo "== $1 start $(date +%T)"; shift; "$@"; local rc=$?; echo "== rc=$rc $(date +%T)"; return $rc; }
cd $GEO
echo "code under test: $(git -C $GEO rev-parse HEAD) dirty=$(git -C $GEO status --short | wc -l)"
echo "scripts: $(git -C $D rev-parse HEAD) dirty=$(git -C $D status --short | wc -l)"
[ -d $OUT/inputs ] || { step inputs $P -I $S/make_lowell_inputs.py $D/config.toml $RES/inputs $OUT/inputs $OUT/config.toml || exit 1; }
step hwp_reference $P -I $S/t2b_hwp_lowell_reference.py $OUT/config.toml $OUT/inputs $RES/t2b_hwp/angles $OUT/hwp_reference || exit 1
step hwp_runs $JP $D/t2b_hwp_run.jl $OUT/config.toml $OUT/inputs $OUT/hwp_runs 1
step hwp_compare $P -I $S/t2b_hwp_lowell_compare.py $OUT/config.toml $OUT/hwp_reference $OUT/hwp_runs $OUT/hwp_compare.json
step reference $P -I $D/t2b_reference.py $OUT/config.toml $OUT/inputs $OUT/reference
step otf $JP $D/review_gpu_p2/run_otf.jl $OUT/config.toml $OUT/inputs $OUT/otf 1 k16_b16
step otf_compare $P -I $D/review_gpu_p2/compare_otf.py $OUT/reference/t2b_reference.h5 $OUT/otf $OUT/compare_otf.json k16_b16=5e-12
echo ALL_DONE
