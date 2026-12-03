#!/bin/bash
# T2b-HWP with 0f/2f/4f focal-plane tables (Claude, 2026-12-03). Code under test: 2ef4c5d.
#   run_fourier.sh [DEVICE]
# Exits 1 as soon as a step fails (including compare's as_expected = false); ALL_DONE only on success.
set -u
RES=/home/penzias/scanvolver_multidet_small_case_results_20261201
OUT=$RES/t2b_hwp_fourier; S=$OUT/scripts
D=/home/penzias/scanvolver_multidet_small_case_20261201/validation/multidetector_small_case
GEO=/home/penzias/scanvolver_gpu_float32_groups_20261202
P=/home/penzias/anaconda3/envs/lbs_subpix/bin/python
JP="/home/penzias/.juliaup/bin/julia --project=$GEO/validation/gpu_pointing_geometry"
DEV=${1:-0}
step(){ echo "== $1 start $(date +%T)"; shift; "$@"; local rc=$?; echo "== rc=$rc $(date +%T)"; return $rc; }
cd $GEO
echo "code under test: $(git -C $GEO rev-parse HEAD) dirty=$(git -C $GEO status --short | wc -l)"
echo "base config: $(git -C $D rev-parse HEAD) dirty=$(git -C $D status --short | wc -l)"
[ -f $OUT/config.toml ] || { step config $P -I $S/make_fourier_config.py $D/config.toml $OUT/config.toml || exit 1; }
[ -f $OUT/reference/t2b_hwp_fourier_reference.h5 ] || { step reference $P -I $S/t2b_hwp_fourier_reference.py $OUT/config.toml $RES/inputs $RES/t2b_hwp/angles $OUT/reference || exit 1; }
step runs $JP $S/t2b_hwp_fourier_run.jl $OUT/config.toml $RES/inputs $OUT/runs $DEV || exit 1
step compare $P -I $S/t2b_hwp_fourier_compare.py $OUT/config.toml $OUT/reference $OUT/runs $OUT/compare.json || exit 1
echo ALL_DONE
