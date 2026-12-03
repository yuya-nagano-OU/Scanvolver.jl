#!/bin/bash
# T2b l<2 follow-up (Claude, 2026-12-02): monopole-only and dipole-only skies, HWP-free,
# Scanvolver eca264a at several kappa / beta_order, GPU 1.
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
step part_inputs $P -I $S/make_part_inputs.py $OUT/inputs $OUT/parts || exit 1
for part in monopole dipole; do
  step ${part}_reference $P -I $D/t2b_reference.py $OUT/config.toml $OUT/parts/$part $OUT/parts/${part}_reference
  step ${part}_otf $JP $D/review_gpu_p2/run_otf.jl $OUT/config.toml $OUT/parts/$part $OUT/parts/${part}_otf 1 k8_b8 k12_b12 k16_b16 k16_b8 k8_b16 k16_b16_ungrouped
done
step analyze $P -I $S/analyze_parts.py $OUT/parts/analysis.json \
  monopole=$OUT/parts/monopole_reference/t2b_reference.h5:$OUT/parts/monopole_otf \
  dipole=$OUT/parts/dipole_reference/t2b_reference.h5:$OUT/parts/dipole_otf \
  full=$OUT/reference/t2b_reference.h5:$OUT/otf
echo ALL_DONE
