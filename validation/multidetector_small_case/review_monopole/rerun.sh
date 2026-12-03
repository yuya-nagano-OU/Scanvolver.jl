#!/bin/bash
# Claude's check of Codex's monopole diagnosis (2026-12-03):
#  A. reproduce the 2026-12-02 monopole runs from one coefficient (A's blm_teb b00 + 1e-9);
#  B. rerun the whole l<2 check (t2b_hwp_lowell, committed scripts of 676d8bf) on the
#     repaired shared inputs, with make_beam_variants.py changing both beam datasets.
# Code under test: eca264a, the same checkout as on 2026-12-02 (numerics = 2ef4c5d = 1bbe5d6).
#   rerun.sh [DEVICE]
set -u
RES=/home/penzias/scanvolver_multidet_small_case_results_20261201
C=$RES/claude_monopole_check_20261203; S=$C/scripts; O=$C/lowell; I=$C/incident
OLD=$RES/t2b_hwp_lowell
W=/home/penzias/scanvolver_multidet_small_case_20261201; D=$W/validation/multidetector_small_case; L=$D/t2b_hwp_lowell
GEO=/home/penzias/scanvolver_gpu_p3_checks_20261202
BACKUP=/home/penzias/scanvolver_monopole_results_20261203/original_inputs_before_repair
P=/home/penzias/anaconda3/envs/lbs_subpix/bin/python
JP="/home/penzias/.juliaup/bin/julia --project=$GEO/validation/gpu_pointing_geometry"
DEV=${1:-1}
FAILED=""
trap 'echo "${FAILED:-none}" > $C/logs/rerun.failed; echo done > $C/logs/rerun.end' EXIT
step(){ echo "== $1 start $(date +%T)"; local n=$1; shift; "$@"; local rc=$?; echo "== $n rc=$rc $(date +%T)"; [ $rc -eq 0 ] || FAILED="$FAILED $n"; return $rc; }
cd $GEO
echo "code under test: $(git -C $GEO rev-parse HEAD) dirty=$(git -C $GEO status --short | wc -l)"
echo "scripts: $(git -C $W rev-parse HEAD) dirty=$(git -C $W status --short | wc -l)"
sha256sum $RES/inputs/sky_alm.h5 $RES/inputs/beam_alm.h5
[ -e $O ] && { echo "refusing to reuse $O"; exit 1; }

# A. incident reproduction (HWP-free, k8_b8, as the 2026-12-02 monopole run)
step inject $P -I $S/make_injection_inputs.py $OLD/parts/monopole $BACKUP/beam_alm.h5 $I || exit 1
for v in consistent a_b00_plus_1e-9; do
  step otf_$v $JP $D/review_gpu_p2/run_otf.jl $OLD/config.toml $I/$v $I/${v}_otf $DEV k8_b8 || exit 1
done
step flatness $P -I $L/mono_flatness.py $I/consistent:$I/consistent_otf/k8_b8 $I/a_b00_plus_1e-9:$I/a_b00_plus_1e-9_otf/k8_b8 $OLD/parts/monopole:$OLD/parts/monopole_otf/k8_b8
step incident $P -I $S/compare_incident.py $OLD/parts/monopole_otf/k8_b8 $I/a_b00_plus_1e-9_otf/k8_b8 $I/consistent_otf/k8_b8

# B. the l<2 check on the repaired inputs
step inputs $P -I $L/make_lowell_inputs.py $D/config.toml $RES/inputs $O/inputs $O/config.toml || exit 1
step hwp_reference $P -I $L/t2b_hwp_lowell_reference.py $O/config.toml $O/inputs $RES/t2b_hwp/angles $O/hwp_reference || exit 1
step hwp_runs $JP $D/t2b_hwp_run.jl $O/config.toml $O/inputs $O/hwp_runs $DEV || exit 1
step hwp_compare $P -I $L/t2b_hwp_lowell_compare.py $O/config.toml $O/hwp_reference $O/hwp_runs $O/hwp_compare.json
step leak $P -I $L/leak_difference.py $O/hwp_reference/t2b_hwp_lowell_reference.h5 $O/hwp_runs
step templates $P -I $L/diff_templates.py $O/hwp_reference/t2b_hwp_lowell_reference.h5 $O/hwp_runs ideal mueller mueller_full_sum
step reference $P -I $D/t2b_reference.py $O/config.toml $O/inputs $O/reference || exit 1
step otf $JP $D/review_gpu_p2/run_otf.jl $O/config.toml $O/inputs $O/otf $DEV k16_b16 || exit 1
step otf_compare $P -I $D/review_gpu_p2/compare_otf.py $O/reference/t2b_reference.h5 $O/otf $O/compare_otf.json k16_b16=5e-12
step part_inputs $P -I $L/make_part_inputs.py $O/inputs $O/parts || exit 1
for part in monopole dipole; do
  step ${part}_reference $P -I $D/t2b_reference.py $O/config.toml $O/parts/$part $O/parts/${part}_reference || exit 1
  step ${part}_otf $JP $D/review_gpu_p2/run_otf.jl $O/config.toml $O/parts/$part $O/parts/${part}_otf $DEV k8_b8 k12_b12 k16_b16 k16_b8 k8_b16 k16_b16_ungrouped || exit 1
done
step analyze $P -I $L/analyze_parts.py $O/parts/analysis.json \
  monopole=$O/parts/monopole_reference/t2b_reference.h5:$O/parts/monopole_otf \
  dipole=$O/parts/dipole_reference/t2b_reference.h5:$O/parts/dipole_otf \
  full=$O/reference/t2b_reference.h5:$O/otf
step beam_variants $P -I $S/make_beam_variants.py $O/parts/monopole $O/parts || exit 1
for v in monopole_beamT monopole_beam00; do
  step ${v}_otf $JP $D/review_gpu_p2/run_otf.jl $O/config.toml $O/parts/$v $O/parts/${v}_otf $DEV k8_b8 || exit 1
done
step beam_flatness $P -I $L/mono_flatness.py $O/parts/monopole:$O/parts/monopole_otf/k8_b8 \
  $O/parts/monopole_beamT:$O/parts/monopole_beamT_otf/k8_b8 $O/parts/monopole_beam00:$O/parts/monopole_beam00_otf/k8_b8
step monopole_tod $P -I $L/monopole_tod.py $O/config.toml $O/inputs $RES/t2b_hwp/angles
step rhs $P -I $L/monopole_rhs_check.py $O/parts/monopole_beam00 $O/parts/monopole_beam00_otf/k8_b8
sha256sum $RES/inputs/sky_alm.h5 $RES/inputs/beam_alm.h5 $BACKUP/*.h5   # unchanged from the start
echo "failed steps: ${FAILED:-none}"
[ -z "$FAILED" ] && echo ALL_DONE
[ -z "$FAILED" ]
