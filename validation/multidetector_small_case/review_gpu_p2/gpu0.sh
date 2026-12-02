#!/bin/bash
set -u
source /home/penzias/scanvolver_multidet_small_case_results_20261201/review_p2/scripts/common.sh
step regression_otf $JP $S/run_otf.jl $D/config.toml $RES/inputs $OUT/regression/otf 0 k8_b8 k16_b16
step regression_otf_compare $P -I $S/compare_otf.py $RES/t2b_r2/reference_eps1e-12/t2b_reference.h5 $OUT/regression/otf $OUT/regression/compare_otf.json k8_b8=3e-8 k16_b16=5e-12
step probe $JP $S/probe_p2.jl $D/config.toml $RES/inputs $OUT/probe 0
step regression_hwp $JP $D/t2b_hwp_run.jl $D/config.toml $RES/inputs $OUT/regression/hwp_runs 0
step regression_hwp_compare $P -I $D/t2b_hwp_compare.py $D/config.toml $RES/t2b_hwp/reference $OUT/regression/hwp_runs
echo ALL_DONE
