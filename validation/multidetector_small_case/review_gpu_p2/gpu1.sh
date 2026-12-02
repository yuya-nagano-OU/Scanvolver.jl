#!/bin/bash
set -u
source /home/penzias/scanvolver_multidet_small_case_results_20261201/review_p2/scripts/common.sh
step same_beam_inputs $P -I $S/make_same_beam.py $D/config.toml $RES/inputs $OUT/same_beam/inputs $OUT/same_beam/config.toml
step same_beam_reference $P -I $D/t2b_reference.py $OUT/same_beam/config.toml $OUT/same_beam/inputs $OUT/same_beam/reference
step same_beam_hwp_reference $P -I $D/t2b_hwp_reference.py $OUT/same_beam/config.toml $OUT/same_beam/inputs $RES/t2b_hwp/angles $OUT/same_beam/hwp_reference
step same_beam_otf $JP $S/run_otf.jl $OUT/same_beam/config.toml $RES/inputs $OUT/same_beam/otf 1 k8_b8 k16_b16 k16_b16_ungrouped
step same_beam_otf_compare $P -I $S/compare_otf.py $OUT/same_beam/reference/t2b_reference.h5 $OUT/same_beam/otf $OUT/same_beam/compare_otf.json k8_b8=3e-8 k16_b16=5e-12 k16_b16_ungrouped=5e-12
step same_beam_hwp $JP $D/t2b_hwp_run.jl $OUT/same_beam/config.toml $RES/inputs $OUT/same_beam/hwp_runs 1
step same_beam_hwp_compare $P -I $D/t2b_hwp_compare.py $OUT/same_beam/config.toml $OUT/same_beam/hwp_reference $OUT/same_beam/hwp_runs
echo ALL_DONE
