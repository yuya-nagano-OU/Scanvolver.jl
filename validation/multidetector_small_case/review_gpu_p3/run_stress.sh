#!/bin/bash
set -u
RES=/home/penzias/scanvolver_multidet_small_case_results_20261201; OUT=$RES/review_p3; S=$OUT/scripts
G=/home/penzias/scanvolver_gpu_p3_checks_20261202
J=/home/penzias/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia
P=/home/penzias/anaconda3/envs/lbs_subpix/bin/python
echo "HDF5 env: $G/validation/gpu_pointing_geometry ($(git -C $G rev-parse HEAD))"
$J --startup-file=no --project=$G/validation/gpu_pointing_geometry -e 'using HDF5; println("libhdf5 ", HDF5.API.h5_get_libversion(), " HDF5.jl ", pkgversion(HDF5))'
# nside 512 pixels, 32 detectors, 4 skies, 2048-pixel blocks (one equatorial ring)
$P -I $S/stress_driver.py $J $G/validation/gpu_pointing_geometry $OUT/stress rewrite 8 3145728 32 4 2048 1
echo "== rc=$?"
$P -I $S/stress_driver.py $J $G/validation/gpu_pointing_geometry $OUT/stress once 40 3145728 32 4 2048 2
echo "== rc=$?"
echo ALL_DONE
