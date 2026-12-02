RES=/path/to/scanvolver_multidet_small_case_results_20261201
OUT=$RES/review_p2; S=$OUT/scripts
D=/path/to/scanvolver_multidet_small_case_20261201/validation/multidetector_small_case
GEO=/path/to/scanvolver_gpu_p2_20261202
P=/path/to/anaconda3/envs/lbs_subpix/bin/python
JP="/path/to/.juliaup/bin/julia --project=$GEO/validation/gpu_pointing_geometry"
step(){ echo "== $1 start $(date +%T)"; shift; "$@"; echo "== rc=$? $(date +%T)"; }
cd $GEO
echo "code under test: $(git -C $GEO rev-parse HEAD) dirty=$(git -C $GEO status --short | wc -l)"
echo "scripts: $(git -C $D rev-parse HEAD) dirty=$(git -C $D status --short | wc -l)"
