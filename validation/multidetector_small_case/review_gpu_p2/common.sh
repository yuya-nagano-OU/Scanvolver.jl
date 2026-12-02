RES=/home/penzias/scanvolver_multidet_small_case_results_20261201
OUT=$RES/review_p2; S=$OUT/scripts
D=/home/penzias/scanvolver_multidet_small_case_20261201/validation/multidetector_small_case
GEO=/home/penzias/scanvolver_gpu_p2_20261202
P=/home/penzias/anaconda3/envs/lbs_subpix/bin/python
JP="/home/penzias/.juliaup/bin/julia --project=$GEO/validation/gpu_pointing_geometry"
step(){ echo "== $1 start $(date +%T)"; shift; "$@"; echo "== rc=$? $(date +%T)"; }
cd $GEO
echo "code under test: $(git -C $GEO rev-parse HEAD) dirty=$(git -C $GEO status --short | wc -l)"
echo "scripts: $(git -C $D rev-parse HEAD) dirty=$(git -C $D status --short | wc -l)"
