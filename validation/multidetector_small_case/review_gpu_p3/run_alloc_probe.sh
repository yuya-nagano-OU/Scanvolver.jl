#!/bin/bash
# Claude review of Codex P3 (eca264a): deterministic kills between writes, and whether
# chunks move, for the default allocation ("once", eca264a) and alloc_time = :early.
# Usage: run_alloc_probe.sh   (writes $OUT/alloc_probe/)
set -u
RES=/home/penzias/scanvolver_multidet_small_case_results_20261201; OUT=$RES/review_p3; S=$OUT/scripts
G=/home/penzias/scanvolver_gpu_p3_checks_20261202; ENV=$G/validation/gpu_pointing_geometry
J=/home/penzias/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia
D=$OUT/alloc_probe; mkdir -p $D
DIMS="3145728 32 4 2048"
jl() { $J --startup-file=no --project=$ENV "$@"; }
echo "HDF5 env: $ENV ($(git -C $G rev-parse HEAD))"
for v in once early; do
  f=$D/$v.h5; rm -f $f
  # create (flushed), then kill at the start of block 1
  for step in 1:0 301:16 601:32 901:0 end; do
    echo "== $v $step"
    if [ $step = end ]; then jl $S/stress_writer2.jl $f $v $DIMS | grep -v "^COMMIT"
    else jl $S/stress_writer2.jl $f $v $DIMS $step | grep -v "^COMMIT"; fi
    echo "last committed: $(jl -e 'using HDF5; d=h5open(f->read(f["block_completed"]), ARGS[1]); println(something(findlast(==(1), d), 0))' $f 2>&1 | tail -n 1)"
    jl $S/stress_check2.jl $f $DIMS
    jl $S/chunk_state.jl $f > $D/${v}_${step/:/_}.state 2>&1; cat $D/${v}_${step/:/_}.state
  done
done
echo "== allocation cost"
jl $S/alloc_cost.jl $D $DIMS
echo ALL_DONE
