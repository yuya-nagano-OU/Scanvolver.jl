#!/bin/bash
# Claude (2026-12-04): independent physical copies of the inputs, checked by sha256.
set -eu
O=/home/penzias/scanvolver_multidet_small_case_results_20261201/review_auto_plan_20261204
copy() { local src=$1 dst=$2; test ! -e $dst; cp --dereference $src $dst; test ! -L $dst
  a=$(sha256sum < $src | cut -d" " -f1); b=$(sha256sum < $dst | cut -d" " -f1); test "$a" = "$b"; echo "$dst $a (from $src)"; }
mkdir $O/large_inputs $O/small_inputs
L=/home/penzias/scanvolver_auto_pointing_plan_results_20261203/large_inputs
for f in config.toml sky_alm.h5 beam_alm.h5; do copy $L/$f $O/large_inputs/$f; done
G=/home/penzias/scanvolver_float64_group_moments_results_20261203/inputs
for f in sky_alm.h5 beam_alm.h5; do copy $G/$f $O/small_inputs/$f; done
copy /home/penzias/scanvolver_auto_pointing_plan_20261203/validation/multidetector_small_case/config.toml $O/small_inputs/config.toml
