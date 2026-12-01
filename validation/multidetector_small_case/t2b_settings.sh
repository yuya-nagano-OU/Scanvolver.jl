#!/usr/bin/env bash
# Run the single-detector pipeline (smoke) and the T2a combination for several
# (kappa, beta_order) settings, one after another on one GPU.
#
#   t2b_settings.sh CONFIG INPUT_DIR OUTPUT_ROOT WORKTREE DEVICE kappa:beta [kappa:beta ...]
#
# Each setting gets OUTPUT_ROOT/k<kappa>_b<beta>/ with its config copy, smoke/,
# t2a/ and logs. The scripts refuse to overwrite outputs, and t2a_algebra.jl
# exits non-zero on any unexpected check, which stops this script.
set -euo pipefail
config=$1 inputs=$2 root=$3 worktree=$4 device=$5
shift 5
here=$(cd "$(dirname "$0")" && pwd)
for setting in "$@"; do
    kappa=${setting%%:*}
    beta=${setting##*:}
    dir=$root/k${kappa}_b${beta}
    mkdir -p "$dir"
    sed -e "s/^kappa = .*/kappa = $kappa/" -e "s/^beta_order = .*/beta_order = $beta/" "$config" > "$dir/config.toml"
    grep -qx "kappa = $kappa" "$dir/config.toml"
    grep -qx "beta_order = $beta" "$dir/config.toml"
    julia --project="$worktree" "$here/smoke_single_detector.jl" "$dir/config.toml" "$inputs" "$dir/smoke" "$device" \
        > "$dir/smoke.log" 2>&1
    julia --project="$worktree" "$here/t2a_algebra.jl" "$dir/config.toml" "$inputs" "$dir/smoke" "$dir/t2a" "$device" \
        hit-weighted > "$dir/t2a.log" 2>&1
    echo "done k${kappa}_b${beta}"
done
