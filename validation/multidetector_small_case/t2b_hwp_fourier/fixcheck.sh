#!/bin/bash
# Checks the fixes for Codex's two P2 findings on real copies (no symlinks); the originals are only read.
#   fixcheck.sh OUT_DIR
set -u
RES=/home/penzias/scanvolver_multidet_small_case_results_20261201
O=$RES/t2b_hwp_fourier; S=$O/scripts
P=/home/penzias/anaconda3/envs/lbs_subpix/bin/python
F=$1
[ -e $F ] && { echo "refusing to reuse $F"; exit 1; }
mkdir -p $F
sha(){ (cd $O && find config.toml compare.json reference runs scripts -type f ! -path 'scripts/before_review_fix_20261203/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
echo "originals sha before: $(sha)"
cmp_run(){ # label, reference dir, runs dir, config
  $P -I $S/t2b_hwp_fourier_compare.py $4 $2 $3 $F/$1.json > $F/$1.log 2>&1; local rc=$?
  echo "$1: rc=$rc | $(grep -m3 'missing\|expected\|not passed\|as_expected' $F/$1.log | tr '\n' ' ')"
}

# 1. real data with the fixed compare
cmp_run real $O/reference $O/runs $O/config.toml

# 2. reference copies with broken negative controls / summary
for case in no_negatives one_missing wrong_model summary_key; do
  mkdir -p $F/ref_$case && cp --no-dereference $O/reference/* $F/ref_$case/
  $P -I - $F/ref_$case $case <<'EOF'
import json, sys, h5py
d, case = sys.argv[1:]
with h5py.File(f"{d}/t2b_hwp_fourier_reference.h5", "r+") as f:
    if case == "no_negatives":
        for k in list(f["negative"]):
            del f[f"negative/{k}"]
    elif case == "one_missing":
        del f["negative/opposite_rotation"]
    elif case == "wrong_model":
        f["negative/transpose"].attrs["model"] = "rotating"
if case == "summary_key":
    p = f"{d}/t2b_hwp_fourier_reference_summary.json"
    s = json.load(open(p)); del s["passes"]["rotation_wrong_rejected"]; json.dump(s, open(p, "w"))
EOF
  cmp_run $case $F/ref_$case $O/runs $O/config.toml
done

# 3. wrapper: a failing runs step, then a failing compare step (threshold 1e-30), then all fine
mkdir -p $F/wrap/scripts $F/wrap/runs
cp $O/config.toml $F/wrap/ && cp -r $O/reference $F/wrap/ && cp $S/*.py $S/*.sh $F/wrap/scripts/
cp -r $O/runs/. $F/wrap/runs/
printf '#!/bin/bash\nexit ${STUB_RC:-0}\n' > $F/stub.sh && chmod +x $F/stub.sh
sed -e "s|^OUT=.*|OUT=$F/wrap; S=\$OUT/scripts|" -e "s|^JP=.*|JP=$F/stub.sh|" $S/run_fourier.sh > $F/wrap/scripts/run_fourier.sh
wrap(){ local tag=$1; shift; env "$@" bash $F/wrap/scripts/run_fourier.sh 0 > $F/wrap_$tag.log 2>&1; local rc=$?
  echo "wrapper $tag: rc=$rc ALL_DONE=$(grep -c ALL_DONE $F/wrap_$tag.log) compare_ran=$(grep -c '== compare start' $F/wrap_$tag.log)"; }
wrap runs_fail STUB_RC=7
cp $F/wrap/config.toml $F/wrap/config_ok.toml
$P -I -c "import sys,re;p=sys.argv[1];t=open(p).read();t=re.sub(r'floor_over_max *= *[0-9.e+-]+','floor_over_max = 1e-30',t);open(p,'w').write(t)" $F/wrap/config.toml
wrap compare_fail STUB_RC=0
rm -f $F/wrap/compare.json && mv $F/wrap/config_ok.toml $F/wrap/config.toml
wrap all_ok STUB_RC=0
echo "originals sha after:  $(sha)"
echo "symlinks under $F: $(find $F -type l | wc -l)"
