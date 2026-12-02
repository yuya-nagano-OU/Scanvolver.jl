"""Claude review of Codex P2 (a85e866): HWP-free on-the-fly maps vs an independent
litebird_sim/ducc0 reference (t2b_reference.py output).

    python -I compare_otf.py REFERENCE_H5 OTF_DIR OUTPUT_JSON SPEC=LIMIT...

Each SPEC must be complete (run_state 1, all blocks), have every block hit-verified,
the reference mask, total hits 11,232,000, weight_sum equal to the reference, and
max over sky/Stokes of max|dm|/max|m_ref| <= LIMIT. If SPEC and SPEC_ungrouped both
exist, their difference must be <= 1e-10 (reported). Exit 1 on any deviation.
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ref_path, otf, out_json = sys.argv[1:4]
specs = dict((s.split("=")[0], float(s.split("=")[1])) for s in sys.argv[4:])
with h5py.File(ref_path, "r") as f:
    ref = f["combined"][...]
    ref_w = f["weight_sum"][...]


def err(m, r):
    valid = np.isfinite(m) & np.isfinite(r)
    return max(float(np.abs(m[s, k][valid[s, k]] - r[s, k][valid[s, k]]).max() / np.abs(r[s, k][valid[s, k]]).max())
               for s in range(r.shape[0]) for k in range(3))


ok, out, maps = True, {}, {}
for spec, limit in specs.items():
    with h5py.File(Path(otf) / spec / "maps.h5", "r") as f:
        m = f["map"][...]
        w = f["weight_sum"][...]
        hits = f["hits"][...]
        state = int(f["run_state"][0])
        done = f["block_completed"][...]
        verified = f["block_hits_verified"][...] if "block_hits_verified" in f else None
    maps[spec] = m
    r = dict(run_state=state, all_blocks=bool(done.all()),
             all_verified=bool(verified is not None and verified.all()),
             masks_equal=bool(np.array_equal(np.isfinite(m), np.isfinite(ref))),
             n_valid=int(np.isfinite(m[0, 0]).sum()), max_over_max=err(m, ref),
             weight_rel=float(np.abs(w - ref_w).max() / ref_w.max()), total_hits=int(hits.sum()), limit=limit)
    r["pass"] = (state == 1 and r["all_blocks"] and r["all_verified"] and r["masks_equal"]
                 and r["max_over_max"] <= limit and r["weight_rel"] < 1e-14 and r["total_hits"] == 11232000)
    ok &= r["pass"]
    out[spec] = r
    print(spec, r)
for spec in specs:
    if spec + "_ungrouped" in maps:
        d = err(maps[spec], maps[spec + "_ungrouped"])
        out[spec + "_grouped_vs_ungrouped"] = dict(max_over_max=d, pass_=d <= 1e-10)
        ok &= d <= 1e-10
        print(spec, "grouped vs ungrouped", d)
Path(out_json).write_text(json.dumps(out, indent=1))
print("as_expected =", ok)
sys.exit(0 if ok else 1)
