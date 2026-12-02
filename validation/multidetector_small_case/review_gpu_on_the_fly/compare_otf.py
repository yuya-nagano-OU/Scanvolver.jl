"""Claude review: compare Codex on-the-fly combined maps (final commit) with the
litebird_sim/ducc0 references of T2b and with the T2a/T2b Scanvolver maps.
Exit 1 if any expectation fails."""
import sys, json, h5py, numpy as np
R = "/home/penzias/scanvolver_multidet_small_case_results_20261201"
O = R + "/review_codex"
expect = {"k8_b8": 3e-8, "k16_b16": 5e-12}   # T2b: 1.8e-8 and 1.7e-12 against eps 1e-12
ok = True; out = {}
with h5py.File(R + "/t2b_r2/reference_eps1e-12/t2b_reference.h5", "r") as f:
    ref = f["combined"][...]; ref_w = f["weight_sum"][...]; ref_ic = f["inverse_condition"][...]
for name, limit in expect.items():
    with h5py.File(f"{O}/otf/{name}/maps.h5", "r") as f:
        m = f["map"][...]; w = f["weight_sum"][...]; hits = f["hits"][...]
        state = int(f["run_state"][0]); done = f["block_completed"][...]
    # h5py axes: map (sky, stokes, pixel), same as reference combined
    masks_equal = bool(np.array_equal(np.isfinite(m), np.isfinite(ref)))
    valid = np.isfinite(ref) & np.isfinite(m)
    err = max(np.abs(m[s, k][valid[s, k]] - ref[s, k][valid[s, k]]).max() / np.abs(ref[s, k][valid[s, k]]).max()
              for s in range(ref.shape[0]) for k in range(3))
    w_rel = float(np.abs(w - ref_w).max() / ref_w.max())
    r = dict(run_state=state, all_blocks=bool(done.all()), masks_equal=masks_equal, n_valid=int(valid[0, 0].sum()),
             max_over_max=float(err), weight_rel=w_rel, total_hits=int(hits.sum()), limit=limit)
    r["pass"] = state == 1 and r["all_blocks"] and masks_equal and err <= limit and w_rel < 1e-14 and r["total_hits"] == 11232000
    ok &= r["pass"]; out[name] = r
    print(name, r)
json.dump(out, open(O + "/compare_otf.json", "w"), indent=1)
print("as_expected =", ok)
sys.exit(0 if ok else 1)
