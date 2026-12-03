"""Claude's check of Codex's input repair (2026-12-03). Reads only.

    python -I check_inputs.py BACKUP_DIR CURRENT_DIR

1. Every dataset and attribute of sky_alm.h5 / beam_alm.h5: elements that differ between
   the backup (before repair) and the current (repaired) file.
2. In each version: blm_teb (healpy packing, mmax 64) restricted to m <= 4 against
   blm_teb_mmax (mmax 4), and blm_teb at m > 4 against zero.
3. In each version: sky a_lm at l < 2 (T1 has no power there), beam b_00 against 1/sqrt(4 pi).
"""
import json
import sys

import h5py
import numpy as np

backup, current = sys.argv[1:]
out = {}


def load(path):
    with h5py.File(path) as f:
        data = {}
        f.visititems(lambda n, o: data.__setitem__(n, o[()]) if isinstance(o, h5py.Dataset) else None)
        attrs = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in f.attrs.items()}
    return data, attrs


for name in ("sky_alm.h5", "beam_alm.h5"):
    (db, ab), (dc, ac) = load(f"{backup}/{name}"), load(f"{current}/{name}")
    diffs = {"datasets_only_in_one": sorted(set(db) ^ set(dc)),
             "attrs_equal": json.dumps(ab, sort_keys=True, default=str) == json.dumps(ac, sort_keys=True, default=str)}
    for k in sorted(set(db) & set(dc)):
        a, b = db[k], dc[k]
        if a.shape != b.shape:
            diffs[k] = f"shape {a.shape} vs {b.shape}"
            continue
        idx = np.argwhere(a != b)
        diffs[k] = [dict(index=i.tolist(), before=repr(a[tuple(i)]), after=repr(b[tuple(i)])) for i in idx]
    out[f"backup_vs_current/{name}"] = diffs

lmax, mmax_small = 64, 4
for label, d in (("backup", backup), ("current", current)):
    with h5py.File(f"{d}/beam_alm.h5") as f:
        full, small = f["blm_teb"][()], f["blm_teb_mmax"][()]
    with h5py.File(f"{d}/sky_alm.h5") as f:
        sky = f["alm_teb"][()]
    n_small = small.shape[2]
    mism = np.argwhere(full[:, :, :n_small] != small)
    out[f"{label}/blm_teb_vs_mmax"] = dict(
        n_small=n_small, n_mismatch=len(mism),
        mismatches=[dict(index=i.tolist(), blm_teb=repr(full[tuple(i)]), blm_teb_mmax=repr(small[tuple(i)])) for i in mism[:10]],
        blm_teb_nonzero_beyond_m4=int(np.count_nonzero(full[:, :, n_small:])))
    i00, i10, i11 = 0, 1, lmax + 1          # healpy getidx(64, l, m) = m(2 lmax + 1 - m)/2 + l
    out[f"{label}/sky_l_lt_2"] = {f"sky{s}_{comp}": [repr(sky[s, c, i]) for i in (i00, i10, i11)]
                                  for s in range(sky.shape[0]) for c, comp in enumerate("TEB")}
    out[f"{label}/b00_minus_1_over_sqrt4pi"] = {
        f"{det}_{ds}": float((arr[b, 0, 0] - 1 / np.sqrt(4 * np.pi)).real)
        for b, det in enumerate("AB") for ds, arr in (("blm_teb", full), ("blm_teb_mmax", small))}
print(json.dumps(out, indent=1, default=str))
