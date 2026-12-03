"""Claude T2b-HWP l<2 check: the leakage term alone, Scanvolver vs reference.

    python -I leak_difference.py REFERENCE_H5 RUNS_DIR

Scanvolver's response to a monopole carries an error of a few 1e-9 (relative to the
monopole) that does not depend on the HWP model, so it is common to the
mueller and mueller_full_sum runs. The difference full_sum - shifted isolates the
l < 2 leakage. Compared with the same difference of the reference, per sky and Stokes:
max |d_SV - d_ref| / max |d_ref|. The wrong-sign reference must be far off.
"""
import sys
from pathlib import Path

import h5py
import numpy as np

ref_path, runs = sys.argv[1], Path(sys.argv[2])
with h5py.File(ref_path) as f:
    r = {c: f[f"{c}/combined"][()] for c in ("mueller", "mueller_full_sum", "full_sum_wrong_sign")}
sv = {}
for c in ("mueller", "mueller_full_sum"):
    with h5py.File(runs / f"{c}_k16_b16" / "maps.h5") as f:
        sv[c] = f["map"][()]
d_sv = sv["mueller_full_sum"] - sv["mueller"]
for label, d_ref in (("reference", r["mueller_full_sum"] - r["mueller"]),
                     ("wrong sign", r["full_sum_wrong_sign"] - r["mueller"])):
    for s in range(d_sv.shape[0]):
        out = []
        for k in range(3):
            v = np.isfinite(d_sv[s, k]) & np.isfinite(d_ref[s, k])
            out.append(np.abs(d_sv[s, k][v] - d_ref[s, k][v]).max() / np.abs(d_ref[s, k][v]).max())
        print(f"leak SV vs {label:10s} sky{s} IQU " + " ".join(f"{x:.2e}" for x in out))
