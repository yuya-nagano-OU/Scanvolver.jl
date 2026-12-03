"""Claude (2026-12-03): the same Scanvolver-vs-reference errors with two normalisations.

    python -I normalisation.py LABEL=RUN_DIR:REF_H5:REF_DATASET ...

Per sky and Stokes k: e_k = max |m_k - ref_k| (absolute). Prints, max over skies,
e_k / max|ref_k| (what compare_otf.py and the HWP comparisons use) and e_k / max|ref_T|,
and the ratio max|ref_T| / max|ref_Q|, max|ref_U|.
"""
import sys
from pathlib import Path

import h5py
import numpy as np

for item in sys.argv[1:]:
    label, spec = item.split("=", 1)
    run, ref_path, ds = spec.split(":")
    with h5py.File(Path(run) / "maps.h5") as f:
        m = f["map"][()]
    with h5py.File(ref_path) as f:
        ref = f[ds][()]
    own, by_t, ratio = np.zeros(3), np.zeros(3), np.zeros(3)
    for s in range(ref.shape[0]):
        v = np.isfinite(m[s]) & np.isfinite(ref[s])
        tmax = np.abs(ref[s, 0][v[0]]).max()
        for k in range(3):
            e = np.abs(m[s, k][v[k]] - ref[s, k][v[k]]).max()
            rmax = np.abs(ref[s, k][v[k]]).max()
            own[k], by_t[k], ratio[k] = max(own[k], e / rmax), max(by_t[k], e / tmax), max(ratio[k], tmax / rmax)
    f = lambda a: " ".join(f"{x:.2e}" for x in a)
    print(f"{label:22s} /own max: {f(own)} | /max T: {f(by_t)} | maxT/max(T,Q,U): {f(ratio)}")
