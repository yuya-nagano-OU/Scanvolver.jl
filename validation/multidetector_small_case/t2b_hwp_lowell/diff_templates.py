"""Claude T2b-HWP l<2 check: shape of the Scanvolver - reference difference maps.

    python -I diff_templates.py REFERENCE_H5 RUNS_DIR CASE...

Per case, sky and Stokes: least-squares fit of the difference on [1, n_x, n_y, n_z] over
pixels finite in both; prints the coefficients relative to max|m_ref| and the RMS of the
residual relative to max|m_ref| (and the raw RMS for comparison).
"""
import sys
from pathlib import Path

import h5py
import healpy as hp
import numpy as np

ref_path, runs, *cases = sys.argv[1:]
with h5py.File(ref_path) as f:
    refs = {c: f[f"{c}/combined"][()] for c in f}
for case in cases:
    with h5py.File(Path(runs) / f"{case}_k16_b16" / "maps.h5") as f:
        m = f["map"][()]
    ref = refs[case]
    nside = hp.npix2nside(ref.shape[-1])
    n = np.array(hp.pix2vec(nside, np.arange(ref.shape[-1])))
    for s in range(ref.shape[0]):
        for k, name in enumerate("IQU"):
            v = np.isfinite(m[s, k]) & np.isfinite(ref[s, k])
            d = m[s, k][v] - ref[s, k][v]
            a = np.column_stack([np.ones(v.sum()), n[0][v], n[1][v], n[2][v]])
            coef, *_ = np.linalg.lstsq(a, d, rcond=None)
            res = d - a @ coef
            scale = np.abs(ref[s, k][v]).max()
            print(f"{case:18s} sky{s} {name}  raw rms {np.sqrt(np.mean(d**2))/scale:.2e}  max {np.abs(d).max()/scale:.2e}  "
                  f"fit [1,x,y,z] {' '.join(f'{c/scale:+.2e}' for c in coef)}  residual rms {np.sqrt(np.mean(res**2))/scale:.2e}")
