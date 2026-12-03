"""Claude T2b l<2 check: where does Scanvolver's monopole error enter?

    python -I monopole_rhs_check.py INPUT_DIR OTF_SPEC_DIR

Monopole-only sky and an isotropic beam (b_00 only). The exact right-hand side per
pixel is c * weight_sum (T) and c * weight_sum * h2 (spin 2), c = a_00 b_00; the
solve cannot fix a wrong right-hand side. Prints the right-hand-side errors, whether
the per-pixel error is a function of the ring (theta) only, and its correlation with hits.
"""
import sys
from pathlib import Path

import h5py
import healpy as hp
import numpy as np

inputs, run = Path(sys.argv[1]), Path(sys.argv[2])
with h5py.File(inputs / "sky_alm.h5") as f:
    a00 = f["alm_teb"][:, 0, 0].real
with h5py.File(inputs / "beam_alm.h5") as f:
    b00 = f["blm_teb_mmax"][0, 0, 0].real
with h5py.File(run / "maps.h5") as f:
    rhs, ws, h2, hits = f["weighted_rhs"][()], f["weight_sum"][()], f["h2"][()], f["hits"][()].sum(axis=0)
nside = hp.npix2nside(ws.size)
seen = ws > 0
for s in range(rhs.shape[0]):                       # weighted_rhs axes: sky, spin (0, 2), pixel
    c = a00[s] * b00
    scale = (c * ws[seen]).max()
    print(f"sky{s}: T rhs max|err| / max {np.abs(rhs[s, 0][seen] - c * ws[seen]).max() / scale:.2e}, "
          f"spin-2 rhs {np.abs(rhs[s, 1][seen] - c * ws[seen] * h2[seen]).max() / scale:.2e}")
c = a00[0] * b00
e = rhs[0, 0][seen].real / ws[seen] / c - 1
theta = hp.pix2ang(nside, np.arange(ws.size))[0][seen]
within = [np.std(e[theta == t]) for t in np.unique(theta) if np.sum(theta == t) > 3]
means = [np.mean(e[theta == t]) for t in np.unique(theta) if np.sum(theta == t) > 3]
print(f"per-pixel mean response - 1: mean {e.mean():.2e}, std {e.std():.2e}, max |.| {np.abs(e).max():.2e}")
print(f"std within rings: median {np.median(within):.2e}; std of ring means {np.std(means):.2e}")
print(f"correlation with hits: {np.corrcoef(e, hits[seen])[0, 1]:.2f}")
