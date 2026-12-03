"""Claude T2b-HWP l<2 check: is the reference TOD of a pure monopole constant?

    python -I monopole_tod.py CONFIG INPUT_DIR ANGLES_DIR

A monopole a_00 convolved with any beam is the constant sqrt(4 pi) b_00 a_00 / sqrt(4 pi)
... independent of pointing; the exact constant is not assumed, only constancy.
Reports, per detector: litebird_sim MuellerConvolver(ideal) and a bare ducc0
Interpolator (T only, kmax = bnmax), (max - min) / mean over the first 200000 samples,
and the mean / (a_00 b_00).
"""
import sys
import tomllib
from pathlib import Path

import h5py
import numpy as np
from ducc0.totalconvolve import Interpolator
from litebird_sim.mueller_convolver import MuellerConvolver

cfg = tomllib.loads(Path(sys.argv[1]).read_text())
inputs, angles = Path(sys.argv[2]), Path(sys.argv[3])
lmax, bnmax = cfg["harmonics"]["lmax"], cfg["harmonics"]["bnmax"]
eps = cfg["tolerance"]["t2b_hwp_reference_epsilon"]
with h5py.File(inputs / "sky_alm.h5") as f:
    sky = f["alm_teb"][0]
with h5py.File(inputs / "beam_alm.h5") as f:
    beams = f["blm_teb_mmax"][()]
mono = np.zeros_like(sky)
mono[0, 0] = sky[0, 0]
for d, det in enumerate(cfg["detector"]):
    with h5py.File(angles / f"hwp_angles_{det['name']}.h5") as f:
        theta, phi, psi, eta = (f[k][:200000] for k in ("theta", "phi", "psi", "eta"))
    ptg = np.ascontiguousarray(np.column_stack([theta, np.mod(phi, 2 * np.pi), psi]))
    mc = MuellerConvolver(slm=mono, blm=beams[d], mueller=np.diag([1.0, 1, -1, -1]), lmax=lmax, kmax=bnmax,
                          single_precision=False, epsilon=eps, nthreads=16).signal(ptg=ptg, alpha=np.ascontiguousarray(eta), strict_typing=True)
    it = Interpolator(sky=np.ascontiguousarray(mono[0:1]), beam=np.ascontiguousarray(beams[d][0:1]), separate=False,
                      lmax=lmax, kmax=bnmax, epsilon=eps, nthreads=16).interpol(ptg)[0]
    for name, x in (("MuellerConvolver", mc), ("Interpolator", it)):
        print(f"{det['name']} {name:16s} (max-min)/mean {(x.max() - x.min()) / x.mean():.2e}  "
              f"mean/(a00 b00) {x.mean() / (sky[0, 0].real * beams[d][0, 0].real):.15f}")
