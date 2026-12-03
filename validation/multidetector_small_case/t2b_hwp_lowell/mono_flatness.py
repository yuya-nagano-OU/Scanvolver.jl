"""Claude T2b l<2 check: is a monopole-only Scanvolver map flat?

    python -I mono_flatness.py INPUT_DIR:OTF_SPEC_DIR...

The exact map of a monopole sky is T = a_00 b_00 (beam file of the first detector;
both detectors share b_00 here), Q = U = 0. Prints mean/(a_00 b_00) - 1,
(max - min)/mean of T and max |Q|, |U| / mean T for sky 0.
"""
import sys
from pathlib import Path

import h5py
import numpy as np

for item in sys.argv[1:]:
    inputs, run = map(Path, item.split(":"))
    with h5py.File(inputs / "sky_alm.h5") as f:
        a00 = f["alm_teb"][0, 0, 0].real
    with h5py.File(inputs / "beam_alm.h5") as f:
        b00 = f["blm_teb_mmax"][:, 0, 0].real
    assert np.all(b00 == b00[0])
    with h5py.File(run / "maps.h5") as f:
        m = f["map"][0]
    v = np.isfinite(m[0])
    t = m[0][v]
    print(f"{inputs.name:18s} {run.name:10s} mean/(a00 b00)-1 {t.mean() / (a00 * b00[0]) - 1:+.2e}  (max-min)/mean {(t.max() - t.min()) / t.mean():.2e}  "
          f"max|Q|/T {np.abs(m[1][v]).max() / t.mean():.2e}  max|U|/T {np.abs(m[2][v]).max() / t.mean():.2e}")
