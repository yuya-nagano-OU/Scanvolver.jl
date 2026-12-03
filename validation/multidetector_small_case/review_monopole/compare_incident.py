"""Claude's reproduction of the monopole incident (2026-12-03): map and RHS comparison.

    python -I compare_incident.py ORIGINAL_RUN INJECTED_RUN CONSISTENT_RUN

ORIGINAL_RUN: the 2026-12-02 run on the contaminated inputs (maps.h5 folder).
Prints, for map (T, Q, U) and weighted_rhs, max |a - b| / max |b| of
  injected vs original   (should be round-off: the one coefficient explains the run)
  consistent vs original (the size of the incident)
"""
import sys
from pathlib import Path

import h5py
import numpy as np

orig, inj, cons = (Path(p) / "maps.h5" for p in sys.argv[1:])


def load(p):
    with h5py.File(p) as f:
        return {k: f[k][()] for k in ("map", "weighted_rhs", "hits")}


o, i, c = load(orig), load(inj), load(cons)
for label, a in (("injected  vs original", i), ("consistent vs original", c)):
    assert np.array_equal(a["hits"], o["hits"])
    m, mo = a["map"], o["map"]
    v = np.isfinite(m) & np.isfinite(mo)
    assert np.array_equal(np.isfinite(m), np.isfinite(mo))
    t = np.abs(mo[:, 0][v[:, 0]]).max()
    per = [np.abs(m[:, k][v[:, k]] - mo[:, k][v[:, k]]).max() / t for k in range(3)]
    rhs = np.abs(a["weighted_rhs"] - o["weighted_rhs"]).max() / np.abs(o["weighted_rhs"]).max()
    print(f"{label}: map max|diff|/max|T| T {per[0]:.2e} Q {per[1]:.2e} U {per[2]:.2e}; rhs {rhs:.2e}; masks and hits equal")
