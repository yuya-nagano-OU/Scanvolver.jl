"""Subpixel diagnostic: exact vs pixel-centre jitter variance in the brightest pixels.

For single-detector T-only maps (2x2) of A and B (every seed: 2 x n detector
realizations), compare sum(exact^2), sum(linear-centre^2) and the SBM centre
variance over the top-K pixels ranked by the SBM variance. The linear-centre
map is an exact Gaussian draw from the SBM covariance, so linear/SBM is the
null control; exact/linear (same offsets) measures the actual-position
variance relative to the pixel-centre model in those pixels.
Also reports the fraction of the low-ell (2-30, 2-200) band power of the SBM
expectation carried by the top-K pixels.
"""
import json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "8")
from pathlib import Path
import h5py, healpy as hp, numpy as np
from i2p_estimators import solve

prior = Path(sys.argv[1]); out = Path(sys.argv[2]); runs = [Path(p) for p in sys.argv[3:]]
with h5py.File(prior / "hmaps.h5") as f:
    hits = f["hits"][:]; pairs = [tuple(int(v) for v in r) for r in f["pairs"][:]]
    h = lambda k: (f["real"][pairs.index(k)] + 1j * f["imag"][pairs.index(k)]) / hits
    h2, h4 = h((2, 4)), h((4, 8))
with h5py.File(prior / "lmax1200/sbm_predictions.h5") as p:
    V = p["temperature_only"]["2"]["variance_qu"][:].sum(0)
order = np.argsort(V)[::-1]
Ks = [10, 30, 100, 300, 1000, 3000, 10000, 100000, len(V)]
S = np.array([1, -1, -1.])[:, None]
ex2, li2 = [], []
for run in runs:
    with h5py.File(run / "pair_tod_rhs.h5") as f:
        for det, sign in (("A", 1), ("B", S)):
            for i in range(f[f"{det}/actual"].shape[0]):
                e = solve(f[f"{det}/actual"][i][0] * sign / hits, h2, h4, 2)
                l = solve(f[f"{det}/linear_center"][i][0] * sign / hits, h2, h4, 2)
                ex2.append((e ** 2).sum(0)[order]); li2.append((l ** 2).sum(0)[order])
ex2 = np.array(ex2); li2 = np.array(li2); Vs = V[order]
res = dict(realizations=len(ex2), rows=[])
rng = np.random.default_rng(1)
for K in Ks:
    ce, cl, cv = ex2[:, :K].sum(1), li2[:, :K].sum(1), Vs[:K].sum()
    boot = rng.integers(0, len(ce), (2000, len(ce)))
    r_el = ce[boot].sum(1) / cl[boot].sum(1)
    row = dict(K=K, sbm_variance_share=float(cv / Vs.sum()),
               exact_over_sbm=float(ce.mean() / cv), exact_over_sbm_se=float(ce.std(ddof=1) / np.sqrt(len(ce)) / cv),
               linear_over_sbm=float(cl.mean() / cv), linear_over_sbm_se=float(cl.std(ddof=1) / np.sqrt(len(cl)) / cv),
               exact_over_linear=float(ce.sum() / cl.sum()), exact_over_linear_boot_se=float(r_el.std()))
    res["rows"].append(row)
    print(json.dumps(row), flush=True)
out.write_text(json.dumps(res, indent=2) + "\n")
