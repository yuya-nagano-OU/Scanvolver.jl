"""T2b: compare Scanvolver maps at several (kappa, beta_order) with the ducc0 reference.

    python -I t2b_compare.py config.toml T2B_ROOT

Reads T2B_ROOT/reference/t2b_reference.h5, optionally T2B_ROOT/reference_eps1e-12/
(a tighter ducc0 epsilon, to measure the reference error), and every
T2B_ROOT/k<kappa>_b<beta>/ (smoke/single_<name>.h5 for the single-detector maps,
t2a/t2a_maps.h5 `distinct_route_a` for the combined map).

Error e(s) = max over maps, skies and Stokes of max|m - m_ref| / max|m_ref| on pixels
valid in both. Truncation estimate t(s) = the same metric between setting s and the
most converged setting C = (max kappa, max beta_order). Criteria:
  masks      every map of every setting has the reference mask, element by element;
  converged  e(C) <= floor;
  bounded    e(s) <= factor * t(s) + floor for every setting;
  monotone   e does not grow along the kappa series (beta_order = max) nor along
             the beta_order series (kappa = max), unless both values are <= floor.
Writes t2b_summary.json next to the settings; exits 1 if a criterion fails.
"""

import json
import re
import sys
import tomllib
from pathlib import Path

import h5py
import numpy as np

config_path, root = sys.argv[1], Path(sys.argv[2])
cfg = tomllib.loads(Path(config_path).read_text())
tol = cfg["tolerance"]
factor, floor = tol["t2b_truncation_factor"], tol["t2b_floor_over_max"]
names = [d["name"] for d in cfg["detector"]]
base = (cfg["convolution"]["kappa"], cfg["convolution"]["beta_order"])


def load_reference(path):
    with h5py.File(path) as f:
        return {"combined": f["combined"][()], **{n: f["single"][i] for i, n in enumerate(names)}}


def load_setting(path):
    maps = {"combined": h5py.File(path / "t2a" / "t2a_maps.h5")["distinct_route_a"][()]}
    for n in names:
        maps[n] = h5py.File(path / "smoke" / f"single_{n}.h5")["map"][()][:, 0]   # (sky, IQU, pixel)
    return maps


def error(x, y):
    """Max relative error over maps, skies and Stokes; per-Stokes detail; mask agreement."""
    worst, per_stokes, masks_equal = 0.0, {}, True
    for key in y:
        fx, fy = np.isfinite(x[key]), np.isfinite(y[key])
        masks_equal &= bool(np.array_equal(fx, fy))
        valid = fx.all(axis=(0, 1)) & fy.all(axis=(0, 1))
        for s in range(y[key].shape[0]):
            for q, stokes in enumerate("IQU"):
                e = np.abs(x[key][s, q, valid] - y[key][s, q, valid]).max() / np.abs(y[key][s, q, valid]).max()
                per_stokes[f"{key}/sky{s + 1}/{stokes}"] = float(e)
                worst = max(worst, e)
    return float(worst), per_stokes, masks_equal


reference = load_reference(root / "reference" / "t2b_reference.h5")
settings = {}
for path in sorted(root.glob("k*_b*")):
    kappa, beta = map(int, re.fullmatch(r"k(\d+)_b(\d+)", path.name).groups())
    settings[(kappa, beta)] = load_setting(path)
kappa_max = max(k for k, _ in settings)
beta_max = max(b for _, b in settings)
converged = (kappa_max, beta_max)
if converged not in settings:
    raise SystemExit(f"missing the converged setting {converged}")

rows = {}
for key, maps in sorted(settings.items()):
    e, detail, masks = error(maps, reference)
    t, _, _ = error(maps, settings[converged])
    rows[key] = dict(kappa=key[0], beta_order=key[1], error=e, truncation_estimate=t,
                     masks_equal=masks, bounded=e <= factor * t + floor, detail=detail)

reference_error = None
tight = root / "reference_eps1e-12" / "t2b_reference.h5"
if tight.exists():
    tight_maps = load_reference(tight)
    reference_error = error(reference, tight_maps)[0]
    for key, maps in settings.items():
        rows[key]["error_vs_eps1e12_reference"] = error(maps, tight_maps)[0]


def monotone(series):
    errors = [rows[k]["error"] for k in series]
    return all(b <= a or (a <= floor and b <= floor) for a, b in zip(errors, errors[1:]))


kappa_series = sorted(k for k in settings if k[1] == beta_max)
beta_series = sorted((k for k in settings if k[0] == kappa_max), key=lambda k: k[1])
criteria = dict(
    masks=all(r["masks_equal"] for r in rows.values()),
    converged=rows[converged]["error"] <= floor,
    bounded=all(r["bounded"] for r in rows.values()),
    monotone_kappa=monotone(kappa_series),
    monotone_beta_order=monotone(beta_series),
)
summary = dict(
    factor=factor, floor=floor, base=list(base), converged=list(converged),
    reference_error_eps1e10_vs_eps1e12=reference_error,
    criteria=criteria, all_pass=all(criteria.values()),
    kappa_series=[list(k) for k in kappa_series], beta_order_series=[list(k) for k in beta_series],
    settings={f"k{k[0]}_b{k[1]}": r for k, r in sorted(rows.items())},
)
(root / "t2b_summary.json").write_text(json.dumps(summary, indent=2))

print(f"reference error (eps 1e-10 vs 1e-12): {reference_error}")
print(f"{'setting':>10} {'error':>10} {'trunc est':>10} {'vs 1e-12':>10} masks bounded")
for key in kappa_series + [k for k in beta_series if k not in kappa_series] + \
        [k for k in sorted(rows) if k not in kappa_series and k not in beta_series]:
    r = rows[key]
    tight_error = r.get("error_vs_eps1e12_reference", float("nan"))
    print(f"{'k%d_b%d' % key:>10} {r['error']:10.2e} {r['truncation_estimate']:10.2e} {tight_error:10.2e} "
          f"{r['masks_equal']!s:>5} {r['bounded']!s:>7}")
print("criteria:", criteria)
sys.exit(0 if summary["all_pass"] else 1)
