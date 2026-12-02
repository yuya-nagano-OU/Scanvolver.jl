"""T2b: compare Scanvolver maps at several (kappa, beta_order) with the ducc0 reference.

    python -I t2b_compare.py config.toml T2B_ROOT

Reads T2B_ROOT/reference/ (t2b_reference.h5 and its summary JSON), optionally
T2B_ROOT/reference_eps1e-12/ (a tighter ducc0 epsilon, to measure the reference
error), and the settings T2B_ROOT/k<kappa>_b<beta>/ (smoke/single_<name>.h5 for the
single-detector maps, t2a/t2a_maps.h5 `distinct_route_a` for the combined map).

Preconditions, checked before any number is judged (Codex review of de2af89):
  every reference used reports a passing litebird_sim function check;
  every setting required by [t2b] in the config (the kappa series, the beta_order
  series, their converged corner) and by [convolution] (the base) is present with
  all its files, and each series has at least min_series_points points.
Directories that are not required are listed but not judged.

Error e(s) = max over maps, skies and Stokes of max|m - m_ref| / max|m_ref| on pixels
valid in both. Truncation estimate t(s) = the same metric between setting s and the
converged corner C. Criteria:
  masks      every map of every required setting has the reference mask, element by element;
  converged  e(C) <= floor;
  bounded    e(s) <= factor * t(s) + floor for every required setting;
  monotone   e does not grow along either series, unless both values are <= floor.
Writes t2b_summary.json next to the settings; exits 1 if a precondition or a
criterion fails.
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
tol, plan = cfg["tolerance"], cfg["t2b"]
factor, floor = tol["t2b_truncation_factor"], tol["t2b_floor_over_max"]
names = [d["name"] for d in cfg["detector"]]
base = (cfg["convolution"]["kappa"], cfg["convolution"]["beta_order"])
kappa_series = [(k, plan["kappa_series_beta_order"]) for k in sorted(plan["kappa_series"])]
beta_series = [(plan["beta_order_series_kappa"], b) for b in sorted(plan["beta_order_series"])]
converged = (max(plan["kappa_series"]), max(plan["beta_order_series"]))
if converged != (plan["beta_order_series_kappa"], plan["kappa_series_beta_order"]):
    raise SystemExit(f"config: the two series must meet at their maxima, got {converged}")
required = sorted(set(kappa_series) | set(beta_series) | {base})


def setting_files(key):
    path = root / f"k{key[0]}_b{key[1]}"
    return [path / "t2a" / "t2a_maps.h5"] + [path / "smoke" / f"single_{n}.h5" for n in names]


def reference_ok(directory):
    summary = directory / "t2b_reference_summary.json"
    return (directory / "t2b_reference.h5").exists() and summary.exists() and \
        json.loads(summary.read_text()).get("litebird_sim_function_pass") is True


present = {tuple(map(int, re.fullmatch(r"k(\d+)_b(\d+)", p.name).groups()))
           for p in root.glob("k*_b*") if re.fullmatch(r"k(\d+)_b(\d+)", p.name)}
missing = [f"k{k[0]}_b{k[1]}" for k in required if not all(f.exists() for f in setting_files(k))]
tight_dir = root / "reference_eps1e-12"
preconditions = dict(
    reference_litebird_sim_check=reference_ok(root / "reference"),
    tight_reference_litebird_sim_check=(not tight_dir.exists()) or reference_ok(tight_dir),
    required_settings_present=not missing,
    series_long_enough=min(len(kappa_series), len(beta_series)) >= plan["min_series_points"],
)
summary = dict(factor=factor, floor=floor, base=list(base), converged=list(converged),
               required=[f"k{k[0]}_b{k[1]}" for k in required], missing=missing,
               not_judged=sorted(f"k{k[0]}_b{k[1]}" for k in present - set(required)),
               preconditions=preconditions)
if not all(preconditions.values()):
    summary["all_pass"] = False
    (root / "t2b_summary.json").write_text(json.dumps(summary, indent=2))
    print("t2b_compare: preconditions failed:", preconditions, "missing:", missing, file=sys.stderr)
    sys.exit(1)


def load_reference(path):
    with h5py.File(path) as f:
        return {"combined": f["combined"][()], **{n: f["single"][i] for i, n in enumerate(names)}}


def load_setting(key):
    files = setting_files(key)
    maps = {"combined": h5py.File(files[0])["distinct_route_a"][()]}
    for n, path in zip(names, files[1:]):
        maps[n] = h5py.File(path)["map"][()][:, 0]   # (sky, IQU, pixel)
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
settings = {key: load_setting(key) for key in required}
rows = {}
for key, maps in settings.items():
    e, detail, masks = error(maps, reference)
    t, _, _ = error(maps, settings[converged])
    rows[key] = dict(kappa=key[0], beta_order=key[1], error=e, truncation_estimate=t,
                     masks_equal=masks, bounded=e <= factor * t + floor, detail=detail)

reference_error = None
if tight_dir.exists():
    tight_maps = load_reference(tight_dir / "t2b_reference.h5")
    reference_error = error(reference, tight_maps)[0]
    for key, maps in settings.items():
        rows[key]["error_vs_eps1e12_reference"] = error(maps, tight_maps)[0]


def monotone(series):
    errors = [rows[k]["error"] for k in series]
    return all(b <= a or (a <= floor and b <= floor) for a, b in zip(errors, errors[1:]))


criteria = dict(
    masks=all(r["masks_equal"] for r in rows.values()),
    converged=rows[converged]["error"] <= floor,
    bounded=all(r["bounded"] for r in rows.values()),
    monotone_kappa=monotone(kappa_series),
    monotone_beta_order=monotone(beta_series),
)
summary.update(
    reference_error_eps1e10_vs_eps1e12=reference_error, criteria=criteria,
    all_pass=all(criteria.values()),
    kappa_series=[list(k) for k in kappa_series], beta_order_series=[list(k) for k in beta_series],
    settings={f"k{k[0]}_b{k[1]}": r for k, r in sorted(rows.items())},
)
(root / "t2b_summary.json").write_text(json.dumps(summary, indent=2))

print(f"preconditions: {preconditions}; not judged: {summary['not_judged']}")
print(f"reference error (eps 1e-10 vs 1e-12): {reference_error}")
print(f"{'setting':>10} {'error':>10} {'trunc est':>10} {'vs 1e-12':>10} masks bounded")
for key in kappa_series + [k for k in beta_series if k not in kappa_series] + \
        [k for k in required if k not in kappa_series and k not in beta_series]:
    r = rows[key]
    tight_error = r.get("error_vs_eps1e12_reference", float("nan"))
    print(f"{'k%d_b%d' % key:>10} {r['error']:10.2e} {r['truncation_estimate']:10.2e} {tight_error:10.2e} "
          f"{r['masks_equal']!s:>5} {r['bounded']!s:>7}")
print("criteria:", criteria)
sys.exit(0 if summary["all_pass"] else 1)
