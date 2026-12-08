"""Claude (2026-12-04): compare the DevicePlan reuse runs of one case.

    python -I reuse_compare.py OUT_JSON CASE_DIR

CASE_DIR holds base1, base2, ... (379a688) and cached1, ..., zero, partial (91a7627), each with
measurement.toml and run/maps.h5. Reference: base1. Per run: every statistics dataset compared with base1
(hits, weights, psi sums, weighted RHS, h2/h4, inverse condition): bitwise equality and
max|x - x_ref| / max|x_ref|, the map's
max|m - m_ref| / max|m_ref| per Stokes (max over skies) and whether the map is bitwise equal.
Map pairs within a version show the run-to-run spread; pairs across versions show the change.
Plan-cache counters are checked against the retained count r: requests = 9N, hits = 8r,
builds = r + 9(N - r), transient builds = 9(N - r) (one prepass and eight blocks per detector).
"""
import itertools
import json
import sys
import tomllib
from pathlib import Path

import h5py
import numpy as np

out_json, case = sys.argv[1:]
case = Path(case)
runs = sorted(p.name for p in case.iterdir() if (p / "measurement.toml").exists())
stats = ["hits", "weight_sum", "detector_psi2_sum", "detector_psi4_sum", "weighted_rhs", "h2", "h4", "inverse_condition"]
def load(name, key):
    with h5py.File(case / name / "run" / "maps.h5") as f:
        return f[key][()]
ref_map = load(runs[0], "map").astype(np.float64)
valid = np.all(np.isfinite(ref_map), axis=(0, 1))
peak = np.max(np.abs(ref_map[:, :, valid]), axis=2)
maps = {r: load(r, "map").astype(np.float64) for r in runs}
mom = lambda a, b: [float(np.max(np.max(np.abs(a[:, k, valid] - b[:, k, valid]), axis=1) / peak[:, k])) for k in range(3)]
out = {"runs": {}, "pairs": {}}
for key in stats:
    ref = load(runs[0], key)
    scale = np.nanmax(np.abs(ref)) if np.issubdtype(ref.dtype, np.number) and ref.size else 0
    for r in runs[1:]:
        x = load(r, key)
        e = out["runs"].setdefault(r, {})
        e[key + "_bitwise_equal"] = bool(np.array_equal(x, ref, equal_nan=True))
        wide = np.result_type(x.dtype, np.float64)          # keeps complex datasets complex
        e[key + "_max_rel_diff"] = float(np.nanmax(np.abs(x.astype(wide) - ref.astype(wide))) / scale) if scale else 0.0
for r in runs:
    m = tomllib.loads((case / r / "measurement.toml").read_text())
    e = out["runs"].setdefault(r, {})
    e.update(wall_seconds=m["wall_seconds"], package_root=m["package_root"], budget=m["budget"], stress=m["stress"],
             moments_seconds=m["timing_seconds"].get("moments"), geometry_seconds=m["timing_seconds"].get("geometry"),
             masks_equal=bool(np.array_equal(np.isfinite(maps[r]), np.isfinite(ref_map))))
    if "plan_cache" in m:
        c, n = m["plan_cache"], m["detectors"]
        kept = c["cached_plans"]
        e["plan_cache"] = c
        e["plan_cache_counts_consistent"] = (c["requests"] == 9 * n and c["hits"] == 8 * kept and
                                             c["builds"] == kept + 9 * (n - kept) and c["transient_builds"] == 9 * (n - kept)
                                             and c["peak_accounted_bytes"] <= c["budget_bytes"])
for a, b in itertools.combinations(runs, 2):
    out["pairs"][f"{a}-{b}"] = {"max_over_max": mom(maps[a], maps[b]), "bitwise": bool(np.array_equal(maps[a], maps[b], equal_nan=True))}
for v in ("base", "cached"):
    t = [out["runs"][r]["wall_seconds"] for r in runs if r.startswith(v) and r[len(v):].isdigit()]
    out[f"{v}_wall_seconds"] = t
    out[f"{v}_median_seconds"] = float(np.median(t)) if t else None
Path(out_json).write_text(json.dumps(out, indent=1))
print(case.name, "valid", int(valid.sum()))
for r in runs:
    e = out["runs"][r]
    flags = all(v for k, v in e.items() if k.endswith("_bitwise_equal")) if r != runs[0] else True
    c = e.get("plan_cache", {})
    print(f"  {r:9s} {e['wall_seconds']:7.2f} s  stats bitwise {flags}  masks {e['masks_equal']}  "
          + (f"cache builds {c['builds']} hits {c['hits']} transient {c['transient_builds']} kept {c['cached_plans']} "
             f"peak {c['peak_accounted_bytes']} counts ok {e['plan_cache_counts_consistent']}" if c else ""))
for k, v in out["pairs"].items():
    print(f"  {k:20s} max/max IQU " + " ".join(f"{x:.2e}" for x in v["max_over_max"]) + f"  bitwise {v['bitwise']}")
for key in stats:
    worst = max(out["runs"][r][key + "_max_rel_diff"] for r in runs[1:])
    print(f"  {key:18s} max rel diff over runs {worst:.2e}")
print("  median base", out["base_median_seconds"], "cached", out["cached_median_seconds"])
