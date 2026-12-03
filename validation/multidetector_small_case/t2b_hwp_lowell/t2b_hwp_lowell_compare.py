"""T2b-HWP at l < 2: Scanvolver maps vs t2b_hwp_lowell_reference.py.

    python -I t2b_hwp_lowell_compare.py CONFIG REFERENCE_DIR RUNS_DIR OUTPUT_JSON

Runs: [t2b_hwp].cases at the last setting plus the report-only "mueller_full_sum",
each complete with the expected hits (checked first; exit 1 otherwise).
Must agree, within t2b_hwp_floor_over_max, with equal masks:
  ideal -> ideal, mueller -> mueller (shifted), mueller_full_sum -> mueller_full_sum.
Must differ by more than t2b_hwp_negative_control_min (the comparison can tell the
models apart): mueller_full_sum run vs the shifted reference, mueller run vs the
full-sum reference, mueller_full_sum run vs the wrong-sign leakage reference.
Error: max over sky and Stokes of max|dm| / max|m_ref| on pixels finite in both;
per-Stokes values are reported too.
"""
import json
import sys
import tomllib
from pathlib import Path

import h5py
import numpy as np

config_path, reference_dir, runs_dir, output_json = sys.argv[1:]
cfg = tomllib.loads(Path(config_path).read_text())
h, tol = cfg["t2b_hwp"], cfg["tolerance"]
ref_dir, runs = Path(reference_dir), Path(runs_dir)
expected_hits = int(sum(round(d["duration_s"] * cfg["scan"]["sampling_rate_hz"]) for d in cfg["detector"]))
k, b = h["settings"][-1]
names = list(h["cases"]) + list(h["report_only_cases"])
assert sorted(names) == ["ideal", "mueller", "mueller_full_sum"], names

problems = []
summary = json.loads((ref_dir / "t2b_hwp_lowell_reference_summary.json").read_text())
if not all(summary["passes"].values()):
    problems.append(f"reference checks did not pass: {summary['passes']}")
maps = {}
for case in names:
    path = runs / f"{case}_k{k}_b{b}" / "maps.h5"
    if not path.exists():
        problems.append(f"missing {path}")
        continue
    with h5py.File(path) as f:
        state, done, hits = int(f["run_state"][0]), f["block_completed"][()], int(f["hits"][()].sum())
        maps[case] = f["map"][()]
    if state != 1 or not done.all() or hits != expected_hits:
        problems.append(f"{case}: run_state {state}, blocks done {bool(done.all())}, hits {hits} (expected {expected_hits})")
if problems:
    print("preconditions failed:\n  " + "\n  ".join(problems), file=sys.stderr)
    sys.exit(1)
with h5py.File(ref_dir / "t2b_hwp_lowell_reference.h5") as f:
    refs = {c: f[f"{c}/combined"][()] for c in f}


def per_stokes(m, ref):
    v = np.isfinite(m) & np.isfinite(ref)
    return [[float(np.abs(m[s, q][v[s, q]] - ref[s, q][v[s, q]]).max() / np.abs(ref[s, q][v[s, q]]).max())
             for q in range(3)] for s in range(ref.shape[0])]


agree = [("ideal", "ideal"), ("mueller", "mueller"), ("mueller_full_sum", "mueller_full_sum")]
differ = [("mueller_full_sum", "mueller"), ("mueller", "mueller_full_sum"), ("mueller_full_sum", "full_sum_wrong_sign")]
result = dict(setting=[k, b], agree={}, differ={}, masks_equal={})
for run, ref in agree + differ:
    key = f"{run} vs ref {ref}"
    table = per_stokes(maps[run], refs[ref])
    entry = dict(error=max(max(r) for r in table), per_sky_IQU=table)
    (result["agree"] if (run, ref) in agree else result["differ"])[key] = entry
    result["masks_equal"][key] = bool(np.array_equal(np.isfinite(maps[run]), np.isfinite(refs[ref])))
result["reference_leak_effect_per_sky_IQU"] = per_stokes(refs["mueller_full_sum"], refs["mueller"])
checks = dict(
    agree=all(v["error"] <= tol["t2b_hwp_floor_over_max"] for v in result["agree"].values()),
    masks=all(result["masks_equal"][f"{r} vs ref {q}"] for r, q in agree),
    differ=all(v["error"] > tol["t2b_hwp_negative_control_min"] for v in result["differ"].values()),
)
result["checks"], result["as_expected"] = checks, all(checks.values())
for group in ("agree", "differ"):
    for key, v in result[group].items():
        print(f"{group:6s} {key:44s} {v['error']:.3e}  IQU(sky0) {', '.join(f'{x:.2e}' for x in v['per_sky_IQU'][0])}")
print("checks:", checks)
print("as_expected =", result["as_expected"])
Path(output_json).write_text(json.dumps(result, indent=1))
sys.exit(0 if result["as_expected"] else 1)
