"""T2b-HWP comparison: GPU on-the-fly HWP maps vs the litebird_sim MuellerConvolver reference.

    python -I t2b_hwp_compare.py config.toml REFERENCE_DIR RUNS_DIR

Preconditions (checked first; any failure exits 1 before judging):
- the reference summary records passing eta-formula and litebird_sim-function checks;
- every run of [t2b_hwp] (cases x settings, report-only cases at the converged
  setting) exists, is complete (run_state 1, all blocks) and has the expected hits.

Expectations (each must hold, otherwise exit 1):
1. masks: every case and setting has the reference's finite-pixel mask (all skies, IQU);
2. converged: the last setting is within t2b_hwp_floor_over_max of the reference;
3. monotone: the error does not grow along the settings (unless both are below the floor);
4. fourier_ideal equals ideal (Scanvolver vs Scanvolver, same setting) within
   t2b_hwp_fourier_vs_rotating;
5. negative controls: ideal at the converged setting differs from every reference built
   with a wrong angle by more than t2b_hwp_negative_control_min.
fourier_ideal is compared with the ideal reference; report-only cases are only reported.
Error: max over sky and Stokes of max|dm| / max|m_ref| on pixels finite in both.
"""

import json
import sys
import tomllib
from pathlib import Path

import h5py
import numpy as np

config_path, reference_dir, runs_dir = sys.argv[1:]
cfg = tomllib.loads(Path(config_path).read_text())
h, tol = cfg["t2b_hwp"], cfg["tolerance"]
ref_dir, runs = Path(reference_dir), Path(runs_dir)
expected_hits = int(sum(round(d["duration_s"] * cfg["scan"]["sampling_rate_hz"]) for d in cfg["detector"]))
settings = [tuple(s) for s in h["settings"]]
converged = settings[-1]
floor = tol["t2b_hwp_floor_over_max"]


def name(case, s):
    return f"{case}_k{s[0]}_b{s[1]}"


def error(m, ref):
    valid = np.isfinite(m) & np.isfinite(ref)
    return max(float(np.abs(m[s, k][valid[s, k]] - ref[s, k][valid[s, k]]).max() / np.abs(ref[s, k][valid[s, k]]).max())
               for s in range(ref.shape[0]) for k in range(3))


# Preconditions.
problems = []
summary = json.loads((ref_dir / "t2b_hwp_reference_summary.json").read_text())
if not all(summary["passes"].values()):
    problems.append(f"reference checks did not pass: {summary['passes']}")
required = [name(c, s) for c in h["cases"] for s in settings] + [name(c, converged) for c in h["report_only_cases"]]
maps = {}
for run in required:
    path = runs / run / "maps.h5"
    if not path.exists():
        problems.append(f"missing run {run}")
        continue
    with h5py.File(path) as f:
        state, done, hits = int(f["run_state"][0]), f["block_completed"][()], int(f["hits"][()].sum())
        maps[run] = f["map"][()]
    if state != 1 or not done.all() or hits != expected_hits:
        problems.append(f"{run}: run_state {state}, blocks done {bool(done.all())}, hits {hits} (expected {expected_hits})")
if problems:
    print("preconditions failed:\n  " + "\n  ".join(problems), file=sys.stderr)
    sys.exit(1)

with h5py.File(ref_dir / "t2b_hwp_reference.h5") as f:
    refs = {c: f[f"{c}/combined"][()] for c in ("ideal", "mueller")}
    negatives = {k: f[f"negative/{k}/combined"][()] for k in f["negative"]}
ref_of = {"ideal": "ideal", "fourier_ideal": "ideal", "mueller": "mueller", "mueller_full_sum": "mueller"}

result, checks = {"errors": {}, "masks_equal": {}}, {}
for run, m in maps.items():
    ref = refs[ref_of[run.rsplit("_k", 1)[0]]]
    result["errors"][run] = error(m, ref)
    result["masks_equal"][run] = bool(np.array_equal(np.isfinite(m), np.isfinite(ref)))
checks["masks"] = all(result["masks_equal"][name(c, s)] for c in h["cases"] for s in settings)
checks["converged"] = all(result["errors"][name(c, converged)] <= floor for c in h["cases"])
checks["monotone"] = all(
    result["errors"][name(c, b)] <= result["errors"][name(c, a)] or max(result["errors"][name(c, a)], result["errors"][name(c, b)]) <= floor
    for c in h["cases"] for a, b in zip(settings, settings[1:]))
result["fourier_vs_ideal"] = {name("fourier_ideal", s): error(maps[name("fourier_ideal", s)], maps[name("ideal", s)]) for s in settings}
checks["fourier_vs_rotating"] = all(v <= tol["t2b_hwp_fourier_vs_rotating"] for v in result["fourier_vs_ideal"].values())
result["negative_controls"] = {k: error(maps[name("ideal", converged)], v) for k, v in negatives.items()}
result["negative_masks_equal"] = {k: bool(np.array_equal(np.isfinite(maps[name("ideal", converged)]), np.isfinite(v)))
                                  for k, v in negatives.items()}
checks["negative_controls_rejected"] = all(v > tol["t2b_hwp_negative_control_min"] for v in result["negative_controls"].values())
result["checks"] = checks
result["as_expected"] = all(checks.values())

for run in required:
    print(f"{run:24s} error {result['errors'][run]:.3e}  mask {'ok' if result['masks_equal'][run] else 'DIFFERS'}")
for k, v in result["fourier_vs_ideal"].items():
    print(f"{k:24s} vs ideal (Scanvolver) {v:.3e}")
for k, v in result["negative_controls"].items():
    print(f"negative {k:15s} error {v:.3e}  mask equal {result['negative_masks_equal'][k]}")
print("checks:", checks)
print("as_expected =", result["as_expected"])
(runs / "t2b_hwp_compare.json").write_text(json.dumps(result, indent=1))
sys.exit(0 if result["as_expected"] else 1)
