"""T2b-HWP-Fourier comparison: Scanvolver 0f/2f/4f tables vs t2b_hwp_fourier_reference.py.

    python -I t2b_hwp_fourier_compare.py CONFIG REFERENCE_DIR RUNS_DIR OUTPUT_JSON

Preconditions (checked first; any failure exits 1 before judging):
- the reference summary has each required check (eta_formula, rotation_self_check,
  rotation_wrong_rejected, table_formula) and each is true;
- the reference has fourier/combined, rotating/combined and all four negative controls
  (no_2f, phase_sign, transpose from "fourier"; opposite_rotation from "rotating");
- every run of [t2b_hwp_fourier] (cases x settings) exists, is complete (run_state 1,
  all blocks) and has the expected hits.

Expectations (each must hold, otherwise exit 1):
1. masks: every run has the reference's finite-pixel mask (all skies, IQU);
2. converged: at the last setting, fourier is within floor_over_max of the "fourier"
   reference, fourier_rotating and mueller of the "rotating" reference;
3. monotone: the error does not grow along the settings (unless both are below the floor);
4. fourier_rotating equals mueller (Scanvolver vs Scanvolver, same setting) within
   table_vs_rotating;
5. negative controls: at the converged setting, fourier differs from the no_2f,
   phase_sign and transpose references, and fourier_rotating from opposite_rotation,
   by more than negative_control_min.
Error: max over sky and Stokes of max|dm| / max|m_ref| on pixels finite in both.
Also reported: the error per Stokes at the converged setting.
"""

import json
import sys
import tomllib
from pathlib import Path

import h5py
import numpy as np

config_path, reference_dir, runs_dir, output_json = sys.argv[1:]
cfg = tomllib.loads(Path(config_path).read_text())
hf = cfg["t2b_hwp_fourier"]
ref_dir, runs = Path(reference_dir), Path(runs_dir)
expected_hits = int(sum(round(d["duration_s"] * cfg["scan"]["sampling_rate_hz"]) for d in cfg["detector"]))
settings = [tuple(s) for s in hf["settings"]]
converged = settings[-1]
floor = hf["floor_over_max"]
cases = hf["cases"]
ref_of = {"fourier": "fourier", "fourier_rotating": "rotating", "mueller": "rotating"}


def name(case, s):
    return f"{case}_k{s[0]}_b{s[1]}"


def per_stokes(m, ref):
    valid = np.isfinite(m) & np.isfinite(ref)
    return [max(float(np.abs(m[s, k][valid[s, k]] - ref[s, k][valid[s, k]]).max() / np.abs(ref[s, k][valid[s, k]]).max())
                for s in range(ref.shape[0])) for k in range(3)]


def error(m, ref):
    return max(per_stokes(m, ref))


REQUIRED_PASSES = ("eta_formula", "rotation_self_check", "rotation_wrong_rejected", "table_formula")
REQUIRED_NEGATIVES = {"no_2f": "fourier", "phase_sign": "fourier", "transpose": "fourier",
                      "opposite_rotation": "rotating"}

problems = []
summary = json.loads((ref_dir / "t2b_hwp_fourier_reference_summary.json").read_text())
passes = summary.get("passes", {})
for key in REQUIRED_PASSES:
    if passes.get(key) is not True:
        problems.append(f"reference check {key} missing or not passed: {passes.get(key)!r}")
with h5py.File(ref_dir / "t2b_hwp_fourier_reference.h5") as f:
    for group in ("fourier", "rotating"):
        if f"{group}/combined" not in f:
            problems.append(f"reference has no {group}/combined")
    found = {k: str(f[f"negative/{k}"].attrs.get("model", "")) for k in f["negative"]} if "negative" in f else {}
    for key, model in REQUIRED_NEGATIVES.items():
        if key not in found or f"negative/{key}/combined" not in f:
            problems.append(f"required negative control {key} missing from the reference")
        elif found[key] != model:
            problems.append(f"negative control {key} has model {found[key]!r}, expected {model!r}")
required = [name(c, s) for c in cases for s in settings]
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

with h5py.File(ref_dir / "t2b_hwp_fourier_reference.h5") as f:
    refs = {c: f[f"{c}/combined"][()] for c in ("fourier", "rotating")}
    negatives = {k: (model, f[f"negative/{k}/combined"][()]) for k, model in REQUIRED_NEGATIVES.items()}

result, checks = {"errors": {}, "errors_per_stokes": {}, "masks_equal": {}}, {}
for run, m in maps.items():
    ref = refs[ref_of[run.rsplit("_k", 1)[0]]]
    result["errors"][run] = error(m, ref)
    result["errors_per_stokes"][run] = per_stokes(m, ref)
    result["masks_equal"][run] = bool(np.array_equal(np.isfinite(m), np.isfinite(ref)))
checks["masks"] = all(result["masks_equal"].values())
checks["converged"] = all(result["errors"][name(c, converged)] <= floor for c in cases)
checks["monotone"] = all(
    result["errors"][name(c, b)] <= result["errors"][name(c, a)]
    or max(result["errors"][name(c, a)], result["errors"][name(c, b)]) <= floor
    for c in cases for a, b in zip(settings, settings[1:]))
result["table_vs_rotating"] = {name("fourier_rotating", s): error(maps[name("fourier_rotating", s)], maps[name("mueller", s)])
                               for s in settings}
checks["table_vs_rotating"] = all(v <= hf["table_vs_rotating"] for v in result["table_vs_rotating"].values())
run_of = {"fourier": "fourier", "rotating": "fourier_rotating"}
result["negative_controls"] = {k: error(maps[name(run_of[model], converged)], v) for k, (model, v) in negatives.items()}
result["negative_masks_equal"] = {k: bool(np.array_equal(np.isfinite(maps[name(run_of[model], converged)]), np.isfinite(v)))
                                  for k, (model, v) in negatives.items()}
checks["negative_controls_rejected"] = all(v > hf["negative_control_min"] for v in result["negative_controls"].values())
result["reference_negative_vs_model"] = summary.get("negative_vs_model")
result["checks"] = checks
result["as_expected"] = all(checks.values())

for run in required:
    ps = " ".join(f"{x:.2e}" for x in result["errors_per_stokes"][run])
    print(f"{run:26s} error {result['errors'][run]:.3e}  IQU {ps}  mask {'ok' if result['masks_equal'][run] else 'DIFFERS'}")
for k, v in result["table_vs_rotating"].items():
    print(f"{k:26s} vs mueller (Scanvolver) {v:.3e}")
for k, v in result["negative_controls"].items():
    print(f"negative {k:18s} error {v:.3e}  mask equal {result['negative_masks_equal'][k]}")
print("checks:", checks)
print("as_expected =", result["as_expected"])
out = Path(output_json)
if out.exists():
    raise SystemExit(f"refusing to overwrite {out}")
out.write_text(json.dumps(result, indent=1))
sys.exit(0 if result["as_expected"] else 1)
