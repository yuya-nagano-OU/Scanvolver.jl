"""Claude (2026-12-04): the planner's choice against the defaults and Codex's study settings.

    python -I compare_variants.py OUT_JSON CASE_DIR F64_REFERENCE_DIR CODEX_FIXED_DIR

CASE_DIR holds default/, study/, auto/ from auto_vs_default.jl (code 379a688, Float32, grouped).
F64_REFERENCE_DIR: Codex's baseline_f64_grouped run of the same case (same inputs and detectors).
CODEX_FIXED_DIR: Codex's candidate_f32_grouped run (6fa6e9b, Codex's study settings), which the
`study` variant repeats with the planner branch.
Per variant: options, wall time, planning time, blocks; RMS(m - m64) / RMS(m64) and
max|m - m64| / max|m64| per Stokes, max over skies. Pairs: auto - default, study - Codex's run
(max|d| / max|m64|). Checks: configs (without precision), masks, summed hits and weight sums equal.
"""
import json
import sys
import tomllib
from pathlib import Path

import h5py
import numpy as np

out_json, case, ref_dir, codex_dir = sys.argv[1:]
case, ref_dir, codex_dir = Path(case), Path(ref_dir), Path(codex_dir)
runs = {"default": case / "default", "study": case / "study", "auto": case / "auto",
        "f64": ref_dir, "codex_fixed": codex_dir}
maps, hits, wsum, cfgs = {}, {}, {}, {}
for k, d in runs.items():
    with h5py.File(d / "maps.h5") as f:
        maps[k] = f["map"][()].astype(np.float64)
        hits[k] = f["hits"][()].sum(axis=0)
        wsum[k] = f["weight_sum"][()]
    cfg = tomllib.loads((d / "config.toml").read_text())
    cfg["convolution"].pop("precision")
    cfgs[k] = cfg
ref = maps["f64"]
valid = np.all(np.isfinite(ref), axis=(0, 1))
scale = np.sqrt(np.mean(ref[:, :, valid] ** 2, axis=2))
peak = np.max(np.abs(ref[:, :, valid]), axis=2)
rms = lambda d: [float(np.max(np.sqrt(np.mean(d[:, k, valid] ** 2, axis=1)) / scale[:, k])) for k in range(3)]
mom = lambda d: [float(np.max(np.max(np.abs(d[:, k, valid]), axis=1) / peak[:, k])) for k in range(3)]
out = {"checks": dict(
    configs_equal={k: cfgs[k]["detector"] == cfgs["f64"]["detector"] and cfgs[k]["harmonics"] == cfgs["f64"]["harmonics"]
                   for k in runs},
    masks_equal=all(np.array_equal(np.isfinite(maps[k]), np.isfinite(ref)) for k in runs),
    hits_equal=all(np.array_equal(hits[k], hits["f64"]) for k in runs),
    weight_sums_equal=all(np.array_equal(wsum[k], wsum["f64"]) for k in runs),
    valid_pixels=int(valid.sum()))}
for k in ("default", "study", "auto"):
    m = tomllib.loads((runs[k] / "measurement.toml").read_text())
    out[k] = dict(seconds=m["elapsed_seconds"], planning_seconds=m["planning_seconds"], options=m["options"],
                  planned_blocks=m["planned_blocks"], l_tile=m["l_tile"], sky_batch_size=m["sky_batch_size"],
                  chunk_capacity=m["chunk_capacity"], estimated_peak_bytes=m["estimated_peak_bytes"],
                  device_budget_bytes=m["device_budget_bytes"],
                  timing={t: m["timing_seconds"][t] for t in ("geometry", "moments", "operators", "moment_grouping")
                          if t in m["timing_seconds"]},
                  rms_vs_f64=rms(maps[k] - ref), max_over_max_vs_f64=mom(maps[k] - ref))
out["auto_minus_default_max_over_max"] = mom(maps["auto"] - maps["default"])
out["study_minus_codex_fixed_max_over_max"] = mom(maps["study"] - maps["codex_fixed"])
out["study_equals_codex_fixed_bitwise"] = bool(np.array_equal(maps["study"], maps["codex_fixed"], equal_nan=True))
Path(out_json).write_text(json.dumps(out, indent=1))
print(json.dumps(out["checks"]))
for k in ("default", "study", "auto"):
    e = out[k]
    print(f"{k:8s} {e['seconds']:7.1f} s (plan {e['planning_seconds']:.1f} s) blocks {e['planned_blocks']:5d} "
          f"l_tile {e['l_tile']:3d} sky {e['sky_batch_size']} chunk {e['chunk_capacity']} | rms vs f64 IQU "
          + " ".join(f"{x:.2e}" for x in e["rms_vs_f64"]) + " | timing " + json.dumps(e["timing"]))
print("auto - default max/max", out["auto_minus_default_max_over_max"])
print("study - codex fixed max/max", out["study_minus_codex_fixed_max_over_max"], "bitwise", out["study_equals_codex_fixed_bitwise"])
