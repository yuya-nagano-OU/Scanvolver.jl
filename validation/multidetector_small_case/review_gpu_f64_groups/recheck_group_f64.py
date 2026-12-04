"""Claude (2026-12-03): independent recheck of Codex's Float64 group sums (6fa6e9b).

    python -I recheck_group_f64.py OUT_JSON CODEX_CASE_DIR [MY_D2048_DIR]

CODEX_CASE_DIR holds baseline_f64_grouped/, baseline_f32_individual/, baseline_f32_grouped/
(code 1bbe5d6) and candidate_f32_grouped/ (the fix), each with maps.h5, config.toml and
measurement.toml. Same definitions as review_gpu_f32/f32_error_vs_hits.py: per Stokes,
RMS(m - m64) / RMS(m64) over valid pixels, max over skies; the same for grouped - individual
(divided by RMS(m64)), overall and by hit-count quartile; plus max|d| / max|m64|.
Checks: masks, summed hits and weight sums equal; the candidate's precision records.
MY_D2048_DIR (optional): my 2048-detector run of the Float32 review (f64_grouped/,
f32_individual/, f32_grouped/, code 2ef4c5d, inputs before the 2026-12-03 repair), to check
that Codex's case is the same detector set and that its baselines reproduce mine.
"""
import json
import sys
import tomllib
from pathlib import Path

import h5py
import numpy as np

out_json, case, *mine = sys.argv[1:]
case = Path(case)
V = {"f64": "baseline_f64_grouped", "ind": "baseline_f32_individual",
     "old": "baseline_f32_grouped", "new": "candidate_f32_grouped"}
text = lambda x: x.decode() if isinstance(x, bytes) else str(x)
maps, hits, wsum, attrs, cfgs = {}, {}, {}, {}, {}
for k, v in V.items():
    with h5py.File(case / v / "maps.h5") as f:
        maps[k] = f["map"][()].astype(np.float64)
        hits[k] = f["hits"][()].sum(axis=0)
        wsum[k] = f["weight_sum"][()]
        attrs[k] = {a: text(f.attrs[a]) for a in ("precision", "group_moment_precision") if a in f.attrs}
        prov = tomllib.loads(text(f.attrs["provenance_toml"]))
        attrs[k]["group_moment_accumulation"] = prov["settings"].get("group_moment_accumulation", "absent")
    cfg = tomllib.loads((case / v / "config.toml").read_text())
    cfg["convolution"].pop("precision")
    cfgs[k] = cfg
    attrs[k]["source_root"] = tomllib.loads((case / v / "measurement.toml").read_text())["source_root"]

out = {"attrs": attrs}
ref = maps["f64"]
valid = np.all(np.isfinite(ref), axis=(0, 1))
out["checks"] = dict(
    configs_equal=all(cfgs[k] == cfgs["f64"] for k in V),
    masks_equal=all(np.array_equal(np.isfinite(maps[k]), np.isfinite(ref)) for k in V),
    hits_equal=all(np.array_equal(hits[k], hits["f64"]) for k in V),
    weight_sums_equal=all(np.array_equal(wsum[k], wsum["f64"]) for k in V),
    valid_pixels=int(valid.sum()), detectors=len(cfgs["f64"]["detector"]),
    median_hits=float(np.median(hits["f64"][valid])))
scale = np.sqrt(np.mean(ref[:, :, valid] ** 2, axis=2))       # sky x IQU
peak = np.max(np.abs(ref[:, :, valid]), axis=2)
q = np.quantile(hits["f64"][valid], [0, 0.25, 0.5, 0.75, 1])
bins = [valid & (hits["f64"] >= lo) & ((hits["f64"] < hi) if i < 3 else (hits["f64"] <= hi))
        for i, (lo, hi) in enumerate(zip(q, q[1:]))]


def stats(d):
    return dict(
        rms=[float(np.max(np.sqrt(np.mean(d[:, k, valid] ** 2, axis=1)) / scale[:, k])) for k in range(3)],
        max_over_max=[float(np.max(np.max(np.abs(d[:, k, valid]), axis=1) / peak[:, k])) for k in range(3)],
        rms_by_hit_quartile=[[float(np.max(np.sqrt(np.mean(d[:, k, b] ** 2, axis=1)) / scale[:, k])) for b in bins]
                             for k in range(3)])


for k in ("ind", "old", "new"):
    out[f"{V[k]}_minus_f64"] = stats(maps[k] - ref)
out["old_grouped_minus_individual"] = stats(maps["old"] - maps["ind"])
out["new_grouped_minus_individual"] = stats(maps["new"] - maps["ind"])
out["new_minus_old_grouped"] = stats(maps["new"] - maps["old"])

if mine:
    my = Path(mine[0])
    my_cfg = tomllib.loads((my / "f64_grouped" / "config.toml").read_text())
    my_cfg["convolution"].pop("precision", None)
    det_keys = sorted({key for d in cfgs["f64"]["detector"] for key in d})
    same = [all(a.get(key) == b.get(key) for key in det_keys)
            for a, b in zip(cfgs["f64"]["detector"], my_cfg["detector"])]
    cross = dict(detectors_equal=len(my_cfg["detector"]) == len(cfgs["f64"]["detector"]) and all(same))
    for mk, ck in (("f64_grouped", "f64"), ("f32_individual", "ind"), ("f32_grouped", "old")):
        with h5py.File(my / mk / "maps.h5") as f:
            m = f["map"][()].astype(np.float64)
            h = f["hits"][()].sum(axis=0)
        cross[f"{mk}_hits_equal"] = bool(np.array_equal(h, hits[ck]))
        cross[f"{mk}_vs_codex_{V[ck]}"] = stats(m - maps[ck])["max_over_max"]
    out["cross_check_with_my_2048_run"] = cross

Path(out_json).write_text(json.dumps(out, indent=1))
print(json.dumps(out["checks"]), json.dumps(out["attrs"]))
for key in ("baseline_f32_individual_minus_f64", "baseline_f32_grouped_minus_f64", "candidate_f32_grouped_minus_f64",
            "old_grouped_minus_individual", "new_grouped_minus_individual", "new_minus_old_grouped"):
    s = out[key]
    print(f"{key:36s} rms IQU " + " ".join(f"{x:.2e}" for x in s["rms"]) +
          " | max/max IQU " + " ".join(f"{x:.2e}" for x in s["max_over_max"]))
for key in ("old_grouped_minus_individual", "new_grouped_minus_individual"):
    for k in (1, 2):
        print(f"{key:36s} {'IQU'[k]} rms by hit quartile " + " ".join(f"{x:.2e}" for x in out[key]["rms_by_hit_quartile"][k]))
if mine:
    print(json.dumps(out["cross_check_with_my_2048_run"]))
