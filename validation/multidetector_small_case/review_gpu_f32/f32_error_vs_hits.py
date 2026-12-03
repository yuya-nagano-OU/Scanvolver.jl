"""Claude review of the Float32 study: where in the map does the Float32 error sit?

    python -I f32_error_vs_hits.py OUT_JSON CASE_DIR...

Each CASE_DIR holds f64_grouped/, f32_grouped/, f32_individual/ with maps.h5
(map: sky x IQU x pixel, hits: detector x pixel, summed here). Pixels are split into hit-count quartiles;
per quartile and Stokes: RMS(m32 - m64) / RMS(m64 over all valid pixels), max over skies.
Also the T, Q, U split of the overall RMS ratio and the median hits per pixel.
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

out_json, *cases = sys.argv[1:]
result = {}
for case in map(Path, cases):
    maps, hits = {}, None
    for v in ("f64_grouped", "f32_grouped", "f32_individual"):
        with h5py.File(case / v / "maps.h5") as f:
            maps[v] = f["map"][()].astype(np.float64)
            h = f["hits"][()].sum(axis=0)              # detector x pixel -> pixel
        hits = h if hits is None else hits
        assert np.array_equal(h, hits)
    ref = maps["f64_grouped"]
    valid = np.all(np.isfinite(ref), axis=(0, 1))
    q = np.quantile(hits[valid], [0, 0.25, 0.5, 0.75, 1])
    bins = [valid & (hits >= lo) & ((hits < hi) if i < 3 else (hits <= hi)) for i, (lo, hi) in enumerate(zip(q, q[1:]))]
    entry = dict(median_hits=float(np.median(hits[valid])), hit_quartile_edges=q.tolist())
    for v in ("f32_grouped", "f32_individual"):
        d = maps[v] - ref
        scale = np.sqrt(np.mean(ref[:, :, valid] ** 2, axis=2))         # sky x IQU
        entry[v] = dict(
            overall=[float(np.max(np.sqrt(np.mean(d[:, k, valid] ** 2, axis=1)) / scale[:, k])) for k in range(3)],
            by_hit_quartile=[[float(np.max(np.sqrt(np.mean(d[:, k, b] ** 2, axis=1)) / scale[:, k])) for b in bins]
                             for k in range(3)])
    d = maps["f32_grouped"] - maps["f32_individual"]
    scale = np.sqrt(np.mean(ref[:, :, valid] ** 2, axis=2))
    entry["grouped_minus_individual"] = dict(
        overall=[float(np.max(np.sqrt(np.mean(d[:, k, valid] ** 2, axis=1)) / scale[:, k])) for k in range(3)],
        by_hit_quartile=[[float(np.max(np.sqrt(np.mean(d[:, k, b] ** 2, axis=1)) / scale[:, k])) for b in bins]
                         for k in range(3)])
    result[str(case)] = entry
    print(case)
    print(f"  median hits {entry['median_hits']:.0f}, quartile edges {', '.join(f'{x:.0f}' for x in q)}")
    for v in ("f32_individual", "f32_grouped", "grouped_minus_individual"):
        print(f"  {v:25s} IQU overall " + " ".join(f"{x:.2e}" for x in entry[v]["overall"]))
        for k, name in enumerate("IQU"):
            print(f"  {'':25s} {name} by hit quartile " + " ".join(f"{x:.2e}" for x in entry[v]["by_hit_quartile"][k]))
Path(out_json).write_text(json.dumps(result, indent=1))
