"""Claude (2026-12-08): run-to-run variation of the b7c7091 Float32 five-ring maps.

    python -I compare_reruns.py CODEX_BASE MY_MAPS OUT_JSON

CODEX_BASE: Codex's ringd_mixed_precision_20261206 (read-only): reference64, native32, mixed32,
integrated_b7c7091. MY_MAPS: rerun_a, rerun_b from map_rerun.jl (same code and settings as
integrated_b7c7091, on GPU 1). Same metric as recompute_maps.py: per ring, sky and Stokes,
rms(a - b) / rms(reference64) over the ring's pixels; the worst and the median of 315.
"""
import json
import sys
from pathlib import Path

import h5py
import healpy
import numpy as np

codex, mine, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
paths = {c: codex / c / "case" / "maps.h5" for c in ("reference64", "native32", "mixed32", "integrated_b7c7091")}
paths |= {c: mine / c / "case" / "maps.h5" for c in ("rerun_a", "rerun_b")}
rings = [1, 256, 1024, 1792, 2047]
start, count, _, _, _ = healpy.ringinfo(512, np.array(rings))
data = {}
for c, p in paths.items():
    with h5py.File(p, "r") as f:
        data[c] = {r: dict(map=f["map"][:, :, int(s):int(s + n)], hits=f["hits"][:, int(s):int(s + n)],
                           w=f["weight_sum"][int(s):int(s + n)]) for r, s, n in zip(rings, start, count)}
checks = dict(hits_equal=all(np.array_equal(data[c][r]["hits"], data["reference64"][r]["hits"])
                             for c in data for r in rings),
              weights_equal=all(np.array_equal(data[c][r]["w"], data["reference64"][r]["w"]) for c in data
                                for r in rings))


def compare(a, b):
    rows = []
    for r in rings:
        d, ref = data[a][r]["map"] - data[b][r]["map"], data["reference64"][r]["map"]
        for k in range(d.shape[0]):
            for p in range(3):
                rows.append((float(np.sqrt(np.mean(d[k, p] ** 2)) / np.sqrt(np.mean(ref[k, p] ** 2))), r, k + 1, "IQU"[p]))
    rows.sort()
    worst = rows[-1]
    bitwise = all(np.array_equal(data[a][r]["map"], data[b][r]["map"]) for r in rings)
    return dict(worst=worst[0], at=dict(ring=worst[1], sky=worst[2], stokes=worst[3]),
                median=float(np.median([x[0] for x in rows])), bitwise=bitwise,
                per_ring_worst={r: max(x[0] for x in rows if x[1] == r) for r in rings})


pairs = [("rerun_a", "rerun_b"), ("rerun_a", "integrated_b7c7091"), ("rerun_b", "integrated_b7c7091"),
         ("integrated_b7c7091", "mixed32"), ("rerun_a", "mixed32"), ("rerun_a", "reference64"),
         ("rerun_b", "reference64"), ("integrated_b7c7091", "reference64"), ("mixed32", "reference64"),
         ("native32", "reference64")]
out = dict(checks=checks, **{f"{a}_vs_{b}": compare(a, b) for a, b in pairs})
out_json.write_text(json.dumps(out, indent=1))
print(json.dumps(checks))
for k, v in out.items():
    if k != "checks":
        print(f"{k:38s} worst {v['worst']:.3e} {v['at']} median {v['median']:.2e} bitwise {v['bitwise']} | "
              + " ".join(f"{r}:{x:.1e}" for r, x in v["per_ring_worst"].items()))
