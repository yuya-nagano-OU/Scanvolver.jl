"""Claude (2026-12-08): recompute Codex's five-ring map comparison for the b7c7091 review, read-only.

    python -I recompute_maps.py BASE OUT_JSON

BASE is Codex's ringd_mixed_precision_20261206 directory (opened read-only). Cases: reference64 (all
Float64), native32 (old Float32 ringD), mixed32 (diagnostic branch 62cdcf7), integrated_b7c7091.
For each ring in the cases' report (1, 256, 1024, 1792, 2047 at nside 512), sky (21) and Stokes (3):
relative RMS = rms(case - reference64) / rms(reference64) over the ring's pixels (healpy.ringinfo).
Also per ring over all skies and Stokes together, and checks that hits, weight sums and finite masks
agree. Pairs: each Float32 case against reference64, and integrated against mixed32.
"""
import json
import sys
import tomllib
from pathlib import Path

import h5py
import healpy
import numpy as np

base, out_json = Path(sys.argv[1]), Path(sys.argv[2])
cases = ["reference64", "native32", "mixed32", "integrated_b7c7091"]
report = tomllib.loads((base / "integrated_b7c7091" / "report.toml").read_text())
rings = report["rings"]
nside = 512
start, count, _, _, _ = healpy.ringinfo(nside, np.array(rings))
data = {c: {} for c in cases}
for c in cases:
    with h5py.File(base / c / "case" / "maps.h5", "r") as f:
        for r, s, n in zip(rings, start, count):
            sl = slice(int(s), int(s + n))
            data[c][r] = dict(map=f["map"][:, :, sl], hits=f["hits"][:, sl], w=f["weight_sum"][sl])
checks = dict(
    hits_equal=all(np.array_equal(data[c][r]["hits"], data["reference64"][r]["hits"]) for c in cases for r in rings),
    weights_equal=all(np.array_equal(data[c][r]["w"], data["reference64"][r]["w"]) for c in cases for r in rings),
    finite_all=all(bool(np.all(np.isfinite(data[c][r]["map"]))) for c in cases for r in rings),
    pixels=int(count.sum()),
)
stokes = "IQU"


def compare(a, b):
    rows, per_ring = [], {}
    for r in rings:
        x, ref = data[a][r]["map"], data[b][r]["map"]
        d = x - ref
        for k in range(x.shape[0]):
            for p in range(3):
                rows.append(dict(ring=r, sky=k + 1, stokes=stokes[p],
                                 rel_rms=float(np.sqrt(np.mean(d[k, p] ** 2)) / np.sqrt(np.mean(ref[k, p] ** 2)))))
        per_ring[r] = float(np.sqrt(np.sum(d ** 2)) / np.sqrt(np.sum(ref ** 2)))
    worst = max(rows, key=lambda e: e["rel_rms"])
    return dict(rows=len(rows), worst=worst, per_ring=per_ring, median=float(np.median([e["rel_rms"] for e in rows])))


out = dict(checks=checks, rings=rings, ring_pixels=[int(n) for n in count])
for a, b in (("native32", "reference64"), ("mixed32", "reference64"), ("integrated_b7c7091", "reference64"),
             ("integrated_b7c7091", "mixed32"), ("integrated_b7c7091", "native32")):
    out[f"{a}_vs_{b}"] = compare(a, b)
out["integrated_equals_mixed32_bitwise"] = all(np.array_equal(data["integrated_b7c7091"][r]["map"],
                                                              data["mixed32"][r]["map"]) for r in rings)
out_json.write_text(json.dumps(out, indent=1))
print(json.dumps(checks), "ring pixels", out["ring_pixels"])
for k, v in out.items():
    if isinstance(v, dict) and "worst" in v:
        w = v["worst"]
        print(f"{k:38s} worst {w['rel_rms']:.3e} (ring {w['ring']}, sky {w['sky']}, {w['stokes']}) median "
              f"{v['median']:.2e} | per ring " + " ".join(f"{r}:{x:.2e}" for r, x in v["per_ring"].items()))
print("integrated == mixed32 bitwise:", out["integrated_equals_mixed32_bitwise"])
