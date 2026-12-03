"""Claude T2b l<2 check: Scanvolver OTF maps vs the HWP-free reference, l < 2 skies.

    python -I analyze_parts.py OUT_JSON NAME=REFERENCE_H5:OTF_DIR...

Errors are normalised by max |T_ref| (not by each Stokes' own maximum: a monopole has
no Q, U). For every spec in OTF_DIR: max |dm| / max |T_ref| per Stokes (max over skies),
and for T a least-squares fit of the difference on [1, n_x, n_y, n_z].
"""
import json
import sys
from pathlib import Path

import h5py
import healpy as hp
import numpy as np

out_json, *items = sys.argv[1:]
result = {}
for item in items:
    name, rest = item.split("=", 1)
    ref_path, otf = rest.split(":", 1)
    with h5py.File(ref_path) as f:
        ref = f["combined"][()]
    n = np.array(hp.pix2vec(hp.npix2nside(ref.shape[-1]), np.arange(ref.shape[-1])))
    for spec_dir in sorted(p for p in Path(otf).iterdir() if (p / "maps.h5").exists()):
        with h5py.File(spec_dir / "maps.h5") as f:
            m = f["map"][()]
        entry = dict(per_stokes_over_max_T=[], t_fit=[])
        for s in range(ref.shape[0]):
            v = np.isfinite(ref[s, 0]) & np.isfinite(m[s, 0])
            scale = np.abs(ref[s, 0][v]).max()
            entry["per_stokes_over_max_T"].append([float(np.abs(m[s, k][v] - ref[s, k][v]).max() / scale) for k in range(3)])
            d = m[s, 0][v] - ref[s, 0][v]
            a = np.column_stack([np.ones(v.sum()), n[0][v], n[1][v], n[2][v]])
            coef, *_ = np.linalg.lstsq(a, d, rcond=None)
            entry["t_fit"].append(dict(coef_over_max_T=(coef / scale).tolist(),
                                       residual_rms_over_max_T=float(np.sqrt(np.mean((d - a @ coef) ** 2)) / scale)))
        entry["max"] = max(max(r) for r in entry["per_stokes_over_max_T"])
        result[f"{name}/{spec_dir.name}"] = entry
        e = entry["per_stokes_over_max_T"]
        f0 = entry["t_fit"][0]
        print(f"{name:10s} {spec_dir.name:18s} max {entry['max']:.2e}  sky0 IQU {' '.join(f'{x:.2e}' for x in e[0])}  "
              f"sky1 IQU {' '.join(f'{x:.2e}' for x in e[1])}  T fit sky0 {' '.join(f'{c:+.1e}' for c in f0['coef_over_max_T'])} "
              f"res {f0['residual_rms_over_max_T']:.1e}")
Path(out_json).write_text(json.dumps(result, indent=1))
