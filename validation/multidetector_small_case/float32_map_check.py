"""Map-level accuracy of the Float32 pipeline on the small case (report only).

    python -I float32_map_check.py config.toml T2B_ROOT FLOAT32_ROOT

FLOAT32_ROOT/k<kappa>_b<beta>/smoke/single_<name>.h5 are single-detector maps from
smoke_single_detector.jl run with precision = "Float32". Each is compared with
  the ducc0 reference with epsilon 1e-12 (T2B_ROOT/reference_eps1e-12): total error;
  the Float64 map of the same setting (T2B_ROOT/k<kappa>_b<beta>/smoke): the part
  due to Float32 alone.
Error per Stokes: max|m - m_ref| / max|m_ref| over pixels valid in both, maximised
over skies and detectors. Masks are compared element by element. No threshold is
applied: the accuracy Float32 maps need is not decided yet (Codex review of f1a7a4e).
Writes float32_map_check.json in FLOAT32_ROOT.
"""

import json
import re
import sys
import tomllib
from pathlib import Path

import h5py
import numpy as np

config_path, t2b_root, f32_root = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
cfg = tomllib.loads(Path(config_path).read_text())
names = [d["name"] for d in cfg["detector"]]
with h5py.File(t2b_root / "reference_eps1e-12" / "t2b_reference.h5") as f:
    reference = {n: f["single"][i] for i, n in enumerate(names)}


def single(directory, name):
    return h5py.File(directory / "smoke" / f"single_{name}.h5")["map"][()][:, 0]   # (sky, IQU, pixel)


def error(x, y):
    fx, fy = np.isfinite(x), np.isfinite(y)
    valid = fx.all(axis=(0, 1)) & fy.all(axis=(0, 1))
    per = {}
    for q, stokes in enumerate("IQU"):
        per[stokes] = float(max(np.abs(x[s, q, valid] - y[s, q, valid]).max() / np.abs(y[s, q, valid]).max()
                                for s in range(y.shape[0])))
    return per, bool(np.array_equal(fx, fy))


result = {}
for path in sorted(f32_root.glob("k*_b*")):
    if not re.fullmatch(r"k\d+_b\d+", path.name):
        continue
    row = {}
    for name in names:
        x = single(path, name).astype(np.float64)
        total, masks_ref = error(x, reference[name])
        precision_only, masks_64 = error(x, single(t2b_root / path.name, name))
        row[name] = dict(vs_reference=total, vs_float64_same_setting=precision_only,
                         masks_equal_reference=masks_ref, masks_equal_float64=masks_64)
    result[path.name] = row
    for name in names:
        r = row[name]
        print(f"{path.name} {name}: vs reference " +
              " ".join(f"{k} {v:.2e}" for k, v in r["vs_reference"].items()) +
              " | vs Float64 " + " ".join(f"{k} {v:.2e}" for k, v in r["vs_float64_same_setting"].items()) +
              f" | masks {r['masks_equal_reference']}/{r['masks_equal_float64']}")
(f32_root / "float32_map_check.json").write_text(json.dumps(result, indent=2))
