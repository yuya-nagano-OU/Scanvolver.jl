"""Summarise the small-case inputs: coverage, overlap, conditioning, beta, checksums.

    python -I summarize_inputs.py config.toml INPUT_DIR

Writes input_summary.json next to the inputs. Pixels are healpy RING, 0-based.
The conditioning follows Scanvolver's ring_stokes matrix built from
h_k = <exp(i k psi)> with detector weights w_d:
    h_k(p) = sum_d w_d sum_{t in p} exp(i k psi_dt) / sum_d w_d N_dp,
and a pixel is unseen when 1/cond(M) <= rcond (2-norm condition number).
beta is the angle between a sample's beam direction and its pixel centre,
which is the beta of the residual rotation used by Scanvolver.
"""

import hashlib
import json
import sys
import tomllib
from pathlib import Path

import h5py
import healpy as hp
import numpy as np

config_path, input_dir = sys.argv[1:]
cfg = tomllib.loads(Path(config_path).read_text())
inputs = Path(input_dir)
nside = cfg["harmonics"]["nside"]
npix = hp.nside2npix(nside)
rcond = cfg["convolution"]["rcond"]
detectors = cfg["detector"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(name):
    with h5py.File(inputs / f"pointings_{name}.h5") as f:
        return f["theta"][:], f["phi"][:], f["psi"][:]


def inv_cond(weight_sum, h2_sum, h4_sum):
    out = np.zeros(npix)
    seen = weight_sum > 0
    h2 = np.where(seen, h2_sum / np.where(seen, weight_sum, 1), 0)
    h4 = np.where(seen, h4_sum / np.where(seen, weight_sum, 1), 0)
    for p in np.flatnonzero(seen):
        a, b = h2[p], h4[p]
        m = np.array([[1.0, 0.5 * np.conj(a), 0.5 * a],
                      [0.5 * a, 0.25, 0.25 * b],
                      [0.5 * np.conj(a), 0.25 * np.conj(b), 0.25]])
        c = np.linalg.cond(m)
        out[p] = 0.0 if not np.isfinite(c) else 1.0 / c
    return out, seen


def describe(values):
    q = np.quantile(values, [0.0, 0.05, 0.5, 0.95, 1.0])
    return dict(zip(("min", "p05", "median", "p95", "max"), map(float, q)))


hits = {}
sums = {}
beta_stats = {}
for det in detectors:
    name, w = det["name"], det["weight"]
    theta, phi, psi = load(name)
    pix = hp.ang2pix(nside, theta, phi)
    n = np.bincount(pix, minlength=npix)
    hits[name] = n
    sums[name] = dict(
        w=w * n.astype(float),
        h2=w * np.bincount(pix, weights=np.cos(2 * psi), minlength=npix)
        + 1j * w * np.bincount(pix, weights=np.sin(2 * psi), minlength=npix),
        h4=w * np.bincount(pix, weights=np.cos(4 * psi), minlength=npix)
        + 1j * w * np.bincount(pix, weights=np.sin(4 * psi), minlength=npix),
    )
    v_sample = hp.ang2vec(theta, phi)
    v_center = np.column_stack(hp.pix2vec(nside, pix))
    beta = np.arctan2(np.linalg.norm(np.cross(v_sample, v_center), axis=1),
                      np.sum(v_sample * v_center, axis=1))
    beta_stats[name] = dict(
        max_rad=float(beta.max()), min_rad=float(beta.min()),
        below_1e_3_rad=int((beta < 1e-3).sum()), below_1e_4_rad=int((beta < 1e-4).sum()),
        below_1e_6_rad=int((beta < 1e-6).sum()),
    )

names = [d["name"] for d in detectors]
nA, nB = hits[names[0]], hits[names[1]]
both = (nA > 0) & (nB > 0)
only_a = (nA > 0) & (nB == 0)
only_b = (nA == 0) & (nB > 0)
none = (nA == 0) & (nB == 0)

conditioning = {}
for label, members in ((names[0], [names[0]]), (names[1], [names[1]]), ("combined", names)):
    ws = sum(sums[m]["w"] for m in members)
    h2 = sum(sums[m]["h2"] for m in members)
    h4 = sum(sums[m]["h4"] for m in members)
    ic, seen = inv_cond(ws, h2, h4)
    valid = seen & (ic > rcond)
    conditioning[label] = dict(
        seen_pixels=int(seen.sum()), valid_pixels=int(valid.sum()),
        rejected_pixels=int((seen & ~valid).sum()),
        near_threshold_pixels=int((seen & (ic > rcond / 2) & (ic < 2 * rcond)).sum()),
        inv_cond_of_seen=describe(ic[seen]),
    )

ratio = nB[both] / nA[both]
weight_ratio = detectors[1]["weight"] * nB[both] / (detectors[0]["weight"] * nA[both])
summary = dict(
    case_id=cfg["case_id"], nside=nside, npix=npix, rcond=rcond,
    samples={name: int(hits[name].sum()) for name in names},
    hits_per_seen_pixel={name: describe(hits[name][hits[name] > 0]) for name in names},
    pixels=dict(both=int(both.sum()), only_first=int(only_a.sum()),
                only_second=int(only_b.sum()), none=int(none.sum())),
    hit_ratio_second_over_first_in_overlap=describe(ratio),
    weighted_ratio_in_overlap=describe(weight_ratio),
    conditioning=conditioning,
    beta=beta_stats,
    sha256={p.name: sha256(p) for p in sorted(inputs.glob("*.h5"))},
)
target = inputs / "input_summary.json"
if target.exists():
    raise SystemExit(f"refusing to overwrite {target}")
target.write_text(json.dumps(summary, indent=2))
print(json.dumps({k: v for k, v in summary.items() if k != "sha256"}, indent=2))
