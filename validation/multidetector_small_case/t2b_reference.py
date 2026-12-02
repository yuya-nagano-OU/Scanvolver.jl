"""T2b reference: litebird_sim/ducc0 TOD of the small case and independent binning.

    python -I t2b_reference.py config.toml INPUT_DIR OUTPUT_DIR

TOD: for every detector and sky, ducc0.totalconvolve.Interpolator called exactly
as litebird_sim calls it without HWP (separate=False, lmax, kmax = bnmax, double
precision, epsilon from the config) at the exact-mode pointings, with phi wrapped
to [0, 2 pi). The first samples are also run through litebird_sim.add_convolved_sky
itself; if the relative difference is not finite or exceeds
t2b_lbs_function_max_rel_diff, the script writes t2b_reference_failed.json instead
of the reference and exits with status 1.

Maps: per pixel, solve sum_t w v v^T m = sum_t w v d with v = (1, cos 2psi, sin 2psi),
real normal equations written here independently of Scanvolver. The pixel mask uses
Scanvolver's rule, 1/cond(H) > rcond with H built from the weighted
h2 = <e^{2i psi}>, h4 = <e^{4i psi}>, so that masks are comparable.

Writes t2b_reference.h5: `combined` (sky, IQU, pixel) and `single` (detector, sky,
IQU, pixel), NaN unseen, RING order (index 0 is HEALPix pixel 0, Julia pixel 1).
"""

import json
import sys
import time
import tomllib
from pathlib import Path

import ducc0
import h5py
import healpy as hp
import litebird_sim as lbs
import numpy as np
from ducc0.totalconvolve import Interpolator

config_path, input_dir, output_dir = sys.argv[1:]
cfg = tomllib.loads(Path(config_path).read_text())
inputs, out = Path(input_dir), Path(output_dir)
out.mkdir(parents=True, exist_ok=True)
target = out / "t2b_reference.h5"
failed = out / "t2b_reference_failed.json"
for path in (target, failed):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")

nside, lmax, bnmax = (cfg["harmonics"][k] for k in ("nside", "lmax", "bnmax"))
npix = hp.nside2npix(nside)
rcond = cfg["convolution"]["rcond"]
epsilon = cfg["tolerance"]["t2b_reference_epsilon"]
nthreads = 16
detectors = cfg["detector"]
weights = np.array([d["weight"] for d in detectors], dtype=float)

with h5py.File(inputs / "sky_alm.h5") as f:
    skies = f["alm_teb"][()]                    # (sky, 3, nalm), mmax = lmax
with h5py.File(inputs / "beam_alm.h5") as f:
    beams = f["blm_teb_mmax"][()]               # (beam, 3, nalm(lmax, bnmax)), as litebird_sim made them
    assert f.attrs["mmax_generated"] == bnmax
nsky = skies.shape[0]


def pointings(name):
    with h5py.File(inputs / f"pointings_{name}.h5") as f:
        theta, phi, psi = (f[k][()] for k in ("theta", "phi", "psi"))
    return np.ascontiguousarray(np.column_stack([theta, np.mod(phi, 2 * np.pi), psi]))


def tod(ptg, sky, beam):
    inter = Interpolator(sky=sky, beam=beam, separate=False, lmax=lmax, kmax=bnmax,
                         epsilon=epsilon, nthreads=nthreads)
    return inter.interpol(ptg)[0]


def binning_sums(ptg, tods):
    """Per-pixel sums for one detector (unit weight)."""
    pix = hp.ang2pix(nside, ptg[:, 0], ptg[:, 1])
    c2, s2 = np.cos(2 * ptg[:, 2]), np.sin(2 * ptg[:, 2])
    bc = lambda w: np.bincount(pix, weights=w, minlength=npix)
    hits = np.bincount(pix, minlength=npix).astype(float)
    a = np.empty((npix, 3, 3))
    a[:, 0, 0] = hits
    a[:, 0, 1] = a[:, 1, 0] = bc(c2)
    a[:, 0, 2] = a[:, 2, 0] = bc(s2)
    a[:, 1, 1] = bc(c2 * c2)
    a[:, 1, 2] = a[:, 2, 1] = bc(c2 * s2)
    a[:, 2, 2] = bc(s2 * s2)
    b = np.stack([np.stack([bc(t), bc(t * c2), bc(t * s2)], axis=-1) for t in tods])   # (sky, pixel, 3)
    e2 = bc(c2) + 1j * bc(s2)
    e4 = bc(np.cos(4 * ptg[:, 2])) + 1j * bc(np.sin(4 * ptg[:, 2]))
    return dict(hits=hits, a=a, b=b, e2=e2, e4=e4)


def solve(parts, ws):
    weight_sum = sum(w * p["hits"] for p, w in zip(parts, ws))
    a = sum(w * p["a"] for p, w in zip(parts, ws))
    b = sum(w * p["b"] for p, w in zip(parts, ws))
    seen = weight_sum > 0
    h2 = np.where(seen, sum(w * p["e2"] for p, w in zip(parts, ws)) / np.where(seen, weight_sum, 1), 0)
    h4 = np.where(seen, sum(w * p["e4"] for p, w in zip(parts, ws)) / np.where(seen, weight_sum, 1), 0)
    h = np.zeros((npix, 3, 3), dtype=complex)
    h[:, 0, 0] = 1.0
    h[:, 0, 1], h[:, 0, 2] = 0.5 * np.conj(h2), 0.5 * h2
    h[:, 1, 0], h[:, 1, 1], h[:, 1, 2] = 0.5 * h2, 0.25, 0.25 * h4
    h[:, 2, 0], h[:, 2, 1], h[:, 2, 2] = 0.5 * np.conj(h2), 0.25 * np.conj(h4), 0.25
    inverse_condition = np.zeros(npix)
    inverse_condition[seen] = 1.0 / np.linalg.cond(h[seen])
    valid = seen & (inverse_condition > rcond)
    maps = np.full((nsky, 3, npix), np.nan)
    for s in range(nsky):
        maps[s][:, valid] = np.linalg.solve(a[valid], b[s, valid][..., None])[..., 0].T
    return maps, inverse_condition, weight_sum


started = time.time()
parts, lbs_check = [], {}
for d, det in enumerate(detectors):
    ptg = pointings(det["name"])
    tods = [tod(ptg, skies[s], beams[d]) for s in range(nsky)]
    # The same samples through litebird_sim's own function.
    n = 20000
    lbs_tod = np.zeros((1, n))
    lbs.add_convolved_sky(
        lbs_tod, ptg[None, :n],
        sky_alms=lbs.SphericalHarmonics(values=skies[0], lmax=lmax, mmax=lmax,
                                        coordinates=lbs.CoordinateSystem.Ecliptic),
        beam_alms=lbs.SphericalHarmonics(values=beams[d], lmax=lmax, mmax=bnmax),
        convolution_params=lbs.BeamConvolutionParameters(lmax=lmax, mmax=bnmax, single_precision=False,
                                                         epsilon=epsilon),
        nthreads=nthreads,
    )
    lbs_check[det["name"]] = float(np.max(np.abs(lbs_tod[0] - tods[0][:n])) / np.max(np.abs(tods[0][:n])))
    parts.append(binning_sums(ptg, tods))
tod_seconds = time.time() - started

lbs_limit = cfg["tolerance"]["t2b_lbs_function_max_rel_diff"]
lbs_pass = all(np.isfinite(v) and v <= lbs_limit for v in lbs_check.values())
if not lbs_pass:
    failed.write_text(json.dumps(dict(litebird_sim_function_max_rel_diff=lbs_check,
                                      limit=lbs_limit, epsilon=epsilon), indent=2))
    print(f"t2b_reference: litebird_sim function check failed: {lbs_check} (limit {lbs_limit})",
          file=sys.stderr)
    sys.exit(1)

combined, inverse_condition, weight_sum = solve(parts, weights)
single = np.stack([solve([p], [w])[0] for p, w in zip(parts, weights)])

with h5py.File(target, "x") as f:
    f["combined"] = combined
    f["single"] = single
    f["inverse_condition"] = inverse_condition
    f["weight_sum"] = weight_sum
    f.attrs.update(
        case_id=cfg["case_id"], epsilon=epsilon, lmax=lmax, kmax=bnmax, rcond=rcond,
        detectors=",".join(d["name"] for d in detectors), weights=weights,
        ducc0_version=ducc0.__version__, litebird_sim_version=lbs.__version__,
        pixel_order="RING, index 0 = HEALPix pixel 0", unseen="NaN",
    )
summary = dict(
    epsilon=epsilon, tod_seconds=tod_seconds,
    valid_pixels_combined=int(np.isfinite(combined[0, 0]).sum()),
    valid_pixels_single={d["name"]: int(np.isfinite(single[i, 0, 0]).sum()) for i, d in enumerate(detectors)},
    litebird_sim_function_max_rel_diff=lbs_check,
    litebird_sim_function_limit=lbs_limit, litebird_sim_function_pass=lbs_pass,
    ducc0_version=ducc0.__version__, litebird_sim_version=lbs.__version__,
)
(out / "t2b_reference_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
