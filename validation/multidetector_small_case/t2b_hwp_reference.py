"""T2b-HWP reference: litebird_sim MuellerConvolver TOD and independent binning.

    python -I t2b_hwp_reference.py config.toml INPUT_DIR ANGLES_DIR OUTPUT_DIR

INPUT_DIR holds the T1 sky_alm.h5 and beam_alm.h5; ANGLES_DIR the
hwp_angles_<name>.h5 of generate_hwp_angles.jl (Falcons pointings and HWP angles).

TOD: litebird_sim.mueller_convolver.MuellerConvolver (Duivenvoorden et al. 2021),
called as litebird_sim's add_convolved_sky calls it with an HWP: lmax, kmax = bnmax,
double precision, epsilon from the config, phi wrapped to [0, 2 pi), alpha = the
Falcons HWP angle of that detector (mechanical angle in the detector beam frame,
per-detector offset included). Cases: "ideal" (diag(1, 1, -1, -1)) and "mueller"
([t2b_hwp].mueller).

Checks before anything is written (otherwise t2b_hwp_reference_failed.json, exit 1):
- Falcons eta equals start + offset + omega (t - t_sim), wrapped, within
  t2b_hwp_eta_formula_max_abs_rad (time origin, offset and sign of the HWP angle);
- litebird_sim.add_convolved_sky(hwp_angle, mueller_hwp) on the first samples equals
  the direct MuellerConvolver call within t2b_hwp_lbs_function_max_rel_diff.

Maps: per pixel, solve sum_t w v v^T m = sum_t w v d with v = (1, cos 2chi, sin 2chi)
and chi = litebird_sim's _get_pol_angle(pointings, alpha, pol_angle_rad), i.e.
2 alpha - pol_angle + psi: the ideal-HWP model of litebird_sim's scan_map, not the
convention of the code under test. The mask uses Scanvolver's rule
1/cond(H) > rcond with h2 = <e^{2i chi}>, h4 = <e^{4i chi}>.

Negative controls (ideal TOD, binned with a wrong angle, written under negative/):
"psi_sign" chi = 2 alpha - psi, "no_hwp" chi = psi, "no_offset" chi = psi + 2 (alpha - offset).
A comparison must reject all three.

Writes t2b_hwp_reference.h5: /<case>/{combined (sky, IQU, pixel), single (detector,
sky, IQU, pixel), inverse_condition, weight_sum}, /negative/<name>/combined; NaN
unseen, RING order (index 0 is HEALPix pixel 0).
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
from litebird_sim.mueller_convolver import MuellerConvolver
from litebird_sim.observation_utilities import _get_pol_angle

config_path, input_dir, angles_dir, output_dir = sys.argv[1:]
cfg = tomllib.loads(Path(config_path).read_text())
inputs, angles, out = Path(input_dir), Path(angles_dir), Path(output_dir)
out.mkdir(parents=True, exist_ok=True)
target = out / "t2b_hwp_reference.h5"
failed = out / "t2b_hwp_reference_failed.json"
for path in (target, failed):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")

h, tol = cfg["t2b_hwp"], cfg["tolerance"]
nside, lmax, bnmax = (cfg["harmonics"][k] for k in ("nside", "lmax", "bnmax"))
npix = hp.nside2npix(nside)
rcond = cfg["convolution"]["rcond"]
epsilon = tol["t2b_hwp_reference_epsilon"]
nthreads = 16
detectors = cfg["detector"]
weights = np.array([d["weight"] for d in detectors], dtype=float)
muellers = {"ideal": np.diag([1.0, 1.0, -1.0, -1.0]), "mueller": np.array(h["mueller"], dtype=float)}

with h5py.File(inputs / "sky_alm.h5") as f:
    skies = f["alm_teb"][()]
with h5py.File(inputs / "beam_alm.h5") as f:
    beams = f["blm_teb_mmax"][()]
    assert f.attrs["mmax_generated"] == bnmax
nsky = skies.shape[0]


def wrap(x):
    return np.mod(x + np.pi, 2 * np.pi) - np.pi


def load(d, det):
    with h5py.File(angles / f"hwp_angles_{det['name']}.h5") as f:
        theta, phi, psi, eta = (f[k][()] for k in ("theta", "phi", "psi", "eta"))
        rate, start = f.attrs["sampling_rate_hz"], f.attrs["start_time_s"]
    ptg = np.ascontiguousarray(np.column_stack([theta, np.mod(phi, 2 * np.pi), psi]))
    t = start + np.arange(len(eta)) / rate
    formula = h["start_angle_rad"] + h["hwp_angle_offset_rad"][d] + h["angular_speed_radpsec"] * (t - h["start_time_simulation_s"])
    return ptg, np.ascontiguousarray(eta), float(np.max(np.abs(wrap(eta - formula))))


def tod(ptg, eta, sky, beam, mueller):
    conv = MuellerConvolver(slm=sky, blm=beam, mueller=mueller, lmax=lmax, kmax=bnmax,
                            single_precision=False, epsilon=epsilon, nthreads=nthreads)
    return conv.signal(ptg=ptg, alpha=eta, strict_typing=True)


def binning_sums(ptg, chi, tods):
    """Per-pixel sums for one detector (unit weight), angle chi."""
    pix = hp.ang2pix(nside, ptg[:, 0], ptg[:, 1])
    c2, s2 = np.cos(2 * chi), np.sin(2 * chi)
    bc = lambda w: np.bincount(pix, weights=w, minlength=npix)
    hits = np.bincount(pix, minlength=npix).astype(float)
    a = np.empty((npix, 3, 3))
    a[:, 0, 0] = hits
    a[:, 0, 1] = a[:, 1, 0] = bc(c2)
    a[:, 0, 2] = a[:, 2, 0] = bc(s2)
    a[:, 1, 1] = bc(c2 * c2)
    a[:, 1, 2] = a[:, 2, 1] = bc(c2 * s2)
    a[:, 2, 2] = bc(s2 * s2)
    b = np.stack([np.stack([bc(x), bc(x * c2), bc(x * s2)], axis=-1) for x in tods])
    e2 = bc(c2) + 1j * bc(s2)
    e4 = bc(np.cos(4 * chi)) + 1j * bc(np.sin(4 * chi))
    return dict(hits=hits, a=a, b=b, e2=e2, e4=e4)


def solve(parts, ws):
    weight_sum = sum(w * p["hits"] for p, w in zip(parts, ws))
    a = sum(w * p["a"] for p, w in zip(parts, ws))
    b = sum(w * p["b"] for p, w in zip(parts, ws))
    seen = weight_sum > 0
    h2 = np.where(seen, sum(w * p["e2"] for p, w in zip(parts, ws)) / np.where(seen, weight_sum, 1), 0)
    h4 = np.where(seen, sum(w * p["e4"] for p, w in zip(parts, ws)) / np.where(seen, weight_sum, 1), 0)
    m = np.zeros((npix, 3, 3), dtype=complex)
    m[:, 0, 0] = 1.0
    m[:, 0, 1], m[:, 0, 2] = 0.5 * np.conj(h2), 0.5 * h2
    m[:, 1, 0], m[:, 1, 1], m[:, 1, 2] = 0.5 * h2, 0.25, 0.25 * h4
    m[:, 2, 0], m[:, 2, 1], m[:, 2, 2] = 0.5 * np.conj(h2), 0.25 * np.conj(h4), 0.25
    inverse_condition = np.zeros(npix)
    inverse_condition[seen] = 1.0 / np.linalg.cond(m[seen])
    valid = seen & (inverse_condition > rcond)
    maps = np.full((nsky, 3, npix), np.nan)
    for s in range(nsky):
        maps[s][:, valid] = np.linalg.solve(a[valid], b[s, valid][..., None])[..., 0].T
    return maps, inverse_condition, weight_sum


started = time.time()
checks = dict(eta_formula_max_abs_rad={}, lbs_function_max_rel_diff={})
results, negative_parts = {}, {"psi_sign": [], "no_hwp": [], "no_offset": []}
loaded = [load(d, det) for d, det in enumerate(detectors)]
for d, det in enumerate(detectors):
    checks["eta_formula_max_abs_rad"][det["name"]] = loaded[d][2]
for case, mueller in muellers.items():
    parts = []
    for d, det in enumerate(detectors):
        ptg, eta, _ = loaded[d]
        tods = [tod(ptg, eta, skies[s], beams[d], mueller) for s in range(nsky)]
        n = 20000
        lbs_tod = np.zeros((1, n))
        lbs.add_convolved_sky(
            lbs_tod, ptg[None, :n],
            sky_alms=lbs.SphericalHarmonics(values=skies[0], lmax=lmax, mmax=lmax,
                                            coordinates=lbs.CoordinateSystem.Ecliptic),
            beam_alms=lbs.SphericalHarmonics(values=beams[d], lmax=lmax, mmax=bnmax),
            hwp_angle=eta[:n], mueller_hwp=mueller[None],
            convolution_params=lbs.BeamConvolutionParameters(lmax=lmax, mmax=bnmax, single_precision=False,
                                                             epsilon=epsilon),
            nthreads=nthreads,
        )
        checks["lbs_function_max_rel_diff"][f"{case}/{det['name']}"] = float(
            np.max(np.abs(lbs_tod[0] - tods[0][:n])) / np.max(np.abs(tods[0][:n])))
        chi = _get_pol_angle(ptg, eta, det["pol_angle_rad"])
        parts.append(binning_sums(ptg, chi, tods))
        if case == "ideal":
            offset = h["hwp_angle_offset_rad"][d]
            for name, wrong in (("psi_sign", 2 * eta - ptg[:, 2]), ("no_hwp", ptg[:, 2]),
                                ("no_offset", ptg[:, 2] + 2 * (eta - offset))):
                negative_parts[name].append(binning_sums(ptg, wrong, tods))
    combined, inverse_condition, weight_sum = solve(parts, weights)
    single = np.stack([solve([p], [w])[0] for p, w in zip(parts, weights)])
    results[case] = dict(combined=combined, single=single, inverse_condition=inverse_condition,
                         weight_sum=weight_sum)
seconds = time.time() - started

passes = dict(
    eta_formula=all(np.isfinite(v) and v <= tol["t2b_hwp_eta_formula_max_abs_rad"]
                    for v in checks["eta_formula_max_abs_rad"].values()),
    lbs_function=all(np.isfinite(v) and v <= tol["t2b_hwp_lbs_function_max_rel_diff"]
                     for v in checks["lbs_function_max_rel_diff"].values()),
)
if not all(passes.values()):
    failed.write_text(json.dumps(dict(checks=checks, passes=passes, epsilon=epsilon), indent=2))
    print(f"t2b_hwp_reference: checks failed: {passes} {checks}", file=sys.stderr)
    sys.exit(1)

with h5py.File(target, "x") as f:
    for case, r in results.items():
        for key, value in r.items():
            f[f"{case}/{key}"] = value
    for name, parts in negative_parts.items():
        f[f"negative/{name}/combined"] = solve(parts, weights)[0]
    f.attrs.update(
        case_id=cfg["case_id"], epsilon=epsilon, lmax=lmax, kmax=bnmax, rcond=rcond,
        detectors=",".join(d["name"] for d in detectors), weights=weights,
        hwp_angular_speed_radpsec=h["angular_speed_radpsec"], hwp_start_angle_rad=h["start_angle_rad"],
        hwp_angle_offset_rad=np.array(h["hwp_angle_offset_rad"]),
        start_time_simulation_s=h["start_time_simulation_s"],
        mueller_ideal=muellers["ideal"], mueller_nonideal=muellers["mueller"],
        tod="litebird_sim.mueller_convolver.MuellerConvolver",
        binning_angle="litebird_sim _get_pol_angle: 2 alpha - pol_angle + psi",
        ducc0_version=ducc0.__version__, litebird_sim_version=lbs.__version__,
        pixel_order="RING, index 0 = HEALPix pixel 0", unseen="NaN",
    )
summary = dict(
    epsilon=epsilon, seconds=seconds, checks=checks, passes=passes,
    valid_pixels_combined={c: int(np.isfinite(r["combined"][0, 0]).sum()) for c, r in results.items()},
    ducc0_version=ducc0.__version__, litebird_sim_version=lbs.__version__,
)
(out / "t2b_hwp_reference_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
