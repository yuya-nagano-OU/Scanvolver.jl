"""T2b-HWP at l < 2: litebird_sim reference plus the exact l <= 1 intensity leakage.

    python -I t2b_hwp_lowell_reference.py CONFIG INPUT_DIR ANGLES_DIR OUTPUT_DIR

litebird_sim's MuellerConvolver couples the HWP Mueller matrix and the beam at the
same l: the T-row effective beam is C_00 b_T + (C_10 e^{-2i alpha} P+_{l,m-2} +
C_20 e^{2i alpha} P-_{l,m+2}) / sqrt 2 (_mueller_tc_prep), the "shifted" model.
Polarised beams have no l < 2 coefficients, so the leakage of an l < 2 intensity sky
through M_QI and M_UI is absent from it. Scanvolver's lowell_hwp = "full_sum" adds it,
with the Mueller matrix uniform in beam-centred Ludwig-3 coordinates.

The same model, computed here without Scanvolver: P+_{l,m-2} -> Y_lm is the
narrow-beam form of the real-space product E(r) = e^{2i s phi} (Q + i t U)(r) of the
polarised beam (ducc0 spin-2 synthesis of the beam E, B in the beam frame), which is
Q + iU in Ludwig-3 coordinates. The leakage beam
    F(r; alpha) = kappa [C_10 e^{-2i alpha} E + C_20 e^{2i alpha} conj(E)] / sqrt 2
        = cos 2alpha F_c + sin 2alpha F_s
is real; its coefficients come from Gauss-Legendre quadrature in cos(theta) and
uniform phi (exact here: every integrand is a polynomial in cos theta of degree
<= 2 lmax times e^{ik phi}, |k| < nphi). The conventions s, t = +-1 and the sign
kappa are not assumed: the one combination whose l >= 2 coefficients reproduce
litebird_sim's own T-row leakage beams (_mueller_tc_prep + _pseudo_fft for a matrix
with only M_QI, M_UI) is used, and it must be unique. The detector beams are almost
pure co-polar (U small in Ludwig-3), so they hardly tell (s, t) = (1, 1) from
(-1, -1), which amounts to the sign of M_UI; each beam is therefore also matched with
its polarisation turned by 45 degrees ((E, B) -> (-B, E), P+ -> i P+), and the
mismatch of a combination is the larger of the two.

Checks (any failure writes t2b_hwp_lowell_reference_failed.json and exits 1):
- quadrature: the T beam round trip, doubled nodes, and the imaginary part of F;
- convention: best of the 8 combinations within kappa_match_max for both beams,
  every other beyond kappa_reject_min for at least one, the same for all detectors;
- litebird_sim has no l < 2 leakage: its leakage beams vanish at l < 2, and
  MuellerConvolver(M) on the l <= 1 sky equals C_00 x MuellerConvolver(ideal) on it;
- the l <= 1 convolution used for the leakage TOD (ducc0 Interpolator, kmax = 1)
  reproduces MuellerConvolver(ideal) on the l <= 1 sky with the T beam;
- Falcons eta and litebird_sim's add_convolved_sky, as in t2b_hwp_reference.py.

TOD per detector and sky: "ideal" = MuellerConvolver(diag(1, 1, -1, -1)),
"mueller" = MuellerConvolver(M) (shifted), "mueller_full_sum" = "mueller" +
cos 2alpha I(sky_l<=1, F_c) + sin 2alpha I(sky_l<=1, F_s), and the negative control
"full_sum_wrong_sign" with the leakage subtracted. Binning as t2b_hwp_reference.py
(chi = litebird_sim _get_pol_angle). Writes t2b_hwp_lowell_reference.h5
(/<case>/combined, inverse_condition, weight_sum) and the summary JSON.
"""
import json
import sys
import time
import tomllib
import types
from pathlib import Path

import ducc0
import h5py
import healpy as hp
import litebird_sim as lbs
import numpy as np
from ducc0.totalconvolve import Interpolator
from litebird_sim.mueller_convolver import MuellerConvolver, mueller_to_C
from litebird_sim.observation_utilities import _get_pol_angle

config_path, input_dir, angles_dir, output_dir = sys.argv[1:]
cfg = tomllib.loads(Path(config_path).read_text())
inputs, angles, out = Path(input_dir), Path(angles_dir), Path(output_dir)
out.mkdir(parents=True, exist_ok=True)
target = out / "t2b_hwp_lowell_reference.h5"
failed = out / "t2b_hwp_lowell_reference_failed.json"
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
ideal, mueller = np.diag([1.0, 1.0, -1.0, -1.0]), np.array(h["mueller"], dtype=float)
C = mueller_to_C(mueller)
limits = dict(quadrature=1e-11, imaginary=1e-13, kappa_match_max=0.2, kappa_reject_min=0.5,
              lbs_no_l01_leak=1e-11, interp_l01=1e-11)
nodes = dict(ntheta=256, nphi=32)


def idx(l, m):
    """healpy / ducc0 packing (m-major); the same for every mmax >= m."""
    return m * (2 * lmax + 1 - m) // 2 + l


LOW = [idx(l, m) for l, m in ((0, 0), (1, 0), (1, 1))]

with h5py.File(inputs / "sky_alm.h5") as f:
    skies = f["alm_teb"][()]
with h5py.File(inputs / "beam_alm.h5") as f:
    beams = f["blm_teb_mmax"][()]
    assert f.attrs["mmax_generated"] == bnmax
nsky = skies.shape[0]
assert not np.any(beams[:, 1:3][..., LOW]), "polarised beam has l < 2 coefficients"
sky_low = np.zeros_like(skies)
sky_low[:, 0, LOW] = skies[:, 0, LOW]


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


# --- leakage beams ---------------------------------------------------------------
def grid(ntheta, nphi):
    x, w = np.polynomial.legendre.leggauss(ntheta)
    theta, w = np.arccos(x[::-1]), w[::-1]
    geom = dict(theta=np.ascontiguousarray(theta), nphi=np.full(ntheta, nphi, dtype=np.uint64),
                phi0=np.zeros(ntheta), ringstart=np.arange(ntheta, dtype=np.uint64) * np.uint64(nphi))
    phi = np.tile(2 * np.pi * np.arange(nphi) / nphi, ntheta)
    return geom, phi, np.repeat(w, nphi) * (2 * np.pi / nphi)


def synth(alm, spin, g):
    return ducc0.sht.synthesis(alm=np.ascontiguousarray(alm), lmax=lmax, mmax=bnmax, spin=spin, nthreads=nthreads, **g)


def analysis(field, mmax_out, g, weight):
    """a_lm = sum_nodes w field Y*_lm of a real field (l <= lmax, m <= mmax_out)."""
    return ducc0.sht.adjoint_synthesis(map=np.ascontiguousarray((field * weight)[None]), lmax=lmax, mmax=mmax_out,
                                       spin=0, nthreads=nthreads, **g)[0]


COMBOS = [(s, t) for s in (1, -1) for t in (1, -1)]
MO = bnmax + 4                       # litebird_sim's effective-beam mmax
ELL = np.concatenate([np.arange(m, lmax + 1) for m in range(MO + 1)])


def exact_leak(beam, ntheta, nphi):
    """{(s, t): (F_c, F_s)} for kappa = +1, the T round trip, and max |Im F| / max |F|."""
    g, phi, weight = grid(ntheta, nphi)
    t_map = synth(beam[0:1], 0, g)[0]
    q, u = synth(beam[1:3], 2, g)
    res, imag = {}, 0.0
    for s, t in COMBOS:
        e = np.exp(2j * s * phi) * (q + 1j * t * u)
        fc = (C[1, 0] * e + C[2, 0] * np.conj(e)) / np.sqrt(2)
        fs = (-1j * C[1, 0] * e + 1j * C[2, 0] * np.conj(e)) / np.sqrt(2)
        imag = max(imag, np.abs(fc.imag).max() / np.abs(fc).max(), np.abs(fs.imag).max() / np.abs(fs).max())
        res[(s, t)] = (analysis(fc.real, MO, g, weight), analysis(fs.real, MO, g, weight))
    return res, analysis(t_map, bnmax, g, weight), float(imag)


def turned(beam):
    """The beam with its polarisation turned by 45 degrees: (E, B) -> (-B, E), so P+ -> i P+."""
    out = beam.copy()
    out[1], out[2] = -beam[2], beam[1]
    return out


def mismatches(beam):
    """Relative l >= 2 mismatch of every (s, t, kappa) against litebird_sim's leakage beams."""
    lc, ls = lbs_leak(beam)
    exact, _, _ = exact_leak(beam, nodes["ntheta"], nodes["nphi"])
    high = ELL >= 2
    norm = np.sqrt(np.sum(np.abs(lc[high]) ** 2 + np.abs(ls[high]) ** 2))
    return {(s, t, kappa): float(np.sqrt(np.sum(np.abs(kappa * fc[high] - lc[high]) ** 2
                                                 + np.abs(kappa * fs[high] - ls[high]) ** 2)) / norm)
            for (s, t), (fc, fs) in exact.items() for kappa in (1, -1)}, lc, ls


def lbs_leak(beam):
    """litebird_sim's own T-row cos 2alpha, sin 2alpha beams for the matrix with only M_QI, M_UI."""
    leak = np.zeros((4, 4))
    leak[1, 0], leak[2, 0] = mueller[1, 0], mueller[2, 0]
    dummy = types.SimpleNamespace(_ctype=np.complex128)
    res = MuellerConvolver._pseudo_fft(dummy, MuellerConvolver._mueller_tc_prep(dummy, beam, leak, lmax, bnmax))
    return res[1, 0], res[2, 0]


def low_beam(a):
    """The l <= 1 coefficients of a (any mmax >= 1) as a kmax = 1 beam."""
    b = np.zeros((1, 2 * lmax + 1), dtype=np.complex128)
    b[0, LOW] = a[LOW]
    return b


started = time.time()
checks = dict(eta_formula_max_abs_rad={}, lbs_function_max_rel_diff={}, quadrature={}, convention={},
              lbs_no_l01_leak={}, interp_l01={})
leak_beams = {}
for d, det in enumerate(detectors):
    beam = beams[d]
    exact, t_back, imag = exact_leak(beam, nodes["ntheta"], nodes["nphi"])
    exact2, _, _ = exact_leak(beam, 2 * nodes["ntheta"], 2 * nodes["nphi"])
    high = ELL >= 2
    own, lc, ls = mismatches(beam)
    rot, _, _ = mismatches(turned(beam))
    mismatch = {k: max(own[k], rot[k]) for k in own}
    order = sorted(mismatch, key=mismatch.get)
    s, t, kappa = order[0]
    fc, fs = exact[(s, t)]
    fc2, fs2 = exact2[(s, t)]
    scale = max(np.abs(fc).max(), np.abs(fs).max())
    checks["quadrature"][det["name"]] = dict(
        t_round_trip=float(np.max(np.abs(t_back - beam[0])) / np.max(np.abs(beam[0]))),
        doubled_nodes=float(max(np.abs(fc - fc2).max(), np.abs(fs - fs2).max()) / scale), imaginary_part=imag)
    checks["convention"][det["name"]] = dict(
        s=s, t=t, kappa=kappa, best=mismatch[order[0]], next=mismatch[order[1]],
        all={f"s{a:+d}_t{b:+d}_k{c:+d}": dict(beam=own[(a, b, c)], turned_45=rot[(a, b, c)])
             for (a, b, c) in mismatch},
        best_beam=own[order[0]], best_turned_45=rot[order[0]],
        lbs_l01_max_abs=float(np.abs(np.concatenate([lc[~high], ls[~high]])).max()),
        exact_l01=dict(c=[complex(kappa * fc[i]).__repr__() for i in LOW], s=[complex(kappa * fs[i]).__repr__() for i in LOW]),
        exact_l01_over_bT00=float(max(np.abs(fc[LOW]).max(), np.abs(fs[LOW]).max()) / abs(beam[0, 0])))
    leak_beams[d] = dict(c=kappa * low_beam(fc), s=kappa * low_beam(fs), t=low_beam(beam[0]))
    print(det["name"], json.dumps(checks["quadrature"][det["name"]]), {k: checks["convention"][det["name"]][k]
          for k in ("s", "t", "kappa", "best", "next", "best_beam", "best_turned_45", "lbs_l01_max_abs", "exact_l01_over_bT00")}, flush=True)

loaded = [load(d, det) for d, det in enumerate(detectors)]
for d, det in enumerate(detectors):
    checks["eta_formula_max_abs_rad"][det["name"]] = loaded[d][2]


def mc(sky, beam, m, ptg, eta):
    conv = MuellerConvolver(slm=sky, blm=beam, mueller=m, lmax=lmax, kmax=bnmax, single_precision=False,
                            epsilon=epsilon, nthreads=nthreads)
    return conv.signal(ptg=ptg, alpha=eta, strict_typing=True)


def interp(sky_t, beam1, ptg):
    inter = Interpolator(sky=np.ascontiguousarray(sky_t[None]), beam=beam1, separate=False, lmax=lmax, kmax=1,
                         epsilon=epsilon, nthreads=nthreads)
    return inter.interpol(ptg)[0]


def binning_sums(ptg, chi, tods):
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


cases = ("ideal", "mueller", "mueller_full_sum", "full_sum_wrong_sign")
parts = {c: [] for c in cases}
leak_rms, tod_rms = {}, {}
for d, det in enumerate(detectors):
    ptg, eta, _ = loaded[d]
    lb = leak_beams[d]
    tod_ideal = [mc(skies[s], beams[d], ideal, ptg, eta) for s in range(nsky)]
    tod_m = [mc(skies[s], beams[d], mueller, ptg, eta) for s in range(nsky)]
    leak = [np.cos(2 * eta) * interp(sky_low[s, 0], lb["c"], ptg) + np.sin(2 * eta) * interp(sky_low[s, 0], lb["s"], ptg)
            for s in range(nsky)]
    leak_rms[det["name"]] = [float(np.sqrt(np.mean(x ** 2))) for x in leak]
    tod_rms[det["name"]] = [float(np.sqrt(np.mean((x - x.mean()) ** 2))) for x in tod_m]
    n = min(200000, len(eta))
    low_ideal = mc(sky_low[0], beams[d], ideal, ptg[:n], eta[:n])
    low_m = mc(sky_low[0], beams[d], mueller, ptg[:n], eta[:n])
    checks["lbs_no_l01_leak"][det["name"]] = float(np.max(np.abs(low_m - C[0, 0].real * low_ideal)) / np.max(np.abs(low_ideal)))
    checks["interp_l01"][det["name"]] = float(np.max(np.abs(interp(sky_low[0, 0], lb["t"], ptg[:n]) - low_ideal))
                                              / np.max(np.abs(low_ideal)))
    n = 20000
    lbs_tod = np.zeros((1, n))
    lbs.add_convolved_sky(
        lbs_tod, ptg[None, :n],
        sky_alms=lbs.SphericalHarmonics(values=skies[0], lmax=lmax, mmax=lmax, coordinates=lbs.CoordinateSystem.Ecliptic),
        beam_alms=lbs.SphericalHarmonics(values=beams[d], lmax=lmax, mmax=bnmax),
        hwp_angle=eta[:n], mueller_hwp=mueller[None],
        convolution_params=lbs.BeamConvolutionParameters(lmax=lmax, mmax=bnmax, single_precision=False, epsilon=epsilon),
        nthreads=nthreads)
    checks["lbs_function_max_rel_diff"][det["name"]] = float(np.max(np.abs(lbs_tod[0] - tod_m[0][:n])) / np.max(np.abs(tod_m[0][:n])))
    chi = _get_pol_angle(ptg, eta, det["pol_angle_rad"])
    parts["ideal"].append(binning_sums(ptg, chi, tod_ideal))
    parts["mueller"].append(binning_sums(ptg, chi, tod_m))
    parts["mueller_full_sum"].append(binning_sums(ptg, chi, [x + y for x, y in zip(tod_m, leak)]))
    parts["full_sum_wrong_sign"].append(binning_sums(ptg, chi, [x - y for x, y in zip(tod_m, leak)]))
    print(det["name"], "TOD done", f"{time.time() - started:.0f} s", flush=True)
results = {c: dict(zip(("combined", "inverse_condition", "weight_sum"), solve(parts[c], weights))) for c in cases}
seconds = time.time() - started


def per_stokes(a, b):
    """max |a - b| / max |b| per sky and Stokes, on pixels finite in both."""
    v = np.isfinite(a) & np.isfinite(b)
    return [[float(np.abs(a[s, k][v[s, k]] - b[s, k][v[s, k]]).max() / np.abs(b[s, k][v[s, k]]).max())
             for k in range(3)] for s in range(nsky)]


conv = checks["convention"].values()
passes = dict(
    eta_formula=all(v <= tol["t2b_hwp_eta_formula_max_abs_rad"] for v in checks["eta_formula_max_abs_rad"].values()),
    lbs_function=all(v <= tol["t2b_hwp_lbs_function_max_rel_diff"] for v in checks["lbs_function_max_rel_diff"].values()),
    quadrature=all(max(v["t_round_trip"], v["doubled_nodes"]) <= limits["quadrature"] and v["imaginary_part"] <= limits["imaginary"]
                   for v in checks["quadrature"].values()),
    convention=all(v["best"] <= limits["kappa_match_max"] and v["next"] >= limits["kappa_reject_min"] for v in conv)
    and len({(v["s"], v["t"], v["kappa"]) for v in conv}) == 1,
    lbs_no_l01_leak=all(v["lbs_l01_max_abs"] == 0 for v in conv)
    and all(v <= limits["lbs_no_l01_leak"] for v in checks["lbs_no_l01_leak"].values()),
    interp_l01=all(v <= limits["interp_l01"] for v in checks["interp_l01"].values()),
)
summary = dict(epsilon=epsilon, seconds=seconds, limits=limits, nodes=nodes, checks=checks, passes=passes,
               leak_tod_rms=leak_rms, mueller_tod_rms_about_mean=tod_rms,
               leak_effect_full_sum_vs_shifted=per_stokes(results["mueller_full_sum"]["combined"], results["mueller"]["combined"]),
               valid_pixels={c: int(np.isfinite(r["combined"][0, 0]).sum()) for c, r in results.items()},
               ducc0_version=ducc0.__version__, litebird_sim_version=lbs.__version__)
if not all(passes.values()):
    failed.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), file=sys.stderr)
    sys.exit(1)
with h5py.File(target, "x") as f:
    for c, r in results.items():
        for key, value in r.items():
            f[f"{c}/{key}"] = value
    first = next(iter(conv))
    f.attrs.update(epsilon=epsilon, lmax=lmax, kmax=bnmax, rcond=rcond, mueller=mueller,
                   detectors=",".join(d["name"] for d in detectors), weights=weights,
                   convention_s=first["s"], convention_t=first["t"], kappa=first["kappa"],
                   tod="litebird_sim MuellerConvolver (+ exact l<=1 leakage via ducc0 Interpolator)",
                   pixel_order="RING, index 0 = HEALPix pixel 0", unseen="NaN")
(out / "t2b_hwp_lowell_reference_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
