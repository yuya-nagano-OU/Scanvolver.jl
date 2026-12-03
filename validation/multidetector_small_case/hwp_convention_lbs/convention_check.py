"""Claude (2026-12-03): conventions of Scanvolver's 0f/2f/4f table against litebird_sim.

    python -I convention_check.py FOURIER_CONFIG OUT_JSON

A. MuellerConvolver's own model, which Scanvolver matches with beams (T2b-HWP, Fourier
   check). With a delta beam (gauss_beam_to_alm, fwhm 0) and a sky band-limited to the same
   lmax, the convolution is the sky at the pointing, so the TOD must equal the pencil model
       d = e^T R(-alpha) M R(alpha) R(psi) s,   e = (1, 1, 0),
   R the Stokes rotation, s = (I, Q, U) at the pointing (healpy alm2map at pixel centres),
   rows of M outputs. Checked for the identity, a random M, M^T (must fail) and
   single elements, for a sky with T power at l < 2 and the same sky without it
   (MuellerConvolver's I -> P leakage omits the sky's l < 2, the "shifted" model).
   v2: the l >= 2 sky added (v1 had only the first sky).
B. litebird_sim's 0f/2f/4f kernel (hwp_harmonics.mueller_methods.compute_signal_for_one_detector,
   the function fill_tod_with_hwp_harmonics calls):
       d = e^T R(xi - phi) T(rho - phi) R(psi + phi) s
   (xi = pol_angle_rad, phi = detector azimuth in the focal plane, psi = pointing angle,
   rho = HWP angle, T(x) = table formula) against Scanvolver's documented pencil model
       d = e^T M(eta) R(psi_B) s,   M(eta) = M0f + A2 cos(2 eta + phi2) + A4 cos(4 eta + phi4),
   in the detector's beam frame: psi_B = psi + xi, eta = rho - xi. Same table unchanged, and
   the table moved to the beam frame, R(d) T(eta + d) R(-d) with d = xi - phi, written again
   as a 0f/2f/4f table by a 64-point FFT. Plus wrong conventions at xi = phi = 0.
Random samples; the error is max |d_a - d_b| / max |d_b|.
"""
import json
import sys
import tomllib
from pathlib import Path

import healpy as hp
import litebird_sim as lbs
import numpy as np
from litebird_sim.hwp_harmonics.mueller_methods import compute_signal_for_one_detector
from litebird_sim.mueller_convolver import MuellerConvolver

cfg_path, out_path = sys.argv[1:]
cfg = tomllib.loads(Path(cfg_path).read_text())
hf = cfg["t2b_hwp_fourier"]
rng = np.random.default_rng(20261203)
E = np.array([1.0, 1.0, 0.0])
out = {}


def rot(x):
    """Stokes rotation R(x) for arrays of angles: (..., 3, 3)."""
    x = np.asarray(x, dtype=float)
    c, s = np.cos(2 * x), np.sin(2 * x)
    r = np.zeros(x.shape + (3, 3))
    r[..., 0, 0] = 1
    r[..., 1, 1], r[..., 1, 2], r[..., 2, 1], r[..., 2, 2] = c, s, -s, c
    return r


def rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


# ---------------------------------------------------------------- A. MuellerConvolver
L, nside, n = 24, 64, 4000
nalm = hp.Alm.getsize(L)
sky = rng.normal(size=(3, nalm)) + 1j * rng.normal(size=(3, nalm))
for comp in range(3):
    sky[comp, :L + 1] = sky[comp, :L + 1].real          # m = 0 real
for comp in (1, 2):
    sky[comp, [hp.Alm.getidx(L, l, m) for l in range(2) for m in range(l + 1)]] = 0
beam = lbs.gauss_beam_to_alm(lmax=L, mmax=2, fwhm_rad=0.0).values
maps = hp.alm2map(sky, nside, lmax=L, pol=True)
pix = rng.choice(hp.nside2npix(nside), n, replace=False)
theta, phi_s = hp.pix2ang(nside, pix)
psi = rng.uniform(-np.pi, np.pi, n)
alpha = rng.uniform(-np.pi, np.pi, n)
s = maps[:, pix].T                                        # (n, 3)
ptg = np.ascontiguousarray(np.stack([theta, phi_s, psi], axis=1))


def convolver(m3):
    m4 = np.zeros((4, 4))
    m4[:3, :3] = m3
    m4[3, 3] = 1.0
    conv = MuellerConvolver(slm=sky, blm=beam, mueller=m4, lmax=L, kmax=2,
                            single_precision=False, epsilon=1e-12, nthreads=4)
    return conv.signal(ptg=ptg, alpha=alpha, strict_typing=True)


def pencil(m3):
    full = np.einsum("nij,jk,nkl,nlm->nim", rot(-alpha), m3, rot(alpha), rot(psi))
    return np.einsum("i,nij,nj->n", E, full, s)


sky_full = sky.copy()
sky_l2 = sky.copy()
sky_l2[0, [hp.Alm.getidx(L, l, m) for l in range(2) for m in range(l + 1)]] = 0   # T at l < 2 removed
mats = {"identity": np.eye(3), "random": rng.normal(size=(3, 3))}
for a, b in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (2, 0), (0, 2), (2, 2)):
    m = np.zeros((3, 3))
    m[a, b] = 1.0
    mats["E_" + "IQU"[a] + "IQU"[b]] = m
for label, cur in (("sky_with_T_l_lt_2", sky_full), ("sky_T_l_ge_2", sky_l2)):
    sky = cur
    s = hp.alm2map(sky, nside, lmax=L, pol=True)[:, pix].T
    part_a = {}
    for name, m in mats.items():
        d = convolver(m)
        part_a[name] = {"vs_pencil": rel(d, pencil(m)), "vs_pencil_transposed": rel(d, pencil(m.T)) if name != "identity" else None}
    d_id = convolver(np.eye(3))
    part_a["identity_is_I_plus_Qcos2psi_plus_Usin2psi"] = rel(d_id, s[:, 0] + s[:, 1] * np.cos(2 * psi) + s[:, 2] * np.sin(2 * psi))
    out[f"A_mueller_convolver_pencil/{label}"] = part_a

# ---------------------------------------------------------------- B. litebird_sim kernel
def table(prefix):
    src = hf if f"{prefix}_0f" in hf else cfg["t2b_hwp"]       # fourier_ideal is in [t2b_hwp]
    g = lambda k: np.array(src.get(f"{prefix}_{k}", np.zeros((4, 4))), dtype=float)[:3, :3].copy()   # no 2f: zero
    return dict(m0=g("0f"), a2=g("2f_amplitude"), p2=g("2f_phase"), a4=g("4f_amplitude"), p4=g("4f_phase"))


def evaluate(t, eta, sign=1.0):
    eta = np.asarray(eta)[..., None, None]
    return t["m0"] + t["a2"] * np.cos(2 * eta + sign * t["p2"]) + t["a4"] * np.cos(4 * eta + sign * t["p4"])


def lbs_kernel(t, rho, psi, xi, phi, s):
    tod = np.zeros(len(rho))
    c = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    compute_signal_for_one_detector(
        tod_det=tod, m0f=c(t["m0"]), m2f=c(t["a2"]), m4f=c(t["a4"]), rho=c(rho), psi=c(psi),
        mapT=c(s[:, 0]), mapQ=c(s[:, 1]), mapU=c(s[:, 2]),
        cos2Xi2Phi=float(np.cos(2 * xi - 2 * phi)), sin2Xi2Phi=float(np.sin(2 * xi - 2 * phi)),
        phi=float(phi), xi=float(xi), apply_non_linearity=False, g_one_over_k=0.0,
        add_2f_hwpss=False, amplitude_2f_k=0.0, phases_2f=c(t["p2"]), phases_4f=c(t["p4"]))
    return tod


def scanvolver_pencil(t, eta, psi_b, s, sign=1.0, transpose=False):
    m = evaluate(t, eta, sign)
    if transpose:
        m = np.swapaxes(m, -1, -2)
    return np.einsum("i,nij,njk,nk->n", E, m, rot(psi_b), s)


def to_beam_frame(t, d, npts=64):
    """R(d) T(eta + d) R(-d) as a 0f/2f/4f table, by FFT over eta."""
    eta = 2 * np.pi * np.arange(npts) / npts
    m = rot(d) @ evaluate(t, eta + d) @ rot(-d)
    c = np.fft.rfft(m, axis=0) / npts
    other = float(max(np.abs(c[h]).max() for h in range(c.shape[0]) if h not in (0, 2, 4)))
    new = dict(m0=c[0].real.copy(), a2=2 * np.abs(c[2]), p2=np.angle(c[2]), a4=2 * np.abs(c[4]), p4=np.angle(c[4]))
    back = float(np.abs(evaluate(new, eta) - m).max())
    return new, other, back


nb = 20000
rho = rng.uniform(-np.pi, np.pi, nb)
psi_b0 = rng.uniform(-np.pi, np.pi, nb)
sb = rng.normal(size=(nb, 3)) * np.array([1.0, 0.3, 0.3])
part_b = {}
for tname in ("fourier", "fourier_ideal"):
    t = table(tname)
    rows = {}
    for xi, phi in ((0.0, 0.0), (0.6, 0.6), (-1.1, -1.1), (0.6, 0.0), (0.0, 0.4), (0.3, -0.5), (1.2, 0.2)):
        ref = lbs_kernel(t, rho, psi_b0, xi, phi, sb)
        same = scanvolver_pencil(t, rho - xi, psi_b0 + xi, sb)
        moved, other, back = to_beam_frame(t, xi - phi)
        rows[f"xi={xi:+.1f},phi={phi:+.1f}"] = {
            "same_table": rel(same, ref),
            "beam_frame_table": rel(scanvolver_pencil(moved, rho - xi, psi_b0 + xi, sb), ref),
            "beam_frame_table_other_harmonics": other, "beam_frame_table_roundtrip": back,
            "beam_frame_table_change": float(max(np.abs(moved[k] - t[k]).max() for k in ("m0", "a2", "a4"))),
        }
    ref0 = lbs_kernel(t, rho, psi_b0, 0.0, 0.0, sb)
    rows["wrong_at_xi=phi=0"] = {
        "phase_sign": rel(scanvolver_pencil(t, rho, psi_b0, sb, sign=-1.0), ref0),
        "transpose": rel(scanvolver_pencil(t, rho, psi_b0, sb, transpose=True), ref0),
        "eta=-rho": rel(scanvolver_pencil(t, -rho, psi_b0, sb), ref0),
        "eta=2rho": rel(scanvolver_pencil(t, 2 * rho, psi_b0, sb), ref0),
        "psi_B=-psi": rel(scanvolver_pencil(t, rho, -psi_b0, sb), ref0),
    }
    xi, phi = 0.6, 0.0
    ref = lbs_kernel(t, rho, psi_b0, xi, phi, sb)
    rows["alternatives_at_xi=+0.6,phi=+0.0"] = {
        "eta=rho-phi,psi_B=psi+phi": rel(scanvolver_pencil(t, rho - phi, psi_b0 + phi, sb), ref),
        "eta=rho,psi_B=psi": rel(scanvolver_pencil(t, rho, psi_b0, sb), ref),
    }
    part_b[tname] = rows
out["B_lbs_hwp_harmonics_vs_scanvolver"] = part_b
out["versions"] = {"litebird_sim": lbs.__version__, "healpy": hp.__version__}
Path(out_path).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
