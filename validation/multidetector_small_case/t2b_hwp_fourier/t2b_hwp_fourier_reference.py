"""T2b-HWP-Fourier reference: 0f/2f/4f focal-plane HWP tables from litebird_sim.

    python -I t2b_hwp_fourier_reference.py CONFIG INPUT_DIR ANGLES_DIR OUTPUT_DIR

CONFIG from make_fourier_config.py. INPUT_DIR holds the T1 sky_alm.h5 and beam_alm.h5,
ANGLES_DIR the hwp_angles_<name>.h5 of generate_hwp_angles.jl (as for T2b-HWP).

A detector's TOD is linear in the Mueller matrix acting in its beam frame, and that
matrix enters sample by sample. For a time-dependent M(eta) therefore
    d(t) = sum_{a,b in IQU} M_ab(eta_t) d_ab(t),
with d_ab the litebird_sim MuellerConvolver TOD of the unit matrix E_ab at alpha = 0
(no HWP rotation inside litebird_sim; same call as T2b-HWP otherwise: lmax,
kmax = bnmax, double precision, epsilon from the config). V is zero on sky and beam,
so V entries cannot contribute; the tables must have zero V row and column except VV.
M(eta) is evaluated per sample from its definition, not from Scanvolver's internal
five-element decomposition:
- "fourier": M0f + A2 cos(2 eta + phi2) + A4 cos(4 eta + phi4) ([t2b_hwp_fourier]);
- "rotating": R(-eta) M R(eta) for [t2b_hwp].mueller, R the Stokes rotation (reference
  for Scanvolver's fourier_rotating and mueller runs).

Checks before anything is written (otherwise t2b_hwp_fourier_reference_failed.json, exit 1):
- the "rotating" sum equals litebird_sim's own MuellerConvolver(M, alpha = eta) within
  rotation_self_check_max_rel (max |diff| / max |d|), and the opposite rotation
  R(eta) M R(-eta) differs by more than rotation_wrong_min. This shows that alpha = 0 is
  the beam frame and that litebird_sim rotates as R(-alpha) M R(alpha);
- the fourier_rotating table, evaluated by the table formula, equals R(-eta) M R(eta)
  at every sample within table_formula_max_abs;
- Falcons eta equals start + offset + omega (t - t_sim), wrapped (as T2b-HWP).

Negative controls from the same elementary TODs: for "fourier", "no_2f" (A2 = 0),
"phase_sign" (phi -> -phi) and "transpose" (rows and columns swapped); for "rotating",
"opposite_rotation".

Maps as t2b_hwp_reference.py: per pixel, sum_t w v v^T m = sum_t w v d with
v = (1, cos 2chi, sin 2chi), chi = litebird_sim's _get_pol_angle (2 alpha - pol_angle + psi),
and Scanvolver's mask rule. Writes t2b_hwp_fourier_reference.h5: /<model>/{combined (sky,
IQU, pixel), single (detector, sky, IQU, pixel), inverse_condition, weight_sum} for
fourier and rotating, /negative/<name>/combined; NaN unseen, RING order. Also
t2b_hwp_fourier_reference_summary.json.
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
target = out / "t2b_hwp_fourier_reference.h5"
failed = out / "t2b_hwp_fourier_reference_failed.json"
for path in (target, failed):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")

h, hf, tol = cfg["t2b_hwp"], cfg["t2b_hwp_fourier"], cfg["tolerance"]
nside, lmax, bnmax = (cfg["harmonics"][k] for k in ("nside", "lmax", "bnmax"))
npix = hp.nside2npix(nside)
rcond = cfg["convolution"]["rcond"]
epsilon = tol["t2b_hwp_reference_epsilon"]
nthreads = 16
detectors = cfg["detector"]
weights = np.array([d["weight"] for d in detectors], dtype=float)
m_fixed = np.array(h["mueller"], dtype=float)


def table(prefix):
    t = {k: np.array(hf[f"{prefix}_{k}"], dtype=float) for k in ("0f", "2f_amplitude", "2f_phase", "4f_amplitude", "4f_phase")}
    for k, v in t.items():
        assert v.shape == (4, 4)
        off = v.copy()
        if k == "0f":
            off[3, 3] = 0.0
        assert not off[3].any() and not off[:, 3].any(), f"{prefix}_{k}: V row or column not zero"
    return t


fourier, rotating_table = table("fourier"), table("fourier_rotating")
assert not m_fixed[3, :3].any() and not m_fixed[:3, 3].any()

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


def tod(ptg, alpha, sky, beam, mueller):
    conv = MuellerConvolver(slm=sky, blm=beam, mueller=mueller, lmax=lmax, kmax=bnmax,
                            single_precision=False, epsilon=epsilon, nthreads=nthreads)
    return conv.signal(ptg=ptg, alpha=alpha, strict_typing=True)


def table_matrix(t, eta, sign=1.0, with_2f=True):
    """IQU block of the table at every sample, shape (n, 3, 3)."""
    e = eta[:, None, None]
    g = lambda k: t[k][:3, :3]
    m = g("0f") + g("4f_amplitude") * np.cos(4 * e + sign * g("4f_phase"))
    if with_2f:
        m = m + g("2f_amplitude") * np.cos(2 * e + sign * g("2f_phase"))
    return m


def rotation(x):
    c, s = np.cos(2 * x), np.sin(2 * x)
    r = np.zeros((len(x), 3, 3))
    r[:, 0, 0] = 1.0
    r[:, 1, 1], r[:, 1, 2], r[:, 2, 1], r[:, 2, 2] = c, s, -s, c
    return r


def contract(mt, elementary):
    """d(t) = sum_ab M_ab(t) d_ab(t); mt (n, 3, 3), elementary (9, n)."""
    return np.einsum("nk,kn->n", mt.reshape(len(mt), 9), elementary)


def geometry(ptg, chi):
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
    return dict(pix=pix, c2=c2, s2=s2, hits=hits, a=a, e2=bc(c2) + 1j * bc(s2),
                e4=bc(np.cos(4 * chi)) + 1j * bc(np.sin(4 * chi)))


def rhs(g, tods):
    bc = lambda w: np.bincount(g["pix"], weights=w, minlength=npix)
    return np.stack([np.stack([bc(x), bc(x * g["c2"]), bc(x * g["s2"])], axis=-1) for x in tods])


def solve(geoms, bs, ws):
    weight_sum = sum(w * g["hits"] for g, w in zip(geoms, ws))
    a = sum(w * g["a"] for g, w in zip(geoms, ws))
    b = sum(w * x for x, w in zip(bs, ws))
    seen = weight_sum > 0
    h2 = np.where(seen, sum(w * g["e2"] for g, w in zip(geoms, ws)) / np.where(seen, weight_sum, 1), 0)
    h4 = np.where(seen, sum(w * g["e4"] for g, w in zip(geoms, ws)) / np.where(seen, weight_sum, 1), 0)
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


models = ("fourier", "rotating")
negatives = {"no_2f": "fourier", "phase_sign": "fourier", "transpose": "fourier", "opposite_rotation": "rotating"}
started = time.time()
checks = dict(eta_formula_max_abs_rad={}, rotation_self_check_max_rel={}, rotation_wrong_rel={},
              table_formula_max_abs={})
geoms, bs = [], {k: [] for k in (*models, *negatives)}
units = [(a, b) for a in range(3) for b in range(3)]
for d, det in enumerate(detectors):
    ptg, eta, eta_err = load(d, det)
    checks["eta_formula_max_abs_rad"][det["name"]] = eta_err
    zero = np.zeros_like(eta)
    elementary, direct = [], []
    for s in range(nsky):
        rows = []
        for a, b in units:
            unit = np.zeros((4, 4))
            unit[a, b] = 1.0
            rows.append(tod(ptg, zero, skies[s], beams[d], unit))
        elementary.append(np.stack(rows))
        direct.append(tod(ptg, eta, skies[s], beams[d], m_fixed))
    r_plus, r_minus = rotation(eta), rotation(-eta)
    mt = {
        "fourier": table_matrix(fourier, eta),
        "rotating": np.einsum("nij,jk,nkl->nil", r_minus, m_fixed[:3, :3], r_plus),
        "no_2f": table_matrix(fourier, eta, with_2f=False),
        "phase_sign": table_matrix(fourier, eta, sign=-1.0),
        "opposite_rotation": np.einsum("nij,jk,nkl->nil", r_plus, m_fixed[:3, :3], r_minus),
    }
    mt["transpose"] = np.swapaxes(mt["fourier"], 1, 2)
    checks["table_formula_max_abs"][det["name"]] = float(np.abs(table_matrix(rotating_table, eta) - mt["rotating"]).max())
    g = geometry(ptg, _get_pol_angle(ptg, eta, det["pol_angle_rad"]))
    geoms.append(g)
    for name, m in mt.items():
        tods = [contract(m, elementary[s]) for s in range(nsky)]
        if name in ("rotating", "opposite_rotation"):
            rel = max(float(np.abs(x - y).max() / np.abs(y).max()) for x, y in zip(tods, direct))
            key = "rotation_self_check_max_rel" if name == "rotating" else "rotation_wrong_rel"
            checks[key][det["name"]] = rel
        bs[name].append(rhs(g, tods))
    del elementary, direct, mt
seconds = time.time() - started

passes = dict(
    eta_formula=all(v <= tol["t2b_hwp_eta_formula_max_abs_rad"] for v in checks["eta_formula_max_abs_rad"].values()),
    rotation_self_check=all(v <= hf["rotation_self_check_max_rel"] for v in checks["rotation_self_check_max_rel"].values()),
    rotation_wrong_rejected=all(v > hf["rotation_wrong_min"] for v in checks["rotation_wrong_rel"].values()),
    table_formula=all(v <= hf["table_formula_max_abs"] for v in checks["table_formula_max_abs"].values()),
)
if not all(passes.values()):
    failed.write_text(json.dumps(dict(checks=checks, passes=passes, epsilon=epsilon), indent=2))
    print(f"t2b_hwp_fourier_reference: checks failed: {passes} {checks}", file=sys.stderr)
    sys.exit(1)

results = {}
for name in models:
    combined, inverse_condition, weight_sum = solve(geoms, bs[name], weights)
    single = np.stack([solve([g], [x], [w])[0] for g, x, w in zip(geoms, bs[name], weights)])
    results[name] = dict(combined=combined, single=single, inverse_condition=inverse_condition, weight_sum=weight_sum)
negative_maps = {name: solve(geoms, bs[name], weights)[0] for name in negatives}


def error(m, ref):
    valid = np.isfinite(m) & np.isfinite(ref)
    return max(float(np.abs(m[s, k][valid[s, k]] - ref[s, k][valid[s, k]]).max() / np.abs(ref[s, k][valid[s, k]]).max())
               for s in range(ref.shape[0]) for k in range(3))


with h5py.File(target, "x") as f:
    for name, r in results.items():
        for key, value in r.items():
            f[f"{name}/{key}"] = value
    for name, value in negative_maps.items():
        f[f"negative/{name}/combined"] = value
        f[f"negative/{name}"].attrs["model"] = negatives[name]
    f.attrs.update(
        case_id=cfg["case_id"], epsilon=epsilon, lmax=lmax, kmax=bnmax, rcond=rcond,
        detectors=",".join(d["name"] for d in detectors), weights=weights,
        hwp_angular_speed_radpsec=h["angular_speed_radpsec"], hwp_start_angle_rad=h["start_angle_rad"],
        hwp_angle_offset_rad=np.array(h["hwp_angle_offset_rad"]),
        start_time_simulation_s=h["start_time_simulation_s"], mueller_fixed=m_fixed,
        tod="sum_ab M_ab(eta) x litebird_sim MuellerConvolver(E_ab, alpha = 0)",
        binning_angle="litebird_sim _get_pol_angle: 2 alpha - pol_angle + psi",
        ducc0_version=ducc0.__version__, litebird_sim_version=lbs.__version__,
        pixel_order="RING, index 0 = HEALPix pixel 0", unseen="NaN",
    )
summary = dict(
    epsilon=epsilon, seconds=seconds, checks=checks, passes=passes,
    valid_pixels_combined={c: int(np.isfinite(r["combined"][0, 0]).sum()) for c, r in results.items()},
    negative_vs_model={name: error(value, results[negatives[name]]["combined"]) for name, value in negative_maps.items()},
    ducc0_version=ducc0.__version__, litebird_sim_version=lbs.__version__,
)
(out / "t2b_hwp_fourier_reference_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
