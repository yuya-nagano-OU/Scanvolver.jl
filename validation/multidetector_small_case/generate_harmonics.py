"""Generate the sky and beam harmonic coefficients of the small case.

    python -I generate_harmonics.py config.toml OUTPUT_DIR

sky_alm.h5:  alm_teb (sky, 3, nalm) complex128, healpy packing with mmax = lmax.
beam_alm.h5: blm_teb (beam, 3, nalm) complex128 in the same full packing (zeros for
             m > bnmax), plus blm_teb_mmax (beam, 3, nalm_bnmax) as litebird_sim
             returned it. Beam order follows the [[detector]] order in the config.
Existing files are never overwritten.
"""

import sys
import tomllib
from pathlib import Path

import h5py
import healpy as hp
import litebird_sim as lbs
import numpy as np

config_path, output_dir = sys.argv[1:]
cfg = tomllib.loads(Path(config_path).read_text())
out = Path(output_dir)
out.mkdir(parents=True, exist_ok=True)
lmax = cfg["harmonics"]["lmax"]
bnmax = cfg["harmonics"]["bnmax"]
nalm = hp.Alm.getsize(lmax)


def spectra(sky):
    ell = np.arange(lmax + 1, dtype=float)
    tt = sky["tt_amplitude"] * (sky["l_knee"] / (ell + sky["l_knee"])) ** 2
    tt[: sky["lmin"]] = 0.0
    ee = sky["ee_over_tt"] * tt
    bb = sky["bb_over_tt"] * tt
    te = sky["te_correlation"] * np.sqrt(tt * ee)
    return tt, ee, bb, te


def gaussian_alm(seed, tt, ee, bb, te):
    """Gaussian (T, E, B) alms with an explicit, numpy-version-stable recipe.

    For every (l, m), m ascending then l ascending: draw (T, E) from the 2x2
    covariance via Cholesky, then B. m = 0 is real with variance C_l; m > 0 has
    independent real and imaginary parts with variance C_l / 2 each.
    """
    rng = np.random.default_rng(seed)
    alm = np.zeros((3, nalm), dtype=np.complex128)
    for m in range(lmax + 1):
        for ell in range(m, lmax + 1):
            if tt[ell] == 0.0:
                continue
            idx = hp.Alm.getidx(lmax, ell, m)
            cov = np.array([[tt[ell], te[ell]], [te[ell], ee[ell]]])
            chol = np.linalg.cholesky(cov)
            if m == 0:
                z = rng.standard_normal(3)
                alm[0:2, idx] = chol @ z[:2]
                alm[2, idx] = np.sqrt(bb[ell]) * z[2]
            else:
                zr = rng.standard_normal(3) / np.sqrt(2.0)
                zi = rng.standard_normal(3) / np.sqrt(2.0)
                alm[0:2, idx] = chol @ zr[:2] + 1j * (chol @ zi[:2])
                alm[2, idx] = np.sqrt(bb[ell]) * (zr[2] + 1j * zi[2])
    return alm


def refuse_existing(path):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


sky_cfg = cfg["sky"]
assert len(sky_cfg["seeds"]) == sky_cfg["count"]
tt, ee, bb, te = spectra(sky_cfg)
skies = np.stack([gaussian_alm(seed, tt, ee, bb, te) for seed in sky_cfg["seeds"]])
sky_path = out / "sky_alm.h5"
refuse_existing(sky_path)
with h5py.File(sky_path, "x") as f:
    f["alm_teb"] = skies
    f["cl_tt_ee_bb_te"] = np.stack([tt, ee, bb, te])
    f.attrs.update(
        lmax=lmax, mmax=lmax, packing="healpy", rows="T,E,B",
        coordinates=cfg["harmonics"]["coordinates"], seeds=np.array(sky_cfg["seeds"]),
        recipe="numpy default_rng per seed; (l,m) loop m-major; Cholesky of [[TT,TE],[TE,EE]]",
        numpy_version=np.__version__, healpy_version=hp.__version__,
    )
print(f"wrote {sky_path} shape={skies.shape}")

beams_mmax = []
beams_full = []
for det in cfg["detector"]:
    sh = lbs.gauss_beam_to_alm(
        lmax=lmax, mmax=bnmax, fwhm_rad=np.deg2rad(det["fwhm_deg"]),
        ellipticity=det["ellipticity"], psi_ell_rad=np.deg2rad(det["psi_ell_deg"]),
        psi_pol_rad=np.deg2rad(det["psi_pol_deg"]), cross_polar_leakage=0.0,
    )
    values = np.asarray(sh.values, dtype=np.complex128)
    assert values.shape == (3, hp.Alm.getsize(lmax, bnmax)), values.shape
    full = np.zeros((3, nalm), dtype=np.complex128)
    for m in range(bnmax + 1):
        for ell in range(m, lmax + 1):
            full[:, hp.Alm.getidx(lmax, ell, m)] = values[:, hp.Alm.getidx(lmax, ell, m)]
    # healpy's m-major packing makes the mmax = bnmax array a prefix of the full one.
    assert np.array_equal(full[:, : values.shape[1]], values)
    beams_mmax.append(values)
    beams_full.append(full)

beam_path = out / "beam_alm.h5"
refuse_existing(beam_path)
with h5py.File(beam_path, "x") as f:
    f["blm_teb"] = np.stack(beams_full)
    f["blm_teb_mmax"] = np.stack(beams_mmax)
    f.attrs.update(
        lmax=lmax, mmax_full=lmax, mmax_generated=bnmax, packing="healpy", rows="T,E,B",
        detectors=np.array([d["name"] for d in cfg["detector"]], dtype=h5py.string_dtype()),
        generator="litebird_sim.gauss_beam_to_alm", litebird_sim_version=lbs.__version__,
        frame="detector frame: beam along +z, polarisation reference along +x",
    )
print(f"wrote {beam_path} shape={np.stack(beams_full).shape}")
