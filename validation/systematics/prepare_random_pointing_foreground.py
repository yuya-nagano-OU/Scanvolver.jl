"""Prepare a CMB + dust + synchrotron pointing-jitter fixture from a CMB run."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import h5py
import healpy as hp
import numpy as np


def main(reference, output, dust, synchrotron, frequency_ghz):
    reference = reference.resolve()
    lmax = 1200
    base = reference / f"lmax{lmax}"
    target = output / f"lmax{lmax}"
    target.mkdir(parents=True)
    with h5py.File(base / "fixture.h5") as f:
        cmb = f["sky"][:].T
        window = f["window"][:]
        attributes = dict(f.attrs)
    assert attributes["lmax"] == lmax

    def read_component(path):
        alm = np.load(path)
        native_lmax = hp.Alm.getlmax(alm.shape[-1])
        assert alm.shape[0] == 3 and native_lmax >= lmax
        assert np.isfinite(alm).all()
        truncated = hp.resize_alm(alm, native_lmax, native_lmax, lmax, lmax)
        return np.asarray(truncated, dtype=np.complex128), native_lmax

    dust_alm, dust_lmax = read_component(dust)
    synch_alm, synch_lmax = read_component(synchrotron)
    # These stored foreground coefficients are in Galactic coordinates.
    foreground = hp.Rotator(coord=["G", "E"]).rotate_alm(
        dust_alm + synch_alm, lmax=lmax, mmax=lmax, inplace=False
    )
    sky = cmb + foreground
    assert np.isfinite(sky).all()
    np.testing.assert_allclose(np.imag(sky[:, :lmax + 1]), 0, atol=1e-12)
    attributes["foreground_frequency_ghz"] = frequency_ghz
    attributes["foreground_models"] = "d1+s1"
    with h5py.File(target / "fixture.h5", "x") as f:
        f.attrs.update(attributes)
        f["sky"] = sky.T
        f["window"] = window
        f["cmb"] = cmb.T
        f["foreground"] = foreground.T

    inputs = target / "inputs"
    inputs.mkdir()
    shutil.copyfile(base / "inputs" / "beam_alm.h5", inputs / "beam_alm.h5")
    t, p = sky.copy(), sky.copy()
    t[1:] = 0
    p[0] = 0
    with h5py.File(inputs / "sky_alm.h5", "x") as f:
        f["alm_teb"] = np.stack((t, p))
        f.attrs["coordinates"] = "Ecliptic"
        f.attrs["foreground_frequency_ghz"] = frequency_ghz
    for name in ("couples.txt", "gaussian_scan_config.toml"):
        shutil.copyfile(reference / name, output / name)
    (output / "hmaps.h5").symlink_to((reference / "hmaps.h5").resolve())
    (output / "SBM").symlink_to((reference / "SBM").resolve(), target_is_directory=True)

    ell = np.arange(lmax + 1)
    weight = (2 * ell + 1) * ell * (ell + 1)
    diagnostic = {}
    for name, alm in (("cmb", cmb), ("foreground", foreground), ("combined", sky)):
        cl = np.array([hp.alm2cl(hp.almxfl(a, window[:, i])) for i, a in enumerate(alm)])
        diagnostic[name] = {
            "temperature_gradient_power": float(cl[0] @ weight),
            "polarization_gradient_power": float((cl[1] + cl[2]) @ weight),
        }

    provenance = {
        "reference": str(reference),
        "frequency_ghz": frequency_ghz,
        "foreground_models": ["d1", "s1"],
        "foreground_files": [str(dust.resolve()), str(synchrotron.resolve())],
        "foreground_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in (dust, synchrotron)],
        "foreground_lmax_native": [dust_lmax, synch_lmax],
        "input_coordinates": "Galactic",
        "output_coordinates": "Ecliptic",
        "sky_lmax": lmax,
        "beam_fwhm_deg": float(attributes["beam_fwhm_deg"]),
        "gradient_power": diagnostic,
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("dust", type=Path)
    parser.add_argument("synchrotron", type=Path)
    parser.add_argument("--frequency-ghz", type=float, required=True)
    args = parser.parse_args()
    main(args.reference, args.output, args.dust, args.synchrotron, args.frequency_ghz)

