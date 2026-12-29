"""First-order jitter covariance evaluated at actual scan sample positions.

For independent isotropic jitter, each sample has scalar variance
sigma^2 (g_x^2 + g_y^2). Project this variance through the nominal
least-squares map estimator and compare the resulting Q/U trace with
the identical calculation using gradients at pixel centres.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import h5py
import healpy as hp
import numpy as np
from ducc0.sht.experimental import synthesis_general
from gaussian_tod_oracle import chunks
from i2p_estimators import condition_mask, normal


def main(args):
    sys.path.insert(0, str(args.sbm_source))
    import sbm
    from sbm.conventions import ETH_PHASE, synthesis_phase

    folder = args.root / f"lmax{args.lmax}"
    with h5py.File(folder / "fixture.h5") as f:
        sky = f["sky"][:].T
        window = f["window"][:]
    alm = np.asarray([hp.almxfl(a, window[:, i]) for i, a in enumerate(sky)])
    with h5py.File(args.root / "hmaps.h5") as f:
        hits = f["hits"][:]
        pairs = [tuple(x) for x in f["pairs"][:]]
        def moment(pair):
            i = pairs.index(pair)
            return (f["real"][i, :] + 1j * f["imag"][i, :]) / hits
        h2 = moment((2, 4))
        h4 = moment((4, 8))
    npix = len(hits)
    nside = hp.npix2nside(npix)
    valid = condition_mask(h2, h4)
    assert np.all(hits > 0) and np.all(valid)
    total = int(hits.sum())
    sigma2 = np.deg2rad(args.sigma_arcsec / 3600) ** 2

    ell = np.arange(args.lmax + 1.0)
    weights = [
        np.sqrt(ell * (ell + 1)),
        np.sqrt(np.maximum((ell - 2) * (ell + 3), 0)),
        np.sqrt(np.maximum((ell + 2) * (ell - 1), 0)),
    ]
    sources = [(alm[0], np.zeros_like(alm[0])), (alm[1], alm[2]), (alm[1], alm[2])]
    derivatives = [
        np.asarray([hp.almxfl(a, weight) for a in source])
        for weight, source in zip(weights, sources)
    ]
    signs = [-ETH_PHASE, ETH_PHASE, -np.conj(ETH_PHASE)]

    def at_positions(loc):
        loc = np.ascontiguousarray(loc)
        result = []
        for derivative, spin, sign in zip(derivatives, (1, 3, 1), signs):
            fields = synthesis_general(alm=derivative, spin=spin, lmax=args.lmax,
                                       loc=loc, epsilon=1e-11, nthreads=args.threads)
            result.append(sign * (fields[0] + 1j * fields[1]))
        return result

    sky_model = sbm.Sky.from_alm(alm, nside)
    at_centres = [np.asarray(sky_model.eth_i), np.asarray(sky_model.eth_p),
                  np.asarray(sky_model.eth_bar_p)]
    probe = np.linspace(0, npix - 1, 1024, dtype=int)
    for field, reference in zip(at_positions(np.column_stack(hp.pix2ang(nside, probe))), at_centres):
        error = np.linalg.norm(field - reference[probe]) / np.linalg.norm(reference[probe])
        assert error < 1e-8, error
        print("Gradient synthesis relative error", error, flush=True)

    def variances(fields, psi, eta):
        intensity, raised, lowered = fields
        t = intensity * synthesis_phase(1, 0, psi, eta)
        p3 = raised * synthesis_phase(3, 4, psi, eta)
        p1 = lowered * synthesis_phase(1, 4, psi, eta)
        tx, ty = -t.real, -t.imag
        px, py = -.5 * (p3 + p1).real, .5 * (p1 - p3).imag
        return sigma2 * np.array([
            tx * tx + ty * ty,
            px * px + py * py,
            (tx + px) ** 2 + (ty + py) ** 2,
        ])

    # Validate derivative conventions against SBM's public first-order field.
    from sbm import systematics
    psi = np.linspace(0, 2, len(probe))
    eta = np.linspace(0, 1, len(probe))
    check_fields = [field[probe] for field in at_centres]
    expected = variances(check_fields, psi, eta)[2]
    direct = np.zeros_like(expected)
    for azimuth in (0, np.pi / 2):
        model = systematics.abs_pointing(sky_model, 1., azimuth)
        gradient = np.zeros_like(expected)
        for n, m in model.couples:
            gradient += (1 if (n, m) == (0, 0) else 2) * np.real(
                np.asarray(model.component(n, m))[probe] * synthesis_phase(n, m, psi, eta))
        direct += sigma2 * gradient ** 2
    np.testing.assert_allclose(expected, direct, atol=1e-12, rtol=1e-10)

    mc, ms, a2, b2, c2 = normal(h2, h4)
    a3, b3, c3 = a2 - mc ** 2, b2 - mc * ms, c2 - ms ** 2
    fit_parameters = []
    for dim, a, b, c in ((2, a2, b2, c2), (3, a3, b3, c3)):
        denom = (a * c - b * b) * hits
        fit_parameters.append((dim, a / denom, b / denom, c / denom))

    traces = np.zeros((2, 3, 2, npix))
    counted = np.zeros(npix, np.int64)
    processed = 0
    start = time.monotonic()
    for p, eta in chunks(args, total):
        pix = hp.ang2pix(nside, p[:, 0], p[:, 1])
        counted += np.bincount(pix, minlength=npix)
        psi = p[:, 2]
        angle = 2 * psi + 4 * eta
        cosine, sine = np.cos(angle), np.sin(angle)
        variance = [
            variances(at_positions(p[:, :2]), psi, eta),
            variances([field[pix] for field in at_centres], psi, eta),
        ]
        for fit, (dim, a, b, c) in enumerate(fit_parameters):
            x, y = (cosine, sine) if dim == 2 else (cosine - mc[pix], sine - ms[pix])
            q = c[pix] * x - b[pix] * y
            u = a[pix] * y - b[pix] * x
            weight = q * q + u * u
            for s, v in enumerate(variance):
                for case, vv in enumerate(v):
                    traces[s, case, fit] += np.bincount(pix, vv * weight, minlength=npix)
        processed += len(p)
        print("Covariance samples", processed, "/", total, "elapsed", round(time.monotonic()-start, 1), flush=True)
    np.testing.assert_array_equal(counted, hits)

    result = {}
    omega = 4 * np.pi / npix
    theta, phi = hp.pix2ang(nside, np.arange(npix))
    galactic_theta, _ = hp.Rotator(coord=["E", "G"])(theta, phi)
    plane = np.abs(np.pi / 2 - galactic_theta) < np.deg2rad(20)
    with h5py.File(folder / "sbm_predictions.h5") as sbm_cov:
        for case, name in enumerate(("temperature_only", "common_pair_polarization", "single_full")):
            for fit, dim in enumerate((2, 3)):
                exact, center = traces[:, case, fit]
                sbm_trace = sbm_cov[name][str(dim)]["variance_qu"][:].sum(axis=0)
                relative_error = np.linalg.norm(center - sbm_trace) / np.linalg.norm(sbm_trace)
                assert relative_error < 2e-8, (name, dim, relative_error)
                result[f"{name}_{dim}"] = dict(
                    actual_position_white=float(omega * exact.mean() / 2),
                    sbm_white=float(omega * sbm_trace.mean() / 2),
                    actual_over_sbm=float(exact.sum() / sbm_trace.sum()),
                    center_covariance_relative_error=float(relative_error),
                    actual_plane_over_sbm=float(exact[plane].sum() / sbm_trace[plane].sum()),
                    actual_high_latitude_over_sbm=float(exact[~plane].sum() / sbm_trace[~plane].sum()),
                )
    (args.root / "first_order_position_covariance.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("sbm_source", type=Path)
    p.add_argument("--lmax", type=int, default=1200)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--chunk", type=int, default=2_500_000)
    p.add_argument("--sigma-arcsec", type=float, default=10.)
    args = p.parse_args()
    args.scan_h5 = None
    args.centered = False
    args.stream_log = "first_order_covariance_scan.log"
    main(args)

