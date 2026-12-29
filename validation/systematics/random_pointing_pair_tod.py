"""Exact finite-offset TOD of a co-pointed HWP pair with per-detector pointing jitter.

Detector A is the single detector of the earlier runs (name "compare", Philox
seeds 42..45); detector B is the physically separate orthogonal analyzer
(orientation +90 deg, its own name and seeds 142..145, so its stream key
differs). Both keep the nominal pixel, nominal analyzer angle and HWP phase.

For every detector X, seed i and kind, the raw RHS of the T-only and P-only
signal perturbations is binned with X's own nominal weights
(1, cos chi_X, sin chi_X), chi_X = 2 psi_X + 4 eta, exactly as a Scanvolver
single-detector run of X would:
  actual         finite rigid offset at the actual sample position (exact)
  center_finite  the same finite offset applied to the pixel-centre attitude
  linear_center  the SBM first-order pixel-centre model (public abs_pointing)
and for pair 0 the antithetic even part 0.5 [d(+delta) + d(-delta)] - d(0).
The half difference D = (d_A - d_B)/2 and the common (rho=1) control are
formed in the analysis.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import h5py
import healpy as hp
import numpy as np
from ducc0.sht.experimental import synthesis_general
from random_pointing_tod import shifted_attitude
from random_pointing_pair_pilot import read_pair_stream

KINDS = ("actual", "center_finite", "linear_center")


def main(args):
    sys.path.insert(0, str(args.sbm_source))
    import sbm
    from sbm import systematics as sy
    from sbm.conventions import synthesis_phase
    nside = 512; npix = hp.nside2npix(nside); lmax = 1200; total = 157788000
    kinds = args.kinds
    seeds_a, seeds_b = args.seeds_a, args.seeds_b
    assert len(seeds_a) == len(seeds_b) and not set(seeds_a) & set(seeds_b)
    nseed = len(seeds_a)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "pair_tod_rhs.h5"
    if destination.exists():
        raise FileExistsError(destination)
    with h5py.File(args.fixture / "lmax1200/fixture.h5") as f:
        raw = f["sky"][:].T; window = f["window"][:]
    alms = np.ascontiguousarray([hp.almxfl(raw[i], window[:, i]) for i in range(3)])
    theta_c, phi_c = hp.pix2ang(nside, np.arange(npix))

    def synth(loc):
        loc = np.ascontiguousarray(loc)
        t = synthesis_general(alm=alms[:1], spin=0, lmax=lmax, loc=loc, epsilon=1e-11, nthreads=args.threads)[0]
        qu = synthesis_general(alm=alms[1:], spin=2, lmax=lmax, loc=loc, epsilon=1e-11, nthreads=args.threads)
        return t, qu[0], qu[1]
    tc, qc, uc = synth(np.column_stack((theta_c, phi_c)))
    units = None
    if "linear_center" in kinds:
        units = []
        for keep in ("t", "p"):
            sub = alms.copy()
            if keep == "t": sub[1:] = 0
            else: sub[0] = 0
            sky = sbm.Sky.from_alm(sub, nside)
            models = [sy.abs_pointing(sky, 1., chi) for chi in (0., np.pi / 2)]
            units.append([{c: np.asarray(m.component(*c)) for c in m.couples if np.any(m.component(*c))} for m in models])

    def center_gradients(pix, psi, eta):
        couples = {c for sig in units for axis in sig for c in axis}
        phases = {k: synthesis_phase(*k, psi, eta) for k in couples}
        grads = []
        for signal in units:
            g = []
            for axis in signal:
                v = np.zeros(len(pix))
                for k, field in axis.items():
                    v += (1 if k == (0, 0) else 2) * np.real(field[pix] * phases[k])
                g.append(v)
            grads.append(g)
        return grads

    rhs = {det: {k: np.zeros((nseed, 2, 3, npix)) for k in kinds} for det in "AB"}
    even = {det: np.zeros((2, 3, npix)) for det in "AB"} if args.antithetic else None
    hits = np.zeros(npix, np.int64)
    moments = {det: np.zeros((4, npix)) for det in "AB"}
    def bin_rhs(target, pix, dt, dp, c, s):
        for signal, value in zip(target, (dt, dp)):
            for row, w in zip(signal, (value, value * c, value * s)):
                row += np.bincount(pix, w, minlength=npix)
    max_dev = 0.0; dpsi_err = 0.0
    start = time.monotonic(); processed = 0
    for s0, p, eta, psi_b, dev, offa, offb in read_pair_stream(
            args.fixture / "gaussian_scan_config.toml", args.sigma_arcsec, seeds_a, seeds_b,
            1, total, args.chunk, name_b=args.name_b, dorient=90.0, log=out / "tod_stream.log"):
        n = len(p)
        max_dev = max(max_dev, dev)
        dpsi = np.angle(np.exp(1j * (psi_b - p[:, 2])))
        dpsi_err = max(dpsi_err, float(np.max(np.abs(dpsi - np.pi / 2))))
        assert dev < 1e-12 and dpsi_err < 1e-9, (dev, dpsi_err)
        pix = hp.ang2pix(nside, p[:, 0], p[:, 1])
        hits += np.bincount(pix, minlength=npix)
        t0, q0, u0 = synth(p[:, :2])
        psis = {"A": p[:, 2], "B": psi_b}
        offs = {"A": offa, "B": offb}
        nominal = {}; weights = {}
        for det in "AB":
            chi = 2 * psis[det] + 4 * eta
            c, s = np.cos(chi), np.sin(chi)
            weights[det] = (c, s)
            for row, w in zip(moments[det], (c, s, c * c - s * s, 2 * c * s)):
                row += np.bincount(pix, w, minlength=npix)
            nominal[det] = (q0 * c + u0 * s, qc[pix] * c + uc[pix] * s)
        # Gather every finite-offset position of this chunk into one synthesis.
        jobs = []
        for det in "AB":
            att = np.column_stack((p[:, 0], p[:, 1], psis[det]))
            catt = np.column_stack((theta_c[pix], phi_c[pix], psis[det]))
            for i, o in enumerate(offs[det]):
                if "actual" in kinds: jobs.append((det, i, "actual", att, o[:, 0], o[:, 1]))
                if "center_finite" in kinds: jobs.append((det, i, "center_finite", catt, o[:, 0], o[:, 1]))
            if args.antithetic:
                jobs.append((det, 0, "minus", att, -offs[det][0][:, 0], -offs[det][0][:, 1]))
        locs, angs = [], []
        for _, _, _, att, dx, dy in jobs:
            loc, psi1 = shifted_attitude(att, dx, dy)
            locs.append(loc); angs.append(psi1)
        T, Q, U = synth(np.concatenate(locs))
        plus_cache = {}
        for j, (det, i, kind, _, _, _) in enumerate(jobs):
            sl = slice(j * n, (j + 1) * n)
            chi1 = 2 * angs[j] + 4 * eta
            t1 = T[sl]; p1 = Q[sl] * np.cos(chi1) + U[sl] * np.sin(chi1)
            c, s = weights[det]
            if kind == "center_finite":
                dt, dp = t1 - tc[pix], p1 - nominal[det][1]
            else:
                dt, dp = t1 - t0, p1 - nominal[det][0]
            if kind == "minus":
                pt, pp = plus_cache[det]
                bin_rhs(even[det], pix, .5 * (pt + dt), .5 * (pp + dp), c, s)
                continue
            bin_rhs(rhs[det][kind][i], pix, dt, dp, c, s)
            if kind == "actual" and i == 0:
                plus_cache[det] = (dt, dp)
        del T, Q, U, locs
        if "linear_center" in kinds:
            for det in "AB":
                g = center_gradients(pix, psis[det], eta)
                c, s = weights[det]
                for i, o in enumerate(offs[det]):
                    dx, dy = o.T
                    bin_rhs(rhs[det]["linear_center"][i], pix, g[0][0] * dx + g[0][1] * dy,
                            g[1][0] * dx + g[1][1] * dy, c, s)
        processed += n
        print("Samples", processed, "/", total, "elapsed", round(time.monotonic() - start, 1), flush=True)
    np.testing.assert_equal(hits.sum(), total)
    with h5py.File(destination, "x") as f:
        f["hits"] = hits
        for det in "AB":
            f[f"{det}/moments"] = moments[det]
            for k in kinds:
                f[f"{det}/{k}"] = rhs[det][k]
            if even is not None:
                f[f"{det}/even"] = even[det]
        f["A/seeds"] = seeds_a; f["B/seeds"] = seeds_b
        f.attrs.update(dict(sigma_arcsec_per_axis_per_detector=args.sigma_arcsec, name_a="compare",
            name_b=args.name_b, orientation_offset_deg_b=90.0, nside=nside, lmax=lmax,
            samples=total, fixture=str(args.fixture.resolve()), kinds=json.dumps(list(kinds)),
            max_boresight_chord_b_minus_a=max_dev, max_abs_psi_b_minus_psi_a_minus_half_pi=dpsi_err,
            antithetic_pair_index=0 if args.antithetic else -1,
            rhs_layout="[seed, signal(T-only,P-only), row(1,cos chi_X,sin chi_X), pixel], own detector weights"))
    print("COMPLETE", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fixture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("sbm_source", type=Path)
    p.add_argument("--seeds-a", type=int, nargs="+", default=[42, 43, 44, 45])
    p.add_argument("--seeds-b", type=int, nargs="+", default=[142, 143, 144, 145])
    p.add_argument("--name-b", default="compare_B")
    p.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    p.add_argument("--no-antithetic", dest="antithetic", action="store_false")
    p.add_argument("--sigma-arcsec", type=float, default=10.)
    p.add_argument("--chunk", type=int, default=1_000_000)
    p.add_argument("--threads", type=int, default=30)
    main(p.parse_args())
