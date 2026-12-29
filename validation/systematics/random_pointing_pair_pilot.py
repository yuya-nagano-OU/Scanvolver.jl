"""Pilot for independent per-detector pointing jitter of a co-pointed HWP pair.

Checks, on a short contiguous segment of the real scan:
  * detector B (orientation +90 deg) is co-pointed with A and has psi_B = psi_A + pi/2;
  * the A (name "compare", seeds 42..) and B (own name, seeds 142..) Philox streams
    have the requested per-axis sigma and are mutually uncorrelated;
  * the common-offset pair (rho=1: B displaced to exactly the same sky point as A)
    has identically zero temperature in the half difference, D = P_A;
  * the independent pair (rho=0) has nonzero temperature leakage, with
    var(dT_-) = (var dT_A + var dT_B)/4, zero T/P cross covariance and
    first-order sigma^2 scaling.
On the full sky it checks that the public SBM pointing_jitter_covariance with a
sequence of two independent per-detector abs_pointing models equals
(cov_T + cov_P)/2 of the earlier single-detector predictions.
"""
import argparse
import functools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import h5py
import healpy as hp
import numpy as np
from ducc0.sht.experimental import synthesis_general
from random_pointing_tod import shifted_attitude

HERE = Path(__file__).resolve().parent
JULIA = os.path.expanduser("~/.juliaup/bin/julia")


def read_pair_stream(config, sigma_arcsec, seeds_a, seeds_b, first, count, chunk, name_b="compare_B",
                     dorient=90.0, log=None):
    command = [JULIA, "--project=notebook", "--threads=8", str(HERE / "stream_pair_jitter_pointings.jl"),
               str(config), str(chunk), str(sigma_arcsec), name_b, str(dorient),
               ",".join(map(str, seeds_a)), ",".join(map(str, seeds_b)), str(first), str(count)]
    err = open(log, "w") if log else subprocess.DEVNULL
    proc = subprocess.Popen(command, cwd=HERE.parents[1], stdout=subprocess.PIPE, stderr=err)

    def read(n):
        raw = proc.stdout.read(8 * n)
        if len(raw) != 8 * n:
            raise RuntimeError(f"short stream ({len(raw)} of {8*n} bytes)")
        return np.frombuffer(raw, np.float64)
    try:
        for s0 in range(first, first + count, chunk):
            n = min(chunk, first + count - s0)
            p = read(3 * n).reshape(n, 3)
            eta = read(n)
            psi_b = read(n)
            dev = read(1)[0]
            offa = [read(2 * n).reshape(n, 2) for _ in seeds_a]
            offb = [read(2 * n).reshape(n, 2) for _ in seeds_b]
            yield s0, p, eta, psi_b, dev, offa, offb
        assert proc.stdout.read(1) == b"" and proc.wait() == 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()


def synth(alms, lmax, loc, threads):
    loc = np.ascontiguousarray(loc)
    t = synthesis_general(alm=alms[:1], spin=0, lmax=lmax, loc=loc, epsilon=1e-11, nthreads=threads)[0]
    qu = synthesis_general(alm=alms[1:], spin=2, lmax=lmax, loc=loc, epsilon=1e-11, nthreads=threads)
    return t, qu[0], qu[1]


def detector_response(alms, lmax, p, psi, eta, dx, dy, threads):
    """Exact finite-offset T and analyzer P of one detector with nominal attitude (theta, phi, psi)."""
    att = np.column_stack((p[:, 0], p[:, 1], psi))
    loc, psi1 = shifted_attitude(att, dx, dy)
    t, q, u = synth(alms, lmax, loc, threads)
    chi = 2 * psi1 + 4 * eta
    return t, q * np.cos(chi) + u * np.sin(chi), loc


def main(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    with h5py.File(args.fixture / "lmax1200/fixture.h5") as f:
        raw = f["sky"][:].T
        window = f["window"][:]
    lmax = 1200
    alms = np.ascontiguousarray([hp.almxfl(raw[i], window[:, i]) for i in range(3)])
    sigma = np.deg2rad(args.sigma_arcsec / 3600)
    seeds_a, seeds_b = [42, 43], [142, 143]
    acc = {}
    t0 = time.monotonic()
    for s0, p, eta, psi_b, dev, offa, offb in read_pair_stream(
            args.fixture / "gaussian_scan_config.toml", args.sigma_arcsec, seeds_a, seeds_b,
            args.first, args.count, args.count, log=out / "pilot_stream.log"):
        n = len(p)
        dpsi = np.angle(np.exp(1j * (psi_b - p[:, 2])))
        report["geometry"] = dict(samples=n, first_sample=s0, max_boresight_chord_B_minus_A=float(dev),
                                  psiB_minus_psiA_min=float(dpsi.min()), psiB_minus_psiA_max=float(dpsi.max()))
        assert dev < 1e-12, dev
        assert np.allclose(dpsi, np.pi / 2, atol=1e-9) or np.allclose(dpsi, -np.pi / 2, atol=1e-9), dpsi
        sign = float(np.sign(dpsi.mean()))
        # stream statistics
        allo = {f"A{s}": o for s, o in zip(seeds_a, offa)} | {f"B{s}": o for s, o in zip(seeds_b, offb)}
        keys = list(allo)
        st = {k: dict(mean_over_sigma=(allo[k].mean(0) / sigma).tolist(), std_over_sigma=(allo[k].std(0) / sigma).tolist())
              for k in keys}
        corr = {}
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                corr[f"{a}-{b}"] = [float(np.corrcoef(allo[a][:, j], allo[b][:, j])[0, 1]) for j in range(2)]
        report["streams"] = dict(stats=st, axis_correlations=corr, expected_1sigma=1 / np.sqrt(n),
                                 identical_values_A42_B142=int(np.sum(offa[0] == offb[0])))
        for k in keys:
            assert np.all(np.abs(np.array(st[k]["std_over_sigma"]) - 1) < 5 / np.sqrt(n))
        assert max(abs(c) for v in corr.values() for c in v) < 6 / np.sqrt(n)
        # nominal responses
        t0n, pa0, _ = detector_response(alms, lmax, p, p[:, 2], eta, 0 * eta, 0 * eta, args.threads)
        _, pb0, _ = detector_response(alms, lmax, p, psi_b, eta, 0 * eta, 0 * eta, args.threads)
        np.testing.assert_allclose(pb0, -pa0, atol=1e-9 * np.max(np.abs(pa0)))
        dxa, dya = offa[0].T
        ta, pa, loca = detector_response(alms, lmax, p, p[:, 2], eta, dxa, dya, args.threads)
        # rho=1: B displaced to A's sky point. Sky azimuth of a detector-frame
        # offset is psi + atan2(dy, dx), so rotate A's offset by -(psi_B - psi_A).
        rot = -dpsi
        r = np.hypot(dxa, dya)
        az = np.arctan2(dya, dxa) + rot
        tb1, pb1, locb1 = detector_response(alms, lmax, p, psi_b, eta, r * np.cos(az), r * np.sin(az), args.threads)
        sep = np.max(np.abs(np.exp(1j * loca[:, 1]) * np.sin(loca[:, 0]) - np.exp(1j * locb1[:, 1]) * np.sin(locb1[:, 0])))
        d_common_t = 0.5 * ((ta - t0n) - (tb1 - t0n))
        d_common_p = 0.5 * ((pa - pa0) - (pb1 - pb0))
        report["common_pair_rho1"] = dict(max_abs_T_half_difference=float(np.max(np.abs(d_common_t))),
            rms_single_dT=float(np.std(ta - t0n)), max_position_mismatch=float(sep),
            P_half_difference_vs_A_rel=float(np.linalg.norm(d_common_p - (pa - pa0)) / np.linalg.norm(pa - pa0)))
        # rho=0: B with its own independent stream.
        dxb, dyb = offb[0].T
        tb, pb, _ = detector_response(alms, lmax, p, psi_b, eta, dxb, dyb, args.threads)
        dta, dtb = ta - t0n, tb - t0n
        dpa, dpb = pa - pa0, -(pb - pb0)  # B's polarization response in A's analyzer convention
        dt_minus, dp_plus = 0.5 * (dta - dtb), 0.5 * (dpa + dpb)
        res = {}
        for scale in (1.0, 2.0):
            if scale != 1.0:
                ta2, pa2, _ = detector_response(alms, lmax, p, p[:, 2], eta, scale * dxa, scale * dya, args.threads)
                tb2, pb2, _ = detector_response(alms, lmax, p, psi_b, eta, scale * dxb, scale * dyb, args.threads)
                x = dict(dta=ta2 - t0n, dtb=tb2 - t0n, dpa=pa2 - pa0, dpb=-(pb2 - pb0))
            else:
                x = dict(dta=dta, dtb=dtb, dpa=dpa, dpb=dpb)
            m = 0.5 * (x["dta"] - x["dtb"]); pl = 0.5 * (x["dpa"] + x["dpb"])
            res[f"sigma_x{scale:g}"] = dict(
                var_dT_minus=float(np.mean(m * m)), var_dT_single=float(np.mean(x["dta"] ** 2)),
                var_dP_plus=float(np.mean(pl * pl)), var_dP_single=float(np.mean(x["dpa"] ** 2)),
                cov_Tminus_Pplus_normalized=float(np.mean(m * pl) / np.sqrt(np.mean(m * m) * np.mean(pl * pl))),
                cov_TA_TB_normalized=float(np.mean(x["dta"] * x["dtb"]) / np.sqrt(np.mean(x["dta"] ** 2) * np.mean(x["dtb"] ** 2))),
                single_T_P_cross_normalized=float(np.mean(x["dta"] * x["dpa"]) / np.sqrt(np.mean(x["dta"] ** 2) * np.mean(x["dpa"] ** 2))),
                ratio_Tminus_over_half_mean_singles=float(np.mean(m * m) / (0.25 * (np.mean(x["dta"] ** 2) + np.mean(x["dtb"] ** 2)))),
            )
        res["sigma_scaling_var_dT_minus_x2_over_x1"] = res["sigma_x2"]["var_dT_minus"] / res["sigma_x1"]["var_dT_minus"]
        res["sigma_scaling_var_dP_plus_x2_over_x1"] = res["sigma_x2"]["var_dP_plus"] / res["sigma_x1"]["var_dP_plus"]
        report["independent_pair_rho0"] = res
    report["stream_and_tod_seconds"] = time.monotonic() - t0
    print(json.dumps(report, indent=2), flush=True)

    # SBM public covariance with a sequence of independent per-detector models.
    sys.path.insert(0, str(args.sbm_source))
    import sbm
    from sbm import systematics as sy
    with h5py.File(args.fixture / "hmaps.h5") as f:
        hits = f["hits"][:]
        pairs = [tuple(int(v) for v in row) for row in f["pairs"][:]]
        maps = {k: (f["real"][i, :] + 1j * f["imag"][i, :]) / np.maximum(hits, 1) for i, k in enumerate(pairs)}
    hmaps = sbm.HMaps(maps, hits)
    del maps
    from i2p_estimators import condition_mask
    valid = (hits > 0) & condition_mask(hmaps.h(2, 4), hmaps.h(4, 8))
    sky_a = sbm.Sky.from_alm(alms, 512)
    alm_b = alms.copy(); alm_b[1:] *= -1
    sky_b = sbm.Sky.from_alm(alm_b, 512)
    models = [lambda r, c: sy.abs_pointing(sky_a, r / 2, c), lambda r, c: sy.abs_pointing(sky_b, r / 2, c + np.pi)]
    t1 = time.monotonic()
    sbm_report = {}
    with h5py.File(args.fixture / "lmax1200/sbm_predictions.h5") as pred:
        for name, basis in (("2", sbm.Basis.qu(hwp=True)), ("3", sbm.Basis.iqu(hwp=True))):
            cov = sbm.pointing_jitter_covariance(hmaps, basis, models, sigma, valid)
            from sbm.map_making import _real_transform
            t = _real_transform(basis); ti = np.linalg.inv(t)
            cr = np.einsum("ij,pjk,lk->pil", ti, cov[valid], ti.conj()).real
            var = np.array([cr[:, -2, -2], cr[:, -1, -1]])
            vt = pred["temperature_only"][name]["variance_qu"][:][:, valid]
            vp = pred["common_pair_polarization"][name]["variance_qu"][:][:, valid]
            expected = 0.5 * (vt + vp)
            rel = float(np.linalg.norm(var - expected) / np.linalg.norm(expected))
            white = float(4 * np.pi / len(hits) * np.sum(var) / (2 * len(hits)))
            sbm_report[name] = dict(relative_to_half_T_plus_P=rel, white_ee_bb=white,
                white_T_only=float(pred["temperature_only"][name].attrs["white_ee_bb"]),
                white_P_only=float(pred["common_pair_polarization"][name].attrs["white_ee_bb"]))
            print("SBM sequence model", name, sbm_report[name], flush=True)
            assert rel < 1e-10, rel
    sbm_report["seconds"] = time.monotonic() - t1
    report["sbm_sequence_model"] = sbm_report
    (out / "pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PILOT COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fixture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("sbm_source", type=Path)
    p.add_argument("--first", type=int, default=50_000_001)
    p.add_argument("--count", type=int, default=1_000_000)
    p.add_argument("--sigma-arcsec", type=float, default=10.)
    p.add_argument("--threads", type=int, default=16)
    main(p.parse_args())
