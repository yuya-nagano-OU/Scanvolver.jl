"""Analyse the co-pointed HWP pair with independent per-detector jitter.

Signals (all are jitter minus nominal, as in the earlier runs):
  pair_T      T part of the half difference D=(d_A-d_B)/2  (I->P leakage)
  pair_P      P part of D
  pair_TP     full physical half difference, rho=0 (independent detectors)
  single_A_T  detector A alone, T-only (the earlier single-detector I2P)
  common_P    rho=1 control: A's P-only response = D of a pair sharing A's jitter
Each is solved on the D stream (A's nominal analyzer, nominal pixels and hits)
with the 2x2 Q/U fit and the 3x3 I/Q/U fit (intercept as a nuisance).
For the co-pointed matched pair the physical joint two-detector IQU fit gives
exactly the 2x2 Q/U of D (verified separately on the GPU).

Expectations: SBM public pointing_jitter_covariance with a sequence of two
independent per-detector abs_pointing models (pixel centres), and the direct
first-order covariance at the actual sample positions combined from the
per-component traces as (T + P)/2 (exact for independent equal-sigma jitter).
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
from i2p_estimators import condition_mask, solve

MODES = ("pair_TP", "pair_T", "pair_P", "single_A_T", "common_P")
BANDS = ((2, 30), (31, 100), (101, 200), (2, 200), (201, 600), (601, 1200), (2, 1200))
ROWSIGN = np.array([1., -1., -1.])[:, None]   # B's own weights -> A's weights (chi_B = chi_A + pi)


def power(qu, lmax=1200):
    e, b = hp.map2alm_spin(qu, 2, lmax=lmax)
    return np.array([hp.alm2cl(e), hp.alm2cl(b), hp.alm2cl(e, b)])


def mode_rhs(name, ra, rb):
    """ra, rb: (2 signals, 3 rows, npix) raw RHS, own weights. Returns A-weight RHS of the mode."""
    rbc = rb * ROWSIGN[None]
    d = .5 * (ra - rbc)
    return {"pair_TP": d[0] + d[1], "pair_T": d[0], "pair_P": d[1],
            "single_A_T": ra[0], "common_P": ra[1]}[name]


def cross(a, b, mask):
    a, b = a[:, mask], b[:, mask]
    return dict(correlation=float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b))),
                relative_rms=float(np.linalg.norm(a - b) / np.linalg.norm(a)))


def mean_se(x):
    x = np.asarray(x, float)
    return dict(mean=float(x.mean()), se=float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None, n=len(x))


def main(args):
    sys.path.insert(0, str(args.sbm_source))
    import sbm
    from sbm import systematics as sy
    from sbm.map_making import _real_transform
    t_start = time.monotonic()
    prior = args.prior
    run = args.run
    nside = 512; npix = hp.nside2npix(nside); lmax = 1200; omega = 4 * np.pi / npix
    ell = np.arange(lmax + 1); wl = 2 * ell + 1
    band = lambda cl, lo, hi: np.average(cl[..., lo:hi + 1], axis=-1, weights=wl[lo:hi + 1])
    sigma = np.deg2rad(args.sigma_arcsec / 3600)
    result = dict(run=str(run), prior=str(prior), nside=nside, sky_lmax=lmax, spectrum_lmax=lmax,
                  sigma_arcsec_per_axis_per_detector=args.sigma_arcsec, checks={}, modes={})
    with h5py.File(prior / "lmax1200/fixture.h5") as f:
        raw = f["sky"][:].T; window = f["window"][:]
        result["beam_fwhm_deg"] = float(f.attrs["beam_fwhm_deg"])
        result["foreground_frequency_ghz"] = float(f.attrs["foreground_frequency_ghz"]) if "foreground_frequency_ghz" in f.attrs else None
    alms = np.ascontiguousarray([hp.almxfl(raw[i], window[:, i]) for i in range(3)])
    with h5py.File(prior / "hmaps.h5") as f:
        hits = f["hits"][:]
        pairs = [tuple(int(v) for v in row) for row in f["pairs"][:]]
        maps = {k: (f["real"][i, :] + 1j * f["imag"][i, :]) / np.maximum(hits, 1) for i, k in enumerate(pairs)}
    hmaps = sbm.HMaps(maps, hits); del maps
    h2, h4 = hmaps.h(2, 4), hmaps.h(4, 8)
    valid = (hits > 0) & condition_mask(h2, h4)
    assert valid.all()
    result["valid_pixels"] = int(valid.sum())
    theta, phi = hp.pix2ang(nside, np.arange(npix))
    gtheta, _ = hp.Rotator(coord=["E", "G"])(theta, phi)
    plane = np.abs(np.pi / 2 - gtheta) < np.deg2rad(20)
    regions = dict(all=np.ones(npix, bool), galactic_plane=plane, high_latitude=~plane)

    # ---------------- TOD RHS and reproduction checks ----------------
    runs = [run] + list(args.extra)
    data = {"actual": [], "linear_center": [], "center_finite": []}
    even = None; seeds = []
    for k, folder in enumerate(runs):
        with h5py.File(folder / "pair_tod_rhs.h5") as f:
            np.testing.assert_array_equal(f["hits"][:], hits)
            mA, mB = f["A/moments"][:] / hits, f["B/moments"][:] / hits
            err = dict(h2=float(np.max(np.abs(mA[0] + 1j * mA[1] - h2))), h4=float(np.max(np.abs(mA[2] + 1j * mA[3] - h4))),
                       B_minus_negA_cos_sin=float(np.max(np.abs(mB[:2] + mA[:2]))), B_minus_A_2chi=float(np.max(np.abs(mB[2:] - mA[2:]))))
            assert max(err.values()) < 2e-8, err
            result["checks"][f"moments_{folder.name}"] = err
            sa, sb = f["A/seeds"][:].tolist(), f["B/seeds"][:].tolist()
            seeds += list(zip(sa, sb))
            for kind in data:
                if f"A/{kind}" in f:
                    data[kind] += [(f[f"A/{kind}"][i], f[f"B/{kind}"][i], (sa[i], sb[i])) for i in range(len(sa))]
            if k == 0 and "A/even" in f:
                even = (f["A/even"][:], f["B/even"][:])
            for key in ("max_boresight_chord_b_minus_a", "max_abs_psi_b_minus_psi_a_minus_half_pi"):
                result["checks"][f"{key}_{folder.name}"] = float(f.attrs[key])
    result["seed_pairs_AB"] = seeds
    # A must reproduce the earlier single-detector RHS of seeds 42..45.
    with h5py.File(prior / "lmax1200/tod_rhs.h5") as f:
        old_seeds = f["seeds"][:].tolist()
        rep = {}
        for kind in ("actual", "linear_center"):
            for i, s in enumerate(old_seeds):
                hit = [a for a, b, (x, y) in data[kind] if x == s]
                if hit:
                    old = f[kind][i]
                    rep[f"{kind}_seed{s}"] = float(np.linalg.norm(hit[0] - old) / np.linalg.norm(old))
        if even is not None:
            rep["even_seed42"] = float(np.linalg.norm(even[0] - f["even"][:]) / np.linalg.norm(f["even"][:]))
    result["checks"]["A_reproduces_prior_rhs_relative"] = rep
    assert max(rep.values()) < 1e-6, rep

    # ---------------- maps ----------------
    def solve_mode(name, ra, rb, dim):
        return solve(mode_rhs(name, ra, rb) / hits, h2, h4, dim, valid)

    # ---------------- SBM expectations ----------------
    sky = lambda a: sbm.Sky.from_alm(a, nside)
    at = alms.copy(); at[1:] = 0
    ap = alms.copy(); ap[0] = 0
    neg = lambda a: np.concatenate((a[:1], -a[1:]))
    S = {k: sky(v) for k, v in dict(TP=alms, T=at, P=ap, TPn=neg(alms), Pn=neg(ap)).items()}
    models = {
        "pair_TP": [lambda r, c: sy.abs_pointing(S["TP"], r / 2, c), lambda r, c: sy.abs_pointing(S["TPn"], r / 2, c + np.pi)],
        "pair_T": [lambda r, c: sy.abs_pointing(S["T"], r / 2, c), lambda r, c: sy.abs_pointing(S["T"], r / 2, c + np.pi)],
        "pair_P": [lambda r, c: sy.abs_pointing(S["P"], r / 2, c), lambda r, c: sy.abs_pointing(S["Pn"], r / 2, c + np.pi)],
        "single_A_T": lambda r, c: sy.abs_pointing(S["T"], r, c),
        "common_P": lambda r, c: sy.abs_pointing(S["P"], r, c),
    }
    basis3, basis2 = sbm.Basis.iqu(hwp=True), sbm.Basis.qu(hwp=True)
    t3, t2 = _real_transform(basis3), _real_transform(basis2)
    mc_, ms_ = h2.real, h2.imag
    a_ = (1 + h4.real) / 2; b_ = h4.imag / 2; c_ = (1 - h4.real) / 2; det_ = a_ * c_ - b_ * b_
    project = np.zeros((npix, 2, 3))
    project[:, 0, 0] = (c_ * mc_ - b_ * ms_) / det_; project[:, 1, 0] = (a_ * ms_ - b_ * mc_) / det_
    project[:, 0, 1] = 1; project[:, 1, 2] = 1

    def real_cov(cov, t):
        i = np.linalg.inv(t)
        cov = np.einsum("ij,pjk,lk->pil", i, cov, i.conj()).real
        return .5 * (cov + cov.swapaxes(1, 2))
    direct = json.loads((prior / "first_order_position_covariance.json").read_text())
    with h5py.File(prior / "lmax1200/sbm_predictions.h5") as pred:
        prior_var = {(n, d): pred[n][d]["variance_qu"][:] for n in ("temperature_only", "common_pair_polarization") for d in ("2", "3")}
    def combine(name, dim, field, vt, vp):
        w = dict(pair_TP=(.5, .5), pair_T=(.5, 0), pair_P=(0, .5), single_A_T=(1, 0), common_P=(0, 1))[name]
        return w[0] * vt + w[1] * vp

    sbm_info = {}; roots = {}; variance = {}
    for name in MODES:
        cov3 = real_cov(sbm.pointing_jitter_covariance(hmaps, basis3, models[name], sigma, valid), t3)
        cov2 = real_cov(sbm.pointing_jitter_covariance(hmaps, basis2, models[name], sigma, valid), t2)
        proj = project @ cov3 @ project.swapaxes(1, 2)
        perr = float(np.max(np.abs(proj - cov2)) / np.max(np.abs(cov2)))
        assert perr < 1e-9, perr
        val, vec = np.linalg.eigh(cov3); assert val.min() >= -1e-10 * val.max()
        roots[name] = vec * np.sqrt(np.maximum(val, 0))[:, None, :]
        info = {}
        for dim, cov in (("2", cov2), ("3", cov3[:, 1:, 1:])):
            var = np.array([cov[:, 0, 0], cov[:, 1, 1]])
            variance[(name, dim)] = var
            expected = combine(name, dim, None, prior_var[("temperature_only", dim)], prior_var[("common_pair_polarization", dim)])
            dt = direct[f"temperature_only_{dim}"]; dp = direct[f"common_pair_polarization_{dim}"]
            info[dim] = dict(
                sbm_white_ee_bb=float(omega * var.sum() / (2 * npix)),
                relative_to_prior_component_combination=float(np.linalg.norm(var - expected) / np.linalg.norm(expected)),
                direct_actual_position_white_ee_bb=float(combine(name, dim, None, dt["actual_position_white"], dp["actual_position_white"])),
                direct_center_white_ee_bb=float(combine(name, dim, None, dt["sbm_white"], dp["sbm_white"])),
                covariance_2x2_projection_relative=perr,
                n_eff_pixel_components=float(var.sum() ** 2 / np.sum(var ** 2)),
                galactic_plane_variance_share=float(var[:, plane].sum() / var.sum()))
            info[dim]["direct_over_sbm"] = info[dim]["direct_actual_position_white_ee_bb"] / info[dim]["direct_center_white_ee_bb"]
            # Direct (actual position) region ratios combine the stored component ratios.
            for reg, key in (("galactic_plane", "actual_plane_over_sbm"), ("high_latitude", "actual_high_latitude_over_sbm")):
                m = regions[reg]
                st, sp = prior_var[("temperature_only", dim)][:, m].sum(), prior_var[("common_pair_polarization", dim)][:, m].sum()
                num = combine(name, dim, None, dt[key] * st, dp[key] * sp); den = combine(name, dim, None, st, sp)
                info[dim][f"direct_over_sbm_{reg}"] = float(num / den)
            assert info[dim]["relative_to_prior_component_combination"] < 1e-10, (name, dim, info[dim])
        sbm_info[name] = info
        print("SBM", name, json.dumps({d: {k: info[d][k] for k in ("sbm_white_ee_bb", "direct_over_sbm", "n_eff_pixel_components")} for d in info}), flush=True)
        del cov3, cov2, proj, val, vec

    def draw(name, rng):
        r = np.einsum("pij,pj->pi", roots[name], rng.standard_normal((npix, 3)))
        return {"3": r[:, 1:].T.copy(), "2": np.einsum("pij,pj->pi", project, r).T.copy()}

    # ---------------- spectra ----------------
    spectra = {}; maps_out = {}
    t0 = time.monotonic()
    for mi, name in enumerate(MODES):
        for dim in ("2", "3"):
            d = int(dim)
            for kind, items in data.items():
                if not items: continue
                cls = []
                for j, (ra, rb, _) in enumerate(items):
                    m = solve_mode(name, ra, rb, d)
                    cls.append(power(m))
                    if j == 0: maps_out[f"{name}/{dim}/{kind}"] = m
                spectra[f"{name}_{dim}_{kind}"] = np.array(cls)
            if even is not None:
                m = solve_mode(name, even[0], even[1], d)
                maps_out[f"{name}/{dim}/even"] = m
                spectra[f"{name}_{dim}_even"] = power(m)[None]
                ra, rb, _ = data["actual"][0]
                spectra[f"{name}_{dim}_odd"] = power(maps_out[f"{name}/{dim}/actual"] - m)[None]
        rng = np.random.default_rng(3000 + mi)
        cls = {"2": [], "3": []}
        for j in range(args.draws):
            q = draw(name, rng)
            for dim in ("2", "3"):
                if j == 0: maps_out[f"{name}/{dim}/sbm_independent"] = q[dim]
                cls[dim].append(power(q[dim]))
        for dim in ("2", "3"):
            spectra[f"{name}_{dim}_sbm"] = np.array(cls[dim])
        print("spectra", name, round(time.monotonic() - t0, 1), flush=True)
    # Monte Carlo calibration of finite-ensemble scatter (band powers only).
    mc = {}
    for mi, name in enumerate(args.mc_modes):
        rng = np.random.default_rng(5000 + MODES.index(name))
        vals = {"2": [], "3": []}
        for j in range(args.mc_draws):
            q = draw(name, rng)
            for dim in ("2", "3"):
                cl = power(q[dim])
                vals[dim].append([[band(cl[s], lo, hi) for lo, hi in BANDS] for s in (0, 1)])
        for dim in ("2", "3"):
            mc[f"{name}_{dim}"] = np.array(vals[dim])   # (draws, EE/BB, band)
        print("MC", name, args.mc_draws, round(time.monotonic() - t0, 1), flush=True)

    # ---------------- statistics ----------------
    boot = np.random.default_rng(7)
    for name in MODES:
        for dim in ("2", "3"):
            key = f"{name}_{dim}"
            info = sbm_info[name][dim]
            white_sbm, white_dir = info["sbm_white_ee_bb"], info["direct_actual_position_white_ee_bb"]
            row = dict(expectation=info, bands={}, maps={})
            ser = {k: spectra[f"{key}_{k}"] for k in ("actual", "center_finite", "linear_center", "sbm") if f"{key}_{k}" in spectra}
            nact = len(ser["actual"])
            for lo, hi in BANDS:
                item = {}
                for s, sname in enumerate(("EE", "BB")):
                    v = {k: band(x[:, s], lo, hi) for k, x in ser.items()}
                    it = {f"{k}_mean": float(x.mean()) for k, x in v.items()}
                    it.update({f"{k}_std": float(x.std(ddof=1)) for k, x in v.items() if len(x) > 1})
                    it["actual_over_direct"] = mean_se(v["actual"] / white_dir)
                    it["actual_over_sbm_covariance"] = mean_se(v["actual"] / white_sbm)
                    it["sbm_draws_over_sbm_covariance"] = mean_se(v["sbm"] / white_sbm)
                    ra = v["actual"].mean() / v["sbm"].mean()
                    rse = ra * np.sqrt((v["actual"].std(ddof=1) / np.sqrt(len(v["actual"])) / v["actual"].mean()) ** 2 +
                                       (v["sbm"].std(ddof=1) / np.sqrt(len(v["sbm"])) / v["sbm"].mean()) ** 2)
                    it["actual_over_sbm_draws"] = dict(ratio=float(ra), se=float(rse))
                    if "center_finite" in v:
                        n = len(v["center_finite"])
                        it["paired_actual_over_center_finite"] = mean_se(v["actual"][:n] / v["center_finite"])
                        it["paired_center_finite_over_linear"] = mean_se(v["center_finite"] / v["linear_center"][:n])
                    it["paired_actual_over_linear_center"] = mean_se(v["actual"] / v["linear_center"])
                    if f"{key}_even" in spectra:
                        it["seed0_even_over_actual"] = float(band(spectra[f"{key}_even"][0, s], lo, hi) / v["actual"][0])
                        it["seed0_odd_over_linear"] = float(band(spectra[f"{key}_odd"][0, s], lo, hi) / v["linear_center"][0])
                    mckey = f"{name}_{dim}"
                    if mckey in mc:
                        b = list(BANDS).index((lo, hi))
                        x = mc[mckey][:, s, b] / white_sbm
                        subsets = np.array([x[boot.choice(len(x), nact, replace=False)].mean() for _ in range(4000)])
                        obs = v["actual"].mean() / white_dir
                        it["mc_calibration"] = dict(
                            single_draw_relative_std=float(x.std(ddof=1)),
                            single_draw_percentiles_2p5_16_50_84_97p5=np.percentile(x, [2.5, 16, 50, 84, 97.5]).tolist(),
                            mean_of_n_percentiles_2p5_16_50_84_97p5=np.percentile(subsets, [2.5, 16, 50, 84, 97.5]).tolist(),
                            n=nact, observed_actual_over_direct=float(obs),
                            two_sided_p=float(2 * min(np.mean(subsets <= obs), np.mean(subsets >= obs))))
                    item[sname] = it
                row["bands"][f"{lo}-{hi}"] = item
            # 3x3/2x2 paired ratio
            if dim == "3":
                for k in ("actual", "sbm"):
                    r = band(spectra[f"{name}_3_{k}"][:, 1], 2, lmax) / band(spectra[f"{name}_2_{k}"][:, 1], 2, lmax)
                    row[f"bb_3x3_over_2x2_{k}"] = mean_se(r)
                row["bb_3x3_over_2x2_sbm_covariance"] = info["sbm_white_ee_bb"] / sbm_info[name]["2"]["sbm_white_ee_bb"]
                row["bb_3x3_over_2x2_direct"] = info["direct_actual_position_white_ee_bb"] / sbm_info[name]["2"]["direct_actual_position_white_ee_bb"]
            # regions and same-seed maps
            act = maps_out[f"{name}/{dim}/actual"]
            var = variance[(name, dim)]
            allact = [solve_mode(name, ra, rb, int(dim)) for ra, rb, _ in data["actual"]]
            msq = np.mean([m ** 2 for m in allact], axis=0)
            for reg, mask in regions.items():
                r = dict(pixels=int(mask.sum()),
                         actual_mean_square_over_sbm_variance_all_seeds=float(msq[:, mask].sum() / var[:, mask].sum()),
                         actual_variance_share_all_seeds=float(msq[:, mask].sum() / msq.sum()),
                         sbm_variance_share=float(var[:, mask].sum() / var.sum()),
                         seed0_rms=float(np.sqrt(np.mean(act[:, mask] ** 2))))
                if reg != "all":
                    r["direct_over_sbm"] = info[f"direct_over_sbm_{reg}"]
                for other in ("center_finite", "linear_center", "sbm_independent"):
                    k2 = f"{name}/{dim}/{other}"
                    if k2 in maps_out:
                        r[f"seed0_actual_vs_{other}"] = cross(act, maps_out[k2], mask)
                if f"{name}/{dim}/center_finite" in maps_out:
                    r["seed0_center_finite_vs_linear_center"] = cross(maps_out[f"{name}/{dim}/center_finite"], maps_out[f"{name}/{dim}/linear_center"], mask)
                row["maps"][reg] = r
            result["modes"][key] = row
            del allact
    # cross-mode summary ratios (BB, 2x2/3x3, analytic and ensemble)
    summary = {}
    for dim in ("2", "3"):
        w = {n: sbm_info[n][dim] for n in MODES}
        s = dict(
            pair_TP_over_common_P_sbm=w["pair_TP"]["sbm_white_ee_bb"] / w["common_P"]["sbm_white_ee_bb"],
            pair_TP_over_common_P_direct=w["pair_TP"]["direct_actual_position_white_ee_bb"] / w["common_P"]["direct_actual_position_white_ee_bb"],
            pair_T_fraction_of_pair_TP_sbm=w["pair_T"]["sbm_white_ee_bb"] / w["pair_TP"]["sbm_white_ee_bb"],
            pair_T_over_single_A_T_sbm=w["pair_T"]["sbm_white_ee_bb"] / w["single_A_T"]["sbm_white_ee_bb"])
        for lo, hi in ((2, 30), (2, 200), (2, 1200)):
            bb = {n: band(spectra[f"{n}_{dim}_actual"][:, 1], lo, hi) for n in MODES}
            s[f"exact_{lo}-{hi}"] = dict(
                pair_TP_over_common_P=mean_se(bb["pair_TP"] / bb["common_P"]),
                pair_T_fraction_of_pair_TP=mean_se(bb["pair_T"] / bb["pair_TP"]),
                pair_T_over_single_A_T=mean_se(bb["pair_T"] / bb["single_A_T"]))
        summary[dim] = s
    result["summary"] = summary
    result["mc_draws"] = args.mc_draws; result["sbm_draws"] = args.draws
    result["seconds"] = time.monotonic() - t_start
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "spectra.npz", **spectra)
    np.savez_compressed(out / "mc_bands.npz", bands=np.array(BANDS), **mc)
    with h5py.File(out / "comparison_maps.h5", "w") as f:
        f["hits"] = hits; f["galactic_plane"] = plane
        for k, m in maps_out.items():
            f[k] = m.astype(np.float32)
        for (n, d), v in variance.items():
            f[f"{n}/{d}/sbm_variance_qu"] = v.astype(np.float32)
        f.attrs["layout"] = "mode/dim/kind -> (Q,U) seed0 jitter-minus-nominal, Float32; sbm_independent is SBM draw 0"
    (out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print("ANALYSIS COMPLETE", round(time.monotonic() - t_start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path, help="pair TOD folder with pair_tod_rhs.h5")
    p.add_argument("prior", type=Path, help="earlier single-detector run (fixture, hmaps, covariance)")
    p.add_argument("sbm_source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--extra", type=Path, nargs="*", default=[], help="additional pair TOD folders (more seeds)")
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--mc-draws", type=int, default=200)
    p.add_argument("--mc-modes", nargs="*", default=["pair_TP", "pair_T", "common_P"])
    p.add_argument("--sigma-arcsec", type=float, default=10.)
    main(p.parse_args())
