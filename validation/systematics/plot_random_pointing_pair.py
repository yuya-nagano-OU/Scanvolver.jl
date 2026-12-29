"""Figures for the independent-jitter pair analysis (one sky, or a cross-sky summary).

  python plot_random_pointing_pair.py ANALYSIS_DIR [ANALYSIS_DIR ...] [--summary OUT]
"""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/scanvolver_random_pointing_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py
import healpy as hp
import numpy as np

LABEL = dict(pair_TP="independent pair D (T+P, ρ=0)", pair_T="pair D, T part (I→P)",
             pair_P="pair D, P part", single_A_T="single detector A, T-only",
             common_P="common pair D (ρ=1, P-only)")
COLOR = dict(pair_TP="tab:red", pair_T="tab:orange", pair_P="tab:green", single_A_T="tab:purple", common_P="tab:blue")
LMAX = 1200
ELL = np.arange(LMAX + 1)
BINS = [(2, 10), (11, 20), (21, 40), (41, 60), (61, 100), (101, 150), (151, 200)] + \
       [(lo, min(lo + 49, LMAX)) for lo in range(201, LMAX + 1, 50)]
X = np.array([(a + b) / 2 for a, b in BINS])


def binned(cl):
    return np.stack([np.average(cl[..., a:b + 1], axis=-1, weights=2 * ELL[a:b + 1] + 1) for a, b in BINS], axis=-1)


def title(res):
    f = res.get("foreground_frequency_ghz")
    sky = "CMB" if f is None else f"CMB+d1+s1 {f:g} GHz"
    return f"{sky}, {60*res['beam_fwhm_deg']:g}′ Gaussian, nside512, lmax1200, σ=10″/axis per detector"


def spectra_plot(folder, res, sp):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True, layout="constrained")
    for col, dim in enumerate(("2", "3")):
        for row, s in enumerate(("EE", "BB")):
            ax = axes[row, col]
            for name in ("pair_TP", "pair_T", "pair_P", "single_A_T", "common_P"):
                a = binned(sp[f"{name}_{dim}_actual"][:, row])
                mu = a.mean(0); se = a.std(0, ddof=1) / np.sqrt(len(a))
                ax.loglog(X, mu, "o-", ms=3, color=COLOR[name], label=f"{LABEL[name]} exact (n={len(a)})")
                ax.fill_between(X, np.maximum(mu - se, 1e-30), mu + se, color=COLOR[name], alpha=.2)
                e = res["modes"][f"{name}_{dim}"]["expectation"]
                ax.axhline(e["sbm_white_ee_bb"], color=COLOR[name], ls="--", lw=.9)
                ax.axhline(e["direct_actual_position_white_ee_bb"], color=COLOR[name], ls=":", lw=.9)
            ax.set_title(f"{dim}x{dim} {s}  (dashed: SBM covariance, dotted: direct actual-position)")
            ax.set_ylabel(r"$C_\ell$ [$\mu$K$^2$]")
            ax.grid(alpha=.25)
            if row == 1: ax.set_xlabel(r"$\ell$")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Pointing-jitter spectra (jitter − nominal), absolute scale\n" + title(res))
    fig.savefig(folder / "pair_spectra_absolute.png", dpi=170); plt.close(fig)


def ratio_plot(folder, res, sp, mc):
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True, layout="constrained")
    for col, dim in enumerate(("2", "3")):
        for r, name in enumerate(("pair_TP", "pair_T", "pair_P")):
            ax = axes[r, col]
            e = res["modes"][f"{name}_{dim}"]["expectation"]
            for kind, color, ref, lab in (("actual", "tab:red", e["direct_actual_position_white_ee_bb"], "exact / direct expectation"),
                                          ("sbm", "tab:blue", e["sbm_white_ee_bb"], "SBM draws / SBM covariance")):
                a = binned(sp[f"{name}_{dim}_{kind}"][:, 1]) / ref
                mu = a.mean(0); se = a.std(0, ddof=1) / np.sqrt(len(a))
                ax.errorbar(X * (1.03 if kind == "sbm" else 1), mu, yerr=se, fmt="o", ms=3, color=color, capsize=2,
                            label=f"{lab} (n={len(a)}, ±SE)")
            for kind, ls, lab in (("center_finite", "--", "exact / same-seed finite offset at pixel centre"),
                                  ("linear_center", ":", "exact / same-seed SBM linear centre")):
                if f"{name}_{dim}_{kind}" in sp:
                    c = binned(sp[f"{name}_{dim}_{kind}"][:, 1]); a = binned(sp[f"{name}_{dim}_actual"][:len(c), 1])
                    rr = a / c
                    ax.errorbar(X * .97, rr.mean(0), yerr=rr.std(0, ddof=1) / np.sqrt(len(rr)), fmt=ls, color="k", lw=.9,
                                capsize=1.5, label=lab + " (paired)")
            ax.axhline(1, color="k", lw=.6)
            ax.set_xscale("log"); ax.grid(alpha=.25)
            ax.set_title(f"{LABEL[name]} — {dim}x{dim} BB")
            ax.set_ylabel("BB ratio")
            if r == 2: ax.set_xlabel(r"$\ell$")
            if r == 0 and col == 0: ax.legend(fontsize=7)
    fig.suptitle("Ratios with standard errors (binned)\n" + title(res))
    fig.savefig(folder / "pair_bb_ratios.png", dpi=170); plt.close(fig)
    # MC calibration of band means
    bands = [tuple(b) for b in mc["bands"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for col, dim in enumerate(("2", "3")):
        ax = axes[col]
        for k, name in enumerate(("pair_TP", "pair_T", "common_P")):
            key = f"{name}_{dim}"
            if key not in mc: continue
            row = res["modes"][key]["bands"]
            xs = np.arange(len(bands)) + (k - 1) * .22
            lo = [row[f"{a}-{b}"]["BB"]["mc_calibration"]["mean_of_n_percentiles_2p5_16_50_84_97p5"] for a, b in bands]
            lo = np.array(lo)
            obs = [row[f"{a}-{b}"]["BB"]["mc_calibration"]["observed_actual_over_direct"] for a, b in bands]
            ax.vlines(xs, lo[:, 0], lo[:, 4], color=COLOR[name], lw=1)
            ax.vlines(xs, lo[:, 1], lo[:, 3], color=COLOR[name], lw=5, alpha=.5)
            ax.plot(xs, obs, "D", color="k", ms=4)
            ax.plot([], [], color=COLOR[name], lw=5, alpha=.5, label=f"{LABEL[name]}: MC 68/95% of mean of n")
        ax.plot([], [], "D", color="k", label="observed exact / direct expectation")
        ax.axhline(1, color="k", lw=.6)
        ax.set_xticks(np.arange(len(bands)), [f"{a}–{b}" for a, b in bands], rotation=30)
        ax.set_ylabel("BB band power / expectation"); ax.set_title(f"{dim}x{dim}")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=7)
    fig.suptitle("Finite-realization calibration from SBM covariance draws\n" + title(res))
    fig.savefig(folder / "pair_mc_calibration.png", dpi=170); plt.close(fig)


def maps_plot(folder, res):
    with h5py.File(folder / "comparison_maps.h5") as f:
        for dim in ("2", "3"):
            panels = [("pair_TP", "actual", "independent pair D exact"),
                      ("pair_TP", "center_finite", "same offsets, finite at pixel centre"),
                      ("pair_TP", "linear_center", "same offsets, SBM linear centre"),
                      ("pair_TP", "sbm_independent", "SBM independent draw"),
                      ("pair_TP", "exact-centre", "exact − pixel-centre finite (subpixel)"),
                      ("pair_T", "actual", "pair D T part (I→P) exact"),
                      ("common_P", "actual", "common pair (ρ=1) exact")]
            fig = plt.figure(figsize=(13, 3.2 * len(panels)))
            base = f["pair_TP"][dim]["actual"][:]
            scale = [max(np.quantile(np.abs(base[s]), .99), 1e-30) for s in range(2)]
            for r, (name, kind, lab) in enumerate(panels):
                if kind == "exact-centre":
                    m = f[name][dim]["actual"][:] - f[name][dim]["center_finite"][:]
                else:
                    m = f[name][dim][kind][:]
                for s, q in enumerate("QU"):
                    lim = scale[s] if name != "common_P" else max(np.quantile(np.abs(m[s]), .99), 1e-30)
                    if kind == "exact-centre": lim = max(np.quantile(np.abs(m[s]), .99), 1e-30)
                    hp.mollview(m[s], fig=fig.number, sub=(len(panels), 2, 2 * r + s + 1), min=-lim, max=lim,
                                cmap="RdBu_r", cbar=True, notext=True, title=f"{q}: {lab} (±{lim:.3g} μK)",
                                margins=(.01, .01, .01, .03))
            fig.suptitle(f"{dim}x{dim} Q/U, jitter − nominal, seed pair A42/B142\n" + title(res), y=.995)
            fig.savefig(folder / f"pair_maps_{dim}.png", dpi=110, bbox_inches="tight"); plt.close(fig)


def summary_plot(folders, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for col, dim in enumerate(("2", "3")):
        ax = axes[col]
        labels = []
        for i, folder in enumerate(folders):
            res = json.loads((folder / "comparison.json").read_text())
            f = res.get("foreground_frequency_ghz"); labels.append("CMB" if f is None else f"+FG {f:g} GHz")
            for k, name in enumerate(("common_P", "pair_P", "pair_T", "pair_TP", "single_A_T")):
                e = res["modes"][f"{name}_{dim}"]["expectation"]["direct_actual_position_white_ee_bb"]
                a = res["modes"][f"{name}_{dim}"]["bands"]["2-1200"]["BB"]["actual_mean"]
                ax.bar(i + (k - 2) * .16, e, .15, color=COLOR[name], label=LABEL[name] if i == 0 else None)
                ax.plot(i + (k - 2) * .16, a, "kD", ms=3)
        ax.set_yscale("log"); ax.set_xticks(range(len(folders)), labels)
        ax.set_ylabel(r"white BB $C_\ell$ [$\mu$K$^2$]"); ax.set_title(f"{dim}x{dim} (bars: direct expectation; ◆ exact 2–1200)")
        ax.grid(alpha=.25, axis="y")
    axes[0].legend(fontsize=7)
    fig.suptitle("Independent vs common pair jitter: I→P dominates the independent pair")
    fig.savefig(out, dpi=170); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.summary:
        summary_plot(a.folders, a.summary)
    else:
        for folder in a.folders:
            res = json.loads((folder / "comparison.json").read_text())
            with np.load(folder / "spectra.npz") as sp, np.load(folder / "mc_bands.npz") as mc:
                sp = dict(sp); mc = dict(mc)
            spectra_plot(folder, res, sp)
            ratio_plot(folder, res, sp, mc)
            maps_plot(folder, res)
            print("plots", folder)
