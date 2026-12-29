"""Compare identical pointing jitter with CMB and CMB-plus-foreground skies."""
import argparse
import json
from pathlib import Path

import h5py
import healpy as hp
import numpy as np
from analyse_random_pointing_sbm import cross_stats, power
from compare_random_pointing_beam_widths import LABELS, mean_and_se, plt


def ratio_with_error(actual, sbm):
    ratio = actual.mean() / sbm.mean()
    relative_variances = [
        (x.std(ddof=1) / (np.sqrt(len(x)) * x.mean())) ** 2
        for x in (actual, sbm)
    ]
    return dict(ratio=float(ratio), se=float(ratio * np.sqrt(sum(relative_variances))))


def main(reference, current):
    old = json.loads((reference / "comparison.json").read_text())
    new = json.loads((current / "comparison.json").read_text())
    for key in ("nside", "sky_lmax", "spectrum_lmax", "beam_fwhm_deg", "valid_pixels",
                "sigma_arcsec_per_axis", "scanvolver_seeds", "sbm_draws"):
        if old[key] != new[key]:
            raise ValueError(f"comparison condition differs: {key}")
    ell = np.arange(new["spectrum_lmax"] + 1)
    weights = 2 * ell + 1
    lmax = int(ell[-1])
    bands = [(2, 30), (2, 200), (201, 600), (601, lmax), (2, lmax)]
    bins = [(2, 10), (11, 20), (21, 40), (41, 60), (61, 100),
            (101, 150), (151, 200)] + [
        (lo, min(lo + 49, lmax)) for lo in range(201, lmax + 1, 50)
    ]
    x = np.array([(lo + hi) / 2 for lo, hi in bins])

    def band(cl, lo, hi):
        return np.average(cl[..., lo:hi + 1], axis=-1, weights=weights[lo:hi + 1])

    def binned(cl):
        return np.stack([band(cl, lo, hi) for lo, hi in bins], axis=-1)

    theta, phi = hp.pix2ang(new["nside"], np.arange(hp.nside2npix(new["nside"])))
    galactic_theta, _ = hp.Rotator(coord=["E", "G"])(theta, phi)
    plane = np.abs(np.pi / 2 - galactic_theta) < np.deg2rad(20)
    with h5py.File(current / "fixture.h5") as fixture:
        frequency = float(fixture.attrs["foreground_frequency_ghz"])
    result = dict(nside=new["nside"], lmax=lmax, beam_fwhm_deg=new["beam_fwhm_deg"],
                  frequency_ghz=frequency, modes={}, bb_3x3_over_2x2={})
    with np.load(reference / "spectra.npz") as prev, np.load(current / "spectra.npz") as cur, \
            h5py.File(reference / "comparison_maps.h5") as prev_maps, \
            h5py.File(current / "comparison_maps.h5") as cur_maps, \
            h5py.File(reference / "sbm_predictions.h5") as prev_cov, \
            h5py.File(current / "sbm_predictions.h5") as cur_cov:
        valid = cur_maps["valid"][:]
        np.testing.assert_array_equal(valid, prev_maps["valid"][:])
        for name, label in LABELS.items():
            fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, layout="constrained")
            fit_ratios = {}
            for kind in ("actual", "sbm"):
                powers = [band(cur[f"{name}_{dim}_{kind}"][:, 1], 2, lmax) for dim in (2, 3)]
                fit_ratios[kind] = mean_and_se(powers[1] / powers[0])
            fit_ratios["sbm_covariance"] = new["modes"][f"{name}_3"]["white_ee_bb"] / new["modes"][f"{name}_2"]["white_ee_bb"]
            result["bb_3x3_over_2x2"][name] = fit_ratios
            for col, dim in enumerate(("2", "3")):
                key = f"{name}_{dim}"
                row = dict(regions={}, bands={})
                result["modes"][key] = row
                for sky_label, maps, covariance in (("cmb", prev_maps, prev_cov), ("cmb_plus_fg", cur_maps, cur_cov)):
                    group = maps[name][dim]
                    actual, center = group["actual"][:], group["center_same_seed"][:]
                    variance = covariance[name][dim]["variance_qu"][:]
                    part = row["regions"][sky_label] = {}
                    for region, mask in (("all", valid), ("galactic_plane", valid & plane), ("high_latitude", valid & ~plane)):
                        q = cross_stats(actual, center, mask)
                        q["pixels"] = int(mask.sum())
                        q["actual_variance_over_sbm"] = float(np.mean(actual[:, mask] ** 2) / np.mean(variance[:, mask]))
                        q["actual_variance_share"] = float(np.sum(actual[:, mask] ** 2) / np.sum(actual[:, valid] ** 2))
                        q["sbm_variance_share"] = float(np.sum(variance[:, mask]) / np.sum(variance[:, valid]))
                        part[region] = q

                group = cur_maps[name][dim]
                odd = power(group["actual"][:] - group["even"][:], valid, lmax)
                for lo, hi in bands:
                    item = row["bands"][f"{lo}-{hi}"] = {}
                    for spin, spin_label in enumerate(("EE", "BB")):
                        a = band(cur[f"{key}_actual"][:, spin], lo, hi)
                        b = band(cur[f"{key}_sbm"][:, spin], lo, hi)
                        c = band(cur[f"{key}_linear_center"][:, spin], lo, hi)
                        reference_a = band(prev[f"{key}_actual"][:, spin], lo, hi)
                        reference_b = band(prev[f"{key}_sbm"][:, spin], lo, hi)
                        even = band(cur[f"{key}_even"][0, spin], lo, hi)
                        item[spin_label] = dict(
                            cmb_plus_fg_over_cmb=mean_and_se(a / reference_a),
                            actual_sbm_cmb=ratio_with_error(reference_a, reference_b),
                            actual_sbm_cmb_plus_fg=ratio_with_error(a, b),
                            actual_center_cmb_plus_fg=float(a.mean() / c.mean()),
                            actual_center_paired=mean_and_se(a / c),
                            seed42_odd_over_center=float(band(odd[spin], lo, hi) / c[0]),
                            seed42_even_over_actual=float(even / a[0]),
                            seed42_exact_over_center=float(a[0] / c[0]),
                        )
                for spectra, record, color, sky_label in (
                    (prev, old, "tab:blue", "CMB"),
                    (cur, new, "tab:orange", "CMB + d1 + s1"),
                ):
                    a = binned(spectra[f"{key}_actual"][:, 1])
                    c = binned(spectra[f"{key}_linear_center"][:, 1])
                    mean = a.mean(axis=0)
                    se = a.std(axis=0, ddof=1) / np.sqrt(len(a))
                    white = record["modes"][key]["white_ee_bb"]
                    axes[0, col].loglog(x, mean, "o-", color=color, ms=3, label=sky_label + " exact")
                    axes[0, col].axhline(white, color=color, ls="--", label=sky_label + " SBM covariance")
                    axes[0, col].fill_between(x, np.maximum(mean - se, np.finfo(float).tiny), mean + se, color=color, alpha=.15)
                    axes[1, col].semilogx(x, mean / white, "o-", color=color, ms=3, label=sky_label + " exact / SBM")
                    axes[1, col].semilogx(x, mean / c.mean(axis=0), "--", color=color, label=sky_label + " exact / same-seed centre")
                axes[0, col].set_title(f"{dim}x{dim} BB")
                axes[0, col].set_ylabel(r"$C_\ell^{BB}$")
                axes[1, col].set_ylabel("BB power ratio")
                axes[1, col].set_xlabel(r"$\ell$")
                axes[1, col].axhline(1, color="k", lw=.7)
                for ax in axes[:, col]:
                    ax.grid(alpha=.25)
                    ax.legend(fontsize=8)
            beam_arcmin = 60 * new["beam_fwhm_deg"]
            fig.suptitle(f"{label} — CMB vs CMB + foreground, {frequency:g} GHz, {beam_arcmin:g} arcmin")
            fig.savefig(current / f"{name}_foreground_comparison.png", dpi=180)
            plt.close(fig)

    (current / "foreground_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    for key, row in result["modes"].items():
        print(key, "map RMS", row["regions"]["cmb"]["all"]["relative_rms"],
              row["regions"]["cmb_plus_fg"]["all"]["relative_rms"],
              "BB full", row["bands"][f"2-{lmax}"]["BB"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("current", type=Path)
    a = p.parse_args()
    main(a.reference, a.current)

