"""Compare jitter spectra at fixed beam and scan across foreground frequencies."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from compare_random_pointing_beam_widths import LABELS, mean_and_se, plt
from compare_random_pointing_foreground import ratio_with_error


def main(cmb, low, high):
    folders = [cmb, low, high]
    metadata = [json.loads((folder / "comparison.json").read_text()) for folder in folders]
    for key in ("nside", "sky_lmax", "spectrum_lmax", "beam_fwhm_deg", "valid_pixels",
                "sigma_arcsec_per_axis", "scanvolver_seeds", "sbm_draws"):
        assert len({str(record[key]) for record in metadata}) == 1, key
    labels = []
    frequencies = []
    for folder in folders:
        with h5py.File(folder / "fixture.h5") as f:
            frequency = f.attrs.get("foreground_frequency_ghz")
            frequencies.append(None if frequency is None else float(frequency))
            labels.append("CMB" if frequency is None else f"CMB + FG {frequency:g} GHz")
    assert frequencies[0] is None and frequencies[1] < frequencies[2]
    colors = ["tab:blue", "tab:orange", "tab:red"]
    lmax = metadata[0]["spectrum_lmax"]
    weights = 2 * np.arange(lmax + 1) + 1
    bins = [(2, 10), (11, 20), (21, 40), (41, 60), (61, 100),
            (101, 150), (151, 200)] + [
        (lo, min(lo + 49, lmax)) for lo in range(201, lmax + 1, 50)
    ]
    x = np.array([(a + b) / 2 for a, b in bins])

    def band(cl, lo, hi):
        return np.average(cl[..., lo:hi + 1], axis=-1, weights=weights[lo:hi + 1])

    def binned(cl):
        return np.stack([band(cl, lo, hi) for lo, hi in bins], axis=-1)

    result = dict(frequencies_ghz=frequencies, beam_fwhm_deg=metadata[0]["beam_fwhm_deg"], modes={})
    with np.load(cmb / "spectra.npz") as cmb_cl, np.load(low / "spectra.npz") as low_cl, \
            np.load(high / "spectra.npz") as high_cl:
        datasets = [cmb_cl, low_cl, high_cl]
        for name, title in LABELS.items():
            fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, layout="constrained")
            for col, dim in enumerate(("2", "3")):
                key = f"{name}_{dim}"
                row = result["modes"][key] = {}
                for lo, hi in ((2, 30), (2, 200), (201, 600), (601, lmax), (2, lmax)):
                    interval = row[f"{lo}-{hi}"] = {}
                    for spin, spin_name in enumerate(("EE", "BB")):
                        a = [band(cl[f"{key}_actual"][:, spin], lo, hi) for cl in datasets]
                        b = [band(cl[f"{key}_sbm"][:, spin], lo, hi) for cl in datasets]
                        interval[spin_name] = dict(high_over_low=mean_and_se(a[2] / a[1]),
                            low_over_cmb=mean_and_se(a[1] / a[0]), high_over_cmb=mean_and_se(a[2] / a[0]),
                            actual_over_sbm=[ratio_with_error(aa, bb) for aa, bb in zip(a, b)])
                for label, color, cl, rec in zip(labels, colors, datasets, metadata):
                    actual = binned(cl[f"{key}_actual"][:, 1])
                    sbm = binned(cl[f"{key}_sbm"][:, 1])
                    center = binned(cl[f"{key}_linear_center"][:, 1])
                    mu = actual.mean(axis=0)
                    se = actual.std(axis=0, ddof=1) / np.sqrt(len(actual))
                    analytic = rec["modes"][key]["white_ee_bb"]
                    axes[0, col].loglog(x, mu, "o-", color=color, ms=3, label=label)
                    axes[0, col].fill_between(x, np.maximum(mu - se, np.finfo(float).tiny),
                                              mu + se, alpha=.12, color=color)
                    axes[0, col].axhline(analytic, color=color, ls=":")
                    ratio = mu / sbm.mean(axis=0)
                    ratio_se = ratio * np.sqrt(
                        (se / mu) ** 2 +
                        (sbm.std(axis=0, ddof=1) / (np.sqrt(len(sbm)) * sbm.mean(axis=0))) ** 2)
                    axes[1, col].errorbar(x, ratio, yerr=ratio_se, fmt="o-", color=color, ms=3, label=label)
                    axes[1, col].semilogx(x, mu / center.mean(axis=0), "--", color=color, alpha=.8)
                axes[0, col].set_title(f"{dim}x{dim} BB")
                axes[0, col].set_ylabel(r"$C_\ell^{BB}$")
                axes[1, col].set_ylabel("Exact / SBM BB")
                axes[1, col].set_xlabel(r"$\ell$")
                axes[1, col].axhline(1, color="k", lw=.7)
                for ax in axes[:, col]:
                    ax.grid(alpha=.25)
                    ax.legend(fontsize=8)
            beam = result["beam_fwhm_deg"] * 60
            fig.suptitle(f"{title} — {beam:g} arcmin FWHM\nDotted: SBM covariance; dashed: same-seed centre ratio")
            fig.savefig(high / f"{name}_frequency_comparison.png", dpi=180)
            plt.close(fig)
    (high / "frequency_comparison.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmb", type=Path)
    p.add_argument("low", type=Path)
    p.add_argument("high", type=Path)
    args = p.parse_args()
    main(args.cmb, args.low, args.high)

