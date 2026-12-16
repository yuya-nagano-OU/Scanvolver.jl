# Matched-pair full-sky BB: Float32 versus Float64 (2026-12-10)

Status: measured on Penzias with the pinned environment. The analysis and this
text were written by one Claude CLI session. A separate Claude session reviewed
them on 2026-12-16 and recomputed the tables from the stored maps with its own
script; that is a second session of the same model, not a review by a
different model or person. The review limited the scope (on-the-fly path, one
shared beam per pair) and the wording of the judgment; the numbers are
unchanged. This is a numerical (rounding) study. It is not an absolute Float64 accuracy
statement, not a cosmological r bias and not a component-separation result.

## Question

How large is the difference between Float32 and Float64 runs of the matched
pair pipeline (`detector_pair="qpair"`) in full-sky BB, expressed as C_ell^BB in
uK^2 and as an equivalent delta r, for CMB, 402 GHz foreground and their
intensity/polarization parts, with and without an ideal HWP, and compared with a
single detector and with two pairs (four analyzers)? The requested goal
delta r ~ 1e-8 (also at 402 GHz) is drawn as a reference line only; no
threshold or condition was tuned to it. The protocol was fixed before the runs
(handoff record `R3_PROTOCOL.md`).

## Setup

| Item | Value |
|---|---|
| Source | `a215b37` in a separate detached worktree; src/ext SHA256 checked before and after each run |
| Path | GPU on-the-fly pointing (`convolve_pointing_to_hdf5`). Both analyzers of a pair are built from one Q+ beam, so there is no beam mismatch within a pair |
| Environment | Julia 1.12.6, CUDA.jl 6.5.1, Falcons 1.1.0 at `0908778`, RTX A6000 |
| Resolution | nside128, lmax256, bnmax30, kappa16, beta_order16, rcond 0.01 |
| Scan | one year at 5 Hz (157,680,000 base samples), interpolated 1 s anchors, LiteBIRD-like precession/spin, ecliptic |
| Beam | synthetic elliptical Gaussian, FWHM 50 arcmin, e=1.1, m<=30 (not an instrument beam) |
| HWP | one common setting: ideal 46 rpm (main) or none (control) |
| Plan | max_pixels 2048, band_rings 16, l_tile 32, sky_batch 2, chunk 262144, coverage_block 128, workspace 128 MiB, GPU budget 32 GiB (same as the earlier single-detector full-sky run) |
| Noise | none in maps or weights |
| Spectra | healpy `map2alm(iter=3, pol=True)`, full sky (all pixels valid), no mask, no pixel window, C_ell in uK^2 |

Skies (19): ten lensed CMB seeds (PTEP r=0), 402 GHz d1+s1 foreground (full,
I-only, P-only), CMB seed 0 plus foreground, CMB seed 0 I-only and P-only, two
r=1 tensor realizations and the B-only part of the first.

Cases: A qpair + ideal HWP (main), B qpair without HWP, C single detector +
ideal HWP, D two base trajectories x qpair = four analyzers + ideal HWP. Each in
Float64 and Float32 with identical physical configuration.

## Method

For each sky, dM = M32 - M64. BB shift dC_l = 2 C_l(B64, dB) + C_l(dB) (closed
against the direct C_l(B32) - C_l(B64) to 2e-11 relative). The tensor template
uses the pipeline transfer T_l = C_l(B_out, B_in) / C_l(B_in, B_in) measured on
the B-only r=1 sky in Float64, S_l = C_l^{t, r=1} T_l^2; the circular Gaussian
B_l^2 template is reported for comparison. Delta r = sum_l w_l dC_l with the
noise-free lensing-limited weights w_l ~ (2l+1)/2 S_l / (C_l^lens T_l^2)^2,
normalised to sum w_l S_l = 1, for l = 2-200 (main), 2-30, 30-200 and 2-256.

Checks per case: completion and hit audit (sum hits = base samples, weight_sum
= analyzers x hits), identical hits/blocks/weights between precisions, I/P
linearity, closure, a known-gain injection (g = 3e-5, composed = direct to
1e-11) and a negative control (dropping the cross term is detected).

## Results

All eight runs exited 0 and passed the audit: sum of hits = 157,680,000 base
samples (315,360,000 for the two trajectories of D; pairs count each base
sample once), weight_sum = 2 x hits for the pair
cases, identical hits/pixel blocks/weights between precisions, all pixels valid.
Delta r below uses the pipeline template and l = 2-200 unless stated.

### Calibration and checks (Float64)

- Pipeline transfer: T_l^2 / B_l^2(circular 50') = 1.000 (l=2), 0.995 (30),
  0.963 (80), 0.874 (150), 0.781 (200); the difference is the pixel window and
  beam ellipticity. Tensor E->B leakage <= 0.7 % of S_l for l <= 200 (pair
  cases).
- Known r (r = 1 tensor realizations): r_hat = 1.754 (t0) and 0.898 (t1) for
  l = 2-200, where the cosmic-variance scatter of a tensor-only r = 1 sky with
  these weights is 0.42; for l = 30-200 (scatter 0.017) r_hat = 1.021 and
  0.998 with the pipeline template and 0.993 and 0.972 with the circular
  Gaussian template (about -2.6 %, the bias of that approximation).
  r_hat(t1) agrees to 1e-4 between A, B and D.
- Known gain g = 3e-5: composed 2C(B,dB)+C(dB) = direct = expected to 1e-11
  relative; dropping the cross term is detected by the negative control.
- Linearity in Float64: full = I-only + P-only exactly (0.0) for CMB and
  foreground; (CMB+FG) = CMB + FG to 7e-16. In Float32 the last relation holds
  only to 2.5e-7 (rounding is not linear).
- I-only inputs give **identically zero** Q/U in both precisions for the pair
  cases: the matched pair removes intensity before polarization is formed, so
  intensity-to-polarization leakage of the Float32 error is zero by
  construction here. This holds because the on-the-fly path forms the pair's
  intensity and polarization from one shared beam before the HWP. A real pair
  with mismatched beams, pointing or gains has intensity-to-polarization
  leakage, and its Float32 rounding was not measured.

### Float32 minus Float64

**l = 2-200, pipeline template.** Error auto C(dB) / signed total 2C(B64,dB)+C(dB); CMB: mean of 10 seeds for auto, mean +/- sd and max |.| for the signed total.

| Sky | A pair, HWP | B pair, no HWP | C single, HWP | D two pairs, HWP |
|---|---|---|---|---|
| CMB (10 seeds) | 1.3e-14 / 1.0e-10 +/- 5.5e-10 (max 1.2e-09) | 3.7e-14 / 5.7e-10 +/- 7.3e-10 (max 2.1e-09) | 6.1e-13 / -2.0e-09 +/- 1.0e-08 (max 2.2e-08) | 1.3e-14 / 1.3e-10 +/- 4.9e-10 (max 1.0e-09) |
| FG402 full | 2.0e-08 / 0.11 | 9.1e-08 / 0.26 | 6.3e-08 / 0.093 | 2.1e-08 / 0.11 |
| FG402 I-only | 0 / 0 | 0 / 0 | 4.0e-08 / -2.1e-04 | 0 / 0 |
| FG402 P-only | 2.0e-08 / 0.11 | 9.1e-08 / 0.26 | 2.0e-08 / 0.11 | 2.1e-08 / 0.11 |
| CMB00+FG402 | 5.0e-08 / 0.13 | 1.3e-07 / 0.29 | 9.2e-08 / 0.11 | 5.1e-08 / 0.13 |
| CMB00 I-only | 0 / 0 | 0 / 0 | 5.9e-13 / 7.7e-09 | 0 / 0 |
| CMB00 P-only | 8.3e-15 / 1.7e-10 | 2.6e-14 / -2.9e-10 | 8.2e-15 / 1.5e-10 | 8.0e-15 / 1.5e-10 |
| tensor r=1 t1 | 1.8e-14 / 2.0e-07 | 9.0e-14 / 5.0e-07 | 1.4e-13 / 1.9e-07 | 1.8e-14 / 2.0e-07 |
| (CMB00+FG)-FG toy | 2.6e-08 / -2.4e-07 | 2.7e-08 / -3.3e-07 | 3.2e-08 / -8.9e-06 | 2.7e-08 / -1.9e-07 |

**l = 30-200, pipeline template.** Error auto C(dB) / signed total 2C(B64,dB)+C(dB); CMB: mean of 10 seeds for auto, mean +/- sd and max |.| for the signed total.

| Sky | A pair, HWP | B pair, no HWP | C single, HWP | D two pairs, HWP |
|---|---|---|---|---|
| CMB (10 seeds) | 8.0e-14 / 4.0e-09 +/- 8.0e-10 (max 5.5e-09) | 1.1e-13 / 1.2e-08 +/- 9.4e-10 (max 1.4e-08) | 1.5e-11 / -6.8e-08 +/- 5.0e-08 (max 1.3e-07) | 7.8e-14 / 4.1e-09 +/- 8.1e-10 (max 5.4e-09) |
| FG402 full | 2.3e-08 / 0.026 | 3.9e-08 / 0.06 | 1.2e-06 / 0.043 | 2.2e-08 / 0.027 |
| FG402 I-only | 0 / 0 | 0 / 0 | 1.1e-06 / 2.6e-03 | 0 / 0 |
| FG402 P-only | 2.3e-08 / 0.026 | 3.9e-08 / 0.06 | 2.3e-08 / 0.026 | 2.2e-08 / 0.027 |
| CMB00+FG402 | 2.3e-08 / 0.027 | 3.9e-08 / 0.058 | 1.2e-06 / 0.038 | 2.3e-08 / 0.028 |
| CMB00 I-only | 0 / 0 | 0 / 0 | 1.4e-11 / -8.4e-08 | 0 / 0 |
| CMB00 P-only | 7.9e-14 / 4.3e-09 | 1.1e-13 / 1.3e-08 | 7.9e-14 / 4.4e-09 | 7.5e-14 / 3.7e-09 |
| tensor r=1 t1 | 4.1e-14 / 1.6e-07 | 1.2e-13 / 4.2e-07 | 3.2e-12 / 1.5e-07 | 3.9e-14 / 1.6e-07 |
| (CMB00+FG)-FG toy | 1.4e-08 / 1.7e-07 | 1.5e-08 / 2.0e-07 | 1.9e-07 / -4.9e-06 | 1.3e-08 / 2.1e-07 |

**Largest per-l ratio, l = 2-200** (independent of the weights): C_l(dB)/S_l, where S_l is the r=1 template, so 1e-8 corresponds to the r = 1e-8 line.

| Sky | A pair, HWP | B pair, no HWP | C single, HWP | D two pairs, HWP |
|---|---|---|---|---|
| CMB (10 seeds) | 6.8e-12 | 8.7e-12 | 2.3e-09 | 6.7e-12 |
| FG402 full | 1.9e-06 | 2.4e-06 | 1.4e-04 | 1.8e-06 |
| FG402 I-only | 0 | 0 | 1.3e-04 | 0 |
| FG402 P-only | 1.9e-06 | 2.4e-06 | 1.9e-06 | 1.8e-06 |
| CMB00+FG402 | 1.9e-06 | 2.2e-06 | 1.5e-04 | 1.7e-06 |
| CMB00 I-only | 0 | 0 | 1.9e-09 | 0 |
| CMB00 P-only | 6.3e-12 | 8.0e-12 | 6.2e-12 | 5.4e-12 |
| tensor r=1 t1 | 1.6e-12 | 2.1e-12 | 3.8e-10 | 1.7e-12 |
| (CMB00+FG)-FG toy | 1.7e-06 | 1.9e-06 | 2.6e-05 | 1.6e-06 |

**Coherent part of the Float32 error** (map-space Q/U gain g, `gain_diagnostic.json`) and delta r after removing it (diagnostic only):

| Quantity | A pair, HWP | B pair, no HWP | C single, HWP | D two pairs, HWP |
|---|---|---|---|---|
| g(Q/U), CMB seed 0 | 6.6e-08 | 2.0e-07 | -1.2e-08 | 6.7e-08 |
| g(I), CMB seed 0 | 4.9e-08 | 4.9e-08 | 4.8e-08 | 4.8e-08 |
| g(Q/U), FG402 full | 8.4e-08 | 2.0e-07 | 6.4e-08 | 8.4e-08 |
| FG402 full signed delta r, gain removed | 5.4e-03 | 0.018 | 0.013 | 9.5e-03 |
| toy signed delta r, gain removed | -2.3e-07 | -3.2e-07 | -9.3e-06 | -1.8e-07 |

Figures (in `figures_final/`): `cl_bb_<case>.png` (map C_l^BB in both
precisions and the Float32 error auto-spectrum against the r = 1e-8 line),
`cl_bb_signed_<case>.png` (binned signed shift), `delta_r_summary.png`,
`pair_vs_single.png`, `hwp_ideal_vs_none.png`, `transfer_<case>.png` and
`gain_<case>.png`.

### What the numbers show

1. **CMB-dominated skies, pair with ideal HWP (A).** The Float32 error auto
   term is 1e-14 in delta r. The signed shift is dominated by the cross term
   2C(B64, dB). Over l = 2-200 it scatters around zero (sd 5.5e-10, largest
   |1.2e-9| over ten seeds). Over l = 30-200 it is systematically positive,
   +4.0e-9 (95 % interval of the mean 3.5-4.6e-9). Both are below 1e-8.
2. **The cross term is a coherent gain.** In every case the Float32 map is
   close to (1 + g) times the Float64 map plus noise-like rounding. g is about
   +5e-8 in intensity, near the Float32 unit roundoff 2^-24 = 6.0e-8. In Q/U it
   is about +7e-8 with the ideal HWP and about +2e-7 without it. The source of
   this gain has not been identified; a Float32-rounded normalization or
   quadrature constant is a candidate that was not tested. The gain shifts any
   B power by 2g. For the pairs it accounts quantitatively for the positive
   l = 30-200 CMB bias: 2 g_QU (w . C_l^BB,64) gives 3.98e-9 (A) and 1.16e-8
   (B), against measured 4.04e-9 and 1.19e-8. It also produces most of the raw
   foreground numbers. A per-channel calibration would absorb it, but no such
   step is part of this study.
3. **402 GHz foreground maps.** The raw "delta r" of 0.1-0.3 is the gain above
   applied to a dust B power far above the tensor template. It measures the
   size of the channel's numerical error, not an r bias. Removing the best-fit
   common Q/U gain lowers it by a factor of 7 to 20 (A: 0.109 to 0.0054). It
   does not vanish, because the effective gain depends somewhat on l and on E
   versus B. The noise-like part has error auto 2.0e-8 (A) to
   9.1e-8 (B). After subtracting a known foreground computed in the same
   precision (toy), error auto is 2.6e-8 and the signed shift -2.4e-7 (A).
   Float32 rounding of foreground-sized maps does not cancel in the
   subtraction: (CMB+FG) = CMB + FG holds to 2.5e-7 in Float32 against 7e-16 in
   Float64. Gain removal does not change the toy result.
4. **Pairs against one detector (A against C).** With one detector, Float32
   rounding of the intensity enters Q/U. An I-only sky gives a Float32 BB error
   of 4.0e-8 (foreground) and 5.9e-13 (CMB); for the pair it is exactly zero.
   Consequences:
   - CMB signed scatter: sd 1.0e-8 with a maximum of 2.2e-8 for C, against
     5.5e-10 for A.
   - The l = 30-200 shift is -6.8e-8 for C; there the gain explains only
     about a third of it.
   - The toy signed shift is -8.9e-6 for C, above even the 6.5e-6 reference,
     against -2.4e-7 for A.

   Case C reproduces the 2026-12-06 single-detector measurement within 1-2 %
   with the same Gaussian template: CMB sd 1.042e-8 against 1.038e-8, auto
   5.82e-13 against 5.83e-13, toy signed -8.88e-6 against -8.85e-6.
   The single-detector configuration also has a physical (Float64) intensity
   leakage of 0.9 % (foreground) to 1.6 % (CMB) in Q/U norm. Its Float64 CMB
   map BB is therefore about 5e-5 uK^2, roughly 25 times the lensing BB, and
   the tensor "E->B leakage" diagnostic there includes T->B. Case C is not a
   clean BB configuration; the comparison with A concerns only the Float32
   error.
5. **HWP (A against B).** Without the HWP the coherent Q/U gain is three times
   larger. The CMB l = 30-200 shift becomes +1.2e-8, above 1e-8, and the
   foreground error auto rises from 2.0e-8 to 9.1e-8. The toy changes little
   (2.6e-8 and 2.7e-8 auto).
6. **Two pairs (D).** Two base trajectories (the second offset 1 degree on
   the focal plane and turned 45 degrees, equal weight) double the hits
   (315,360,000; weight_sum = 2 x hits). The results equal A to within the
   seed scatter:
   - CMB sd 4.9e-10, max 1.0e-9; l = 30-200 +4.1e-9;
   - foreground error auto 2.1e-8;
   - toy 2.7e-8 auto and -1.9e-7 signed;
   - the same gain.

   The Float32 error is a fraction of the map amplitude, so more analyzers
   do not reduce it.
7. **Calibration.** Float64 r_hat for r = 1 is within cosmic variance with the
   pipeline template and about 2.6 % low with the circular Gaussian B_l^2. For
   l = 2-200 the circular Gaussian template changes the Float32 error auto,
   the seed scatter and the foreground values by at most 1.2 % for the pairs
   and 5.5 % for the single detector. The tables use the pipeline template.

Cost at nside128/lmax256 full sky (campaign wall time, one job per GPU, two
GPUs used concurrently, so a rough comparison only):

| Case | Float32 [s] | Float64 [s] |
|---|---|---|
| A | 919 | 3304 |
| B | 1000 | 2770 |
| C | 902 | 3268 |
| D | 1433 | 5532 |

The practical-size comparison at nside512/lmax1024 is in
`detector_pair_parallel_performance_20261210.md`: Float64 costs 1.9 times
Float32 there, and a pair costs the same as one detector.

## Judgment

The assessment below is not an adoption decision. No accuracy threshold has
been agreed, before or after the study; the numbers are only compared with
1e-8 (the stated wish), 2.95e-7 (6.5e-6/22) and 6.5e-6 (per effect).

It applies only to this configuration. In particular:
- All runs used the on-the-fly path. There the pair's intensity and
  polarization are prepared separately before the HWP, and both analyzers
  share one Q+ beam, so an I-only sky gives exactly zero Q/U by construction.
- Real pairs have beam mismatch, which brings back intensity-to-polarization
  leakage; its Float32 rounding was not measured.
- The scan-buffer pair path (`prepare_blm` / `prepare_hwp_blm` with
  `detector_pair`) builds the two analyzer beams (I+P and I-P) and combines
  their accumulators in the working precision. These results do not carry
  over to it; it has no Float32 BB measurement.

| Use (on-the-fly path, one shared beam per pair) | Float32 | Reason |
|---|---|---|
| Matched pairs with an ideal HWP, CMB-dominated maps (lensing, tensor, CMB channels) | **Can be considered** | Signed delta r at most 1.2e-9 (l = 2-200) and +4e-9 (l = 30-200); error auto 1e-14 |
| Matched pairs with an ideal HWP, 402 GHz foreground-dominated maps, if 1e-8 applies to the map error of that channel | **Prefer Float64** | Noise-like rounding at foreground amplitude gives error auto 2.0-2.6e-8 and a toy signed shift of -2.4e-7. That is above 1e-8, below 2.95e-7 and 27 times below 6.5e-6 |
| Same, if the 402 GHz channel enters the CMB solution only with a small component-separation weight | **Undecided** | The residual scales with the square of that weight; component separation was not evaluated |
| Matched pairs without a HWP | Float64 for a 1e-8 goal | The l = 30-200 CMB shift is +1.2e-8 |
| Single-detector mode (`detector_pair="none"`) | **Float64** | Float32 rounding of the intensity reaches polarization: CMB signed up to 2.2e-8, toy -8.9e-6 |

Float32 is therefore not ruled out. The numbers support considering it where
the matched pair and the HWP keep intensity and foreground-sized rounding out
of B, and the remaining coherent gain (5e-8 to 2e-7) is either negligible
(CMB) or calibrated. Whether that is enough depends on a threshold that has
not been agreed. Where foreground-sized maps are differenced at the 1e-8 level,
Float64 costs about 1.9 times (nside512) to 3.6 times (nside128) the Float32
time; its own accuracy (5.2e-11 against an independent TOD reference) is far
below every value above.

Still open:
- the source of the coherent Float32 gain (a cheap fix could remove the
  dominant correlated part);
- the same study with a measured beam, the real pair layout, noise, more pairs
  and a component-separation residual with the actual 402 GHz weight.

## Limits

- Synthetic m<=30 beam, one pair (two in D), nside128/lmax256, one year at
  5 Hz, no noise, no mask, no component separation.
- On-the-fly path only. The scan-buffer pair path combines the two analyzers
  differently and was not measured.
- Both analyzers of a pair share one beam. Beam, pointing and gain mismatch
  within a pair, and the Float32 rounding of the leakage they cause, were not
  measured.
- The raw foreground "delta r" is the size of the numerical error of a
  foreground-dominated channel, not an r bias.
- The (CMB+FG) - FG toy subtracts a known foreground computed in the same
  precision; a real multi-frequency solution weights the 402 GHz channel by a
  factor that was not evaluated.
- CMB statistics come from ten seeds; the 95 % t interval is for the mean, not a
  bound on an unobserved realization.

## Files

Penzias, `/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/pair_science/`:
`setup.json` (input SHA256), `configs/`, `runs/<case>_<precision>/`,
`analysis/<case>/` (`analysis.json`, `curves.npz`, `bb_per_ell.csv`,
`gain_diagnostic.json`), `report_final/` (`delta_r_table.csv`, `summary.json`),
`figures_final/` (PNG), `scripts/`.
