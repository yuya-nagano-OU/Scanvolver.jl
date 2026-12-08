# Multi-detector small case (T1)

Fixed inputs and comparison conditions for the multi-detector work: two detectors
with different pointings, beams, polarisation directions, observing spans and
weights, and two sky realisations. `config.toml` is the single source of truth;
every script reads it. Nothing here changes the package.

## Conventions

- Pointings `(theta, phi, psi)` are used exactly as Falcons/litebird_sim
  `get_pointings` return them (Ecliptic, psi from local East towards local North),
  as the existing Scanvolver runs do. No offset is added.
- Detector frame: beam along +z, polarisation reference along +x. Detectors are
  placed with `detector_quat(theta_fp, phi_fp; psi = orientation)`;
  `pol_angle_rad = 0`, so the two detectors differ in polarisation direction only
  through `orientation`.
- Beams come from `litebird_sim.gauss_beam_to_alm` (mmax = bnmax), skies from an
  explicit Gaussian recipe; both are healpy-packed `(T, E, B)` alms. Skies are
  defined in the pointing frame, so no coordinate rotation appears anywhere.
- No HWP. Falcons exact (analytic) attitude for the main inputs.

## Reproduce

Results live outside the repository, in
`/home/penzias/scanvolver_multidet_small_case_results_20261201`
(`RES`). `D` is this directory. Falcons is a pinned clone (`239f9a6`, v1.1.0) in
`RES/Falcons.jl`, with its own environment `RES/falcons_env`.

```sh
julia --project=$RES/falcons_env $D/generate_pointings.jl $D/config.toml $RES/inputs
P=/home/penzias/anaconda3/envs/lbs_subpix/bin/python   # litebird_sim 0.18.0, ducc0 0.41.0
$P -I $D/generate_harmonics.py $D/config.toml $RES/inputs
$P -I $D/crosscheck_lbs_pointings.py $D/config.toml $RES/inputs
$P -I $D/summarize_inputs.py $D/config.toml $RES/inputs
julia --project=<this worktree> $D/smoke_single_detector.jl $D/config.toml $RES/inputs $RES/smoke 0
```

Every script refuses to overwrite an existing output. `input_summary.json`
records the sha256 of every input file.

## Results of the first generation (2026-12-01)

- Falcons interpolated mode vs litebird_sim (delta_time_s = 60, first day): max
  direction difference 1.8e-15 rad, max psi difference 5.8e-15 rad.
- Falcons exact vs interpolated (same day): up to 9.1e-4 rad in direction. Any
  comparison against a cache must use the attitude mode the cache was built with.
- Coverage (nside 32): 8003 pixels seen by both, 1209 by A only, 556 by B only.
  Valid after `rcond = 1e-2`: A 8001, B 7483, combined 8695. Hit ratio B/A in the
  overlap: 0.47 (5%) to 2.37 (95%).
- beta: max 0.033 rad, min 4.7e-6 rad; no sample below 1e-6 rad, so the
  degenerate `sy < eps` branch is not exercised by this scan (T4 needs synthetic
  samples for that).
- Smoke test, existing single-detector pipeline, Float64, kappa 8, beta_order 8:
  finite pixels A 8001 and B 7483 for both skies, the same counts as the
  independent numpy conditioning in `input_summary.json`.

`explore_conditioning.jl` is the exploration that chose the spans: with 7 days
only 5% of single-detector pixels passed `rcond`.

## T2a: algebraic check of the combination

`t2a_algebra.jl` builds the detector-combined maps in two ways and checks them
against two independent references (see the header of the script):

- route A, sum after contraction (per-detector hit-averaged accumulators, times
  `w_d N_dp`, summed, solved with weighted `h2`, `h4`);
- route B, sum before contraction (`E_d` times `w_d N_dp`, summed on the union of
  hit pixels, one contraction per sky): the structure of the planned E_sum path;
- route C, same beam on both detectors: one unmodified `convolve_to_hdf5` run on
  the merged scan with samples replicated 2:5 (= weights 1:2.5);
- single-detector pixels against the smoke maps.

```sh
julia --project=<this worktree> $D/t2a_algebra.jl $D/config.toml $RES/inputs $RES/smoke $RES/t2a 0 hit-weighted
julia --project=<this worktree> $D/t2a_algebra.jl $D/config.toml $RES/inputs $RES/smoke $RES/t2a_hit_agnostic 1 hit-agnostic
```

Results (2026-12-01, Float64, kappa 8, beta_order 8, l_tile 8), max |dm| / max |m|
over pixels valid in both, all Stokes and skies; tolerance 1e-10:

| check | hit-weighted | hit-agnostic (negative control) |
|---|---|---|
| distinct beams, route A vs B (8695 px) | 4.2e-14 | 5.5e-14 |
| A-only pixels vs smoke A (581 px) | 1.8e-14 | 0 |
| B-only pixels vs smoke B (168 px) | 8.7e-15 | 1.1e-14 |
| same beam, route A vs C (8695 px) | 2.6e-12 | 0.71, 9 mask mismatches |
| same beam, route B vs C | 2.6e-12 | 0.71 |
| overlap pixels only, route A vs C (7946 px) | 2.6e-12 | 0.71 |

Masks agree exactly in every hit-weighted check. The negative control combines
hit-averaged quantities with `w_d` alone, as `detector_groups` does for
co-pointed detectors: routes A and B still agree with each other and with the
single-detector maps, so only route C exposes the missing `N_dp`.

`$RES/t2a/t2a_maps.h5` holds the reference maps (`distinct_route_a`, h5py shape
`(sky, IQU, pixel)`, RING order, NaN unseen), hit counts, weight sums, weighted
`h2`, `h4` and `1/cond`, for comparison with the GPU E_sum path (T6).

After the Codex review of `5e23db8` the verifier checks masks for every sky and
Stokes component (a pixel must be finite in all components or in none), runs two
comparator self-tests that must fail (a finite value in one component of a
rejected pixel, a NaN in one component of a valid pixel), records the expected
outcome of every check for the mode, and exits with status 1 on any deviation.
The rerun is in `$RES/t2a_r2` and `$RES/t2a_r2_hit_agnostic`: every expected
outcome held (exit 0), and all map datasets are bit-identical to `$RES/t2a` and
`$RES/t2a_hit_agnostic`. With the tolerance set to 1e-16 the same run exits 1
(`$RES/probe_exit`).

## T2b: physical check against litebird_sim/ducc0

`t2b_reference.py` makes the reference: the TOD of every detector and sky from
`ducc0.totalconvolve.Interpolator`, called exactly as litebird_sim calls it
without HWP (double precision, epsilon from the config), then a weighted
binning written independently of Scanvolver (real 3x3 normal equations; only the
rcond mask rule is Scanvolver's, so masks are comparable). The first 20000
samples of each detector are also run through `litebird_sim.add_convolved_sky`
and agree exactly. `t2b_settings.sh` runs the smoke and T2a scripts at several
`(kappa, beta_order)`; `t2b_compare.py` applies the criteria in its header and
exits 1 if one fails.

```sh
$P -I $D/t2b_reference.py $D/config.toml $RES/inputs $RES/t2b/reference
# same with t2b_reference_epsilon = 1e-12 in a config copy -> $RES/t2b/reference_eps1e-12
$D/t2b_settings.sh $D/config.toml $RES/inputs $RES/t2b <worktree> 0 4:16 6:16 8:16 12:16 16:16
$D/t2b_settings.sh $D/config.toml $RES/inputs $RES/t2b <worktree> 1 8:8 16:3 16:4 16:6 16:8 16:12
$P -I $D/t2b_compare.py $D/config.toml $RES/t2b
```

Results (2026-12-01), error = max |dm| / max |m_ref| over the combined map and both
single-detector maps, all skies and Stokes; masks equal in every case:

| kappa / beta_order | vs reference (eps 1e-10) | vs reference (eps 1e-12) |
|---|---|---|
| 4 / 16 | 2.1e-4 | 2.1e-4 |
| 6 / 16 | 1.7e-6 | 1.7e-6 |
| 8 / 16 | 1.8e-8 | 1.8e-8 |
| 12 / 16 | 5.3e-11 | 1.7e-12 |
| 16 / 16 | 5.3e-11 | 1.7e-12 |
| 16 / 3 | 5.7e-3 | 5.7e-3 |
| 16 / 4 | 2.5e-4 | 2.5e-4 |
| 16 / 6 | 1.1e-6 | 1.1e-6 |
| 16 / 8 | 3.9e-9 | 3.9e-9 |
| 16 / 12 | 5.3e-11 | 1.7e-12 |
| **8 / 8 (config)** | **1.8e-8** | **1.8e-8** |

The two references differ by 5.4e-11, which is the floor of the middle column.
Converged Scanvolver agrees with the eps 1e-12 reference to 1.7e-12, so the
conventions (psi, beam frame, polarisation sign, normalisation) match
litebird_sim. At the config setting the error is the kappa truncation (1.8e-8 at
beta_order 16) plus a smaller beta_order part (3.9e-9 at kappa 16). All five
criteria pass; every setting's T2a run also met its expected outcomes.

After the Codex review of `de2af89`:

- `t2b_reference.py` judges the litebird_sim function check
  (`t2b_lbs_function_max_rel_diff`, 1e-12; the observed difference is 0). On
  failure it writes only `t2b_reference_failed.json` and exits 1.
- `t2b_compare.py` first requires the settings listed under `[t2b]` in the
  config (the kappa series, the beta_order series, their corner) and the
  `[convolution]` base, with at least `min_series_points` per series, and a
  passing litebird_sim check in every reference summary. Directories that are not
  required are listed but not judged.
- Rerun in `$RES/t2b_r2` (fresh references, bit-identical to `$RES/t2b`, and
  links to the eleven setting directories): preconditions and all five criteria
  pass, exit 0. Probes in `$RES/probe_t2b`: comparing with only `k16_b16` present
  exits 1 and lists the ten missing settings; an impossible litebird_sim limit
  exits 1 and writes no reference.

## T5: moments accumulated over time chunks

`t5_chunks.jl` splits each detector's time stream into 6 equal, 60 equal and 17
uneven chunks (the uneven split starts with chunks of 1 and 2 samples), builds the
existing hit-averaged moments `H_c` of every chunk and ring, and accumulates
`S = sum_c N_c H_c` and the mapmaking statistics (`N`, `sum e^{2i psi}`,
`sum e^{4i psi}`) in the compute precision. The error is absolute in hit-averaged
units, `max |S - S_ref| / N_p` over pixels and moment entries (every entry of a
hit-averaged moment has modulus <= 1).

```sh
julia --project=<this worktree> $D/t5_chunks.jl $D/config.toml $RES/inputs $RES/t5_r3 0
```

The Float64 truth for the Float32 comparisons uses the Float32 plan's `beta_max`
(Codex review of `f1a7a4e`): `automatic_scan_plan` adds a precision-dependent
margin (here 0.033206666811783 for Float64 and 0.033206701278687 for Float32), so
the two automatic plans expand the moments in different Chebyshev bases.

Results of `$RES/t5_r3` (2026-12-01, kappa 8, beta_order 8, GEMM moments), worst
over rings:

| quantity | detector A | detector B |
|---|---|---|
| Float64 splits vs Float64 unsplit | <= 6.2e-14 | <= 1.2e-13 |
| psi sums (Float64), hits | 2.5e-15, exact | 2.1e-15, exact |
| fault, one chunk dropped (must fail) | 1.0 | 0.64 to 1.0 |
| basis change only (Float64, two beta_max) | 9.6e-6 | 7.3e-6 |
| Float32 unsplit vs Float64 truth, same basis | 3.2e-5 | 5.1e-5 |
| Float32 splits vs Float64 truth, same basis | 8.8e-7 to 7.0e-6 | 2.3e-6 to 2.2e-5 |
| Float32 splits vs Float32 unsplit (reported) | 3.1e-5 to 3.5e-5 | 5.1e-5 to 6.4e-5 |

Chunking is exact to rounding in Float64, and in Float32 the chunked sums are
closer to the truth than the existing single-pass moments (shorter sums), in the
same basis. History: the first run (`$RES/t5`, exit 1) judged Float32 splits
against the Float32 unsplit moments with the T1 draft value 1e-5; `$RES/t5_r2`
compared with a Float64 truth in the other basis; `$RES/t5_r3` is the corrected
comparison. The Float32 rule (`t5_float32_max_ratio_to_unsplit = 1.0`) is a
regression condition only.

## Float32 maps against the reference (report only)

`float32_map_check.py` compares single-detector maps from
`smoke_single_detector.jl` with `precision = "Float32"` with the ducc0 reference
(epsilon 1e-12) and with the Float64 map of the same setting. At kappa 16 /
beta_order 16 the truncation is negligible, so the difference is the Float32
error. Results in `$RES/float32_maps`, relative to the map RMS:

| detector, Stokes | median | 99% | max | max where 1/cond > 0.05 |
|---|---|---|---|---|
| A, I | 6.7e-6 | 7.5e-5 | 5.8e-4 | 8.6e-5 |
| A, Q / U | 1.5e-5 / 6.0e-6 | 3.7e-4 / 9.0e-5 | 2.1e-3 / 1.9e-3 | 3.4e-4 / 2.7e-4 |
| B, I | 8.0e-6 | 8.4e-5 | 3.1e-4 | 1.7e-4 |
| B, Q / U | 1.4e-5 / 9.0e-6 | 3.0e-4 / 2.2e-4 | 9.9e-4 / 9.6e-4 | 4.2e-4 / 3.0e-4 |

Normalised by the map maximum instead, the worst values are 0.8e-4 to 1.6e-4 for
I and 2.6e-4 to 6.0e-4 for Q and U, at kappa 8 / beta_order 8 as well (the kappa 8
truncation, 1.8e-8, is negligible next to them). Masks agree. No threshold is
applied: the accuracy the maps need is a science decision.

## T2b-HWP: GPU on-the-fly HWP path against litebird_sim (2026-12-02)

Independent check of the HWP path of the GPU on-the-fly pipeline (Codex branch
`codex/gpu-on-the-fly-completion-20261201`, commit `2f832a5`), whose own HWP
reference shares its angle convention. Settings in `[t2b_hwp]` of `config.toml`:
ideal HWP at 2 pi x 0.61 rad/s, start angle 0.31, per-detector offsets 0.17 / -0.29
in each detector's beam frame, common `start_time_simulation_s = 0`.

- `generate_hwp_angles.jl` (run with the on-the-fly project, i.e. the same pinned
  Falcons) builds the Observation from the config and writes the Falcons pointings
  and HWP angles. The pointings equal the T1 pointings bit for bit.
- `t2b_hwp_reference.py`: litebird_sim 0.18.0 `MuellerConvolver` TOD (epsilon 1e-12),
  binned with litebird_sim's own polarisation angle `_get_pol_angle` (2 alpha + psi
  here), for the ideal matrix and a non-ideal matrix with I <-> P leakage. It fails
  (exit 1, only `t2b_hwp_reference_failed.json`) unless the Falcons eta equals
  start + offset + omega (t - t_sim) within 1e-7 rad (observed 4.6e-9 and 6.7e-9)
  and `add_convolved_sky(hwp_angle, mueller_hwp)` equals the direct call (observed 0).
  It also writes three wrong-angle references (negative controls).
- `t2b_hwp_run.jl` runs `convolve_pointing_to_hdf5` for ideal, mueller and the ideal
  HWP written as a 0f/4f table, at kappa / beta_order 8/8, 12/12, 16/16, plus the
  non-ideal matrix with `lowell_hwp = "full_sum"` at 16/16 (report only).
- `t2b_hwp_compare.py` checks the preconditions, then masks, convergence,
  monotonicity, fourier vs rotating and the negative controls; exit 1 on any deviation.

```bash
GEO=/home/penzias/scanvolver_gpu_geometry_20261201
cd $GEO && julia --project=validation/gpu_pointing_geometry $D/generate_hwp_angles.jl $D/config.toml $RES/inputs $RES/t2b_hwp/angles
$P -I $D/t2b_hwp_reference.py $D/config.toml $RES/inputs $RES/t2b_hwp/angles $RES/t2b_hwp/reference
cd $GEO && julia --project=validation/gpu_pointing_geometry $D/t2b_hwp_run.jl $D/config.toml $RES/inputs $RES/t2b_hwp/runs 0
$P -I $D/t2b_hwp_compare.py $D/config.toml $RES/t2b_hwp/reference $RES/t2b_hwp/runs
```

Combined maps, max over skies and Stokes of max|dm| / max|m_ref|; masks equal everywhere
(9,761 valid pixels), hits 11,232,000:

| kappa / beta_order | ideal | non-ideal matrix | ideal as 0f/4f table |
|---|---|---|---|
| 8 / 8 | 2.8e-8 | 2.9e-8 | 2.8e-8 |
| 12 / 12 | 1.4e-12 | 1.5e-12 | 1.4e-12 |
| 16 / 16 | 3.4e-13 | 3.7e-13 | 3.4e-13 |

The 0f/4f table equals the rotating ideal matrix within 3.3e-15. The non-ideal matrix
with `full_sum` gives 3.9e-13; these skies have no power below ell = 2, so the low-ell
option cannot differ here. The wrong-angle references are rejected: chi = 2 alpha - psi
2.2, chi = psi 3.4, offsets dropped 1.2. Probes in `$RES/probe_t2b_hwp`: a missing run
and an impossible eta tolerance both exit 1. Results in `$RES/t2b_hwp`, logs
`$RES/logs/t2b_hwp_*.log`.

## `t2b_hwp_lowell/`: T2b-HWP and T2b at ell < 2 (2026-12-02)

The T1 skies have no power below ell = 2, so T2b-HWP could not tell the two
`lowell_hwp` options apart. Here both T1 skies get an intensity monopole (30 x the T map
rms) and dipole (10 x rms, a fixed direction per sky). Code under test: Codex commit
`eca264a` (`/home/penzias/scanvolver_gpu_p3_checks_20261202`; the numerics are those of
`a85e866`), GPU 1. The scripts ran from `$RES/t2b_hwp_lowell/scripts/`, where these
files were copied; they are kept byte for byte (absolute paths under `RES`).

- `make_lowell_inputs.py`: the inputs (every file linked except `sky_alm.h5`) and
  `config.toml` (reference epsilon 1e-12; ideal and mueller at kappa / beta_order 16/16,
  plus `mueller_full_sum`). The added ell < 2 part equals T0 + v . n within 5e-16.
- `t2b_hwp_lowell_reference.py`: `ideal` and `mueller` as in T2b-HWP. litebird_sim's
  `MuellerConvolver` has no ell < 2 leakage, i.e. it is the `shifted` model.
  `mueller_full_sum` adds to `mueller` the exact ell <= 1 leakage of a Mueller matrix
  uniform in beam-centred Ludwig-3 coordinates, computed without Scanvolver: the
  real-space leakage beam, its coefficients by Gauss-Legendre quadrature (exact for
  these polynomial integrands), and a ducc0 `Interpolator` with kmax 1. The convention
  (e^{+-2i phi}, Q +- iU, overall sign) is the unique one whose ell >= 2 coefficients
  reproduce litebird_sim's own leakage beams, both for the detector beams and for the
  same beams with the polarisation turned by 45 deg. Also writes `full_sum_wrong_sign`
  (negative control). The first run stopped at the uniqueness check, before the 45 deg
  beams were added: `hwp_reference/t2b_hwp_lowell_reference_v1.py`,
  `t2b_hwp_lowell_reference_failed_v1.json`, `logs/run_lowell_v1.log`.
- `t2b_hwp_lowell_compare.py`: masks and agreement of ideal, mueller and
  mueller_full_sum with their own references, then the three mismatched pairs as
  negative controls; exit 1 on any deviation.
- `run_lowell.sh` runs the three above, then the HWP-free T2b (`t2b_reference.py`,
  `review_gpu_p2/run_otf.jl`, `review_gpu_p2/compare_otf.py` at 5e-12).
- `leak_difference.py`: Scanvolver's mueller_full_sum - mueller against the same
  difference of the reference, i.e. the ell < 2 leakage alone.
- Monopole follow-up. `run_parts.sh` (`make_part_inputs.py`, `analyze_parts.py`):
  monopole-only and dipole-only skies, HWP-free, at six kappa / beta_order settings and
  ungrouped. `run_beams.sh` (`make_beam_variants.py`, `mono_flatness.py`): the monopole
  with the beam's E, B removed and with b_00 only. `monopole_tod.py`: constancy of the
  reference TOD of the monopole. `monopole_rhs_check.py`: the right-hand side for the
  b_00-only beam. `diff_templates.py`: fit of the difference maps on [1, n_x, n_y, n_z].

```bash
O=$RES/t2b_hwp_lowell
mkdir -p $O/scripts $O/logs
cp $D/t2b_hwp_lowell/* $O/scripts/
cd $O
scripts/run_lowell.sh > logs/run_lowell.log 2>&1
$P -I scripts/leak_difference.py hwp_reference/t2b_hwp_lowell_reference.h5 hwp_runs > leak_difference.txt
scripts/run_parts.sh > logs/run_parts.log 2>&1
scripts/run_beams.sh > logs/run_beams.log 2>&1
$P -I scripts/monopole_tod.py config.toml inputs $RES/t2b_hwp/angles > parts/monopole_tod_reference.txt
$P -I scripts/monopole_rhs_check.py parts/monopole_beam00 parts/monopole_beam00_otf/k8_b8 > parts/monopole_rhs_check.txt
$P -I scripts/diff_templates.py hwp_reference/t2b_hwp_lowell_reference.h5 hwp_runs ideal mueller mueller_full_sum
```

With HWP, kappa / beta_order 16/16, max over skies and Stokes of max|dm| / max|m_ref|;
masks equal (9,761 valid pixels). `hwp_compare.json` passes.

| Scanvolver | reference | error |
|---|---|---|
| ideal | ideal | 6.6e-9 |
| mueller | mueller (shifted) | 6.8e-9 |
| mueller_full_sum | mueller_full_sum | 4.9e-9 |
| mueller_full_sum | mueller (shifted) | 2.6 |
| mueller | mueller_full_sum | 1.2 |
| mueller_full_sum | wrong-sign leakage | 1.9 |

The leakage alone (`leak_difference.txt`) agrees within 1.0-1.4e-12 and is 2.0 off the
wrong sign. In the reference, full_sum - shifted is 1.3-2.6 x max |Q|, |U| and 0.9 % of
max |T|. So `full_sum` is right, and litebird_sim 0.18.0 is the `shifted` model.

The agreement is 5-7e-9 here instead of 3.4e-13 because Scanvolver's response to a
monopole is off by a few 1e-9, at every setting:

- HWP-free T2b (`compare_otf.json`) fails: 1.7e-7 against 5e-12 (relative to max |Q| =
  84; 3-4.5e-9 of the monopole).
- Monopole only: 4.47e-9 of max |T_ref| at all six settings and ungrouped. Dipole only:
  at most 1.8e-13 (`parts/analysis.json`).
- Monopole only, exact map T = a_00 b_00 and Q = U = 0: mean T / (a_00 b_00) - 1 =
  +1.30e-9, (max - min) / mean of T 5.31e-9, max |Q| / T 3.47e-9, max |U| / T 2.81e-9;
  the same with E, B removed from the beam and with b_00 only. The reference TOD is
  constant within 9.4e-13 with mean a_00 b_00.
- b_00-only beam: the right-hand side is already off (T 7.5e-10, spin 2 6.0e-10 of its
  maximum). Not a function of the ring alone (scatter within rings 9.6e-10, total
  9.8e-10); correlation with hits -0.37. Cause not found.

Results in `$RES/t2b_hwp_lowell`.

**Correction (2026-12-03): the monopole error above is not Scanvolver's.** Codex's
fault-injection test (`test_banks.jl`, 2026-12-01 23:05) wrote through a symlink into
the shared inputs: detector A's `blm_teb` T b_00 and sky 0's T a_00 each got + 1e-9.
Scanvolver reads `blm_teb`, the references read `blm_teb_mmax`, so only Scanvolver saw
A's monopole gain 3.5e-9 too high. `make_beam_variants.py` here changed only
`blm_teb_mmax`, so Scanvolver never saw the beam variants. On the repaired inputs the
monopole-only error is 2.3e-13 and the HWP agreement 1.9-4.3e-11; `full_sum` is still
right. See `review_monopole/`.

## `t2b_hwp_fourier/`: T2b-HWP with 0f/2f/4f focal-plane tables (2026-12-03)

T2b-HWP checked only the ideal HWP written as a 0f/4f table. Here a non-ideal table
with 2f terms in all nine IQU elements (`scan.hwp = "fourier"`; `docs/hwp_convolution.md`:
M_ij(eta) = M0f_ij + A2_ij cos(2 eta + phi2_ij) + A4_ij cos(4 eta + phi4_ij), in the
focal-plane frame, rows are outputs). Code under test: Codex commit `2ef4c5d`
(`/home/penzias/scanvolver_gpu_float32_groups_20261202`; the numerics are those of
`eca264a`), GPU 0, the T1 inputs (read after the 2026-12-03 repair, see
`review_monopole/`) and the HWP angles of `$RES/t2b_hwp/angles`. The scripts ran from
`$RES/t2b_hwp_fourier/scripts/`, where these files were copied.

litebird_sim's beam-convolving `MuellerConvolver` takes only a fixed matrix rotated by
alpha; its 0f/2f/4f code (`hwp_harmonics`) samples maps at the pointing, without a
beam. The reference therefore uses the linearity of the TOD in the focal-plane Mueller
matrix: d(t) = sum_ab M_ab(eta_t) d_ab(t), with d_ab the TOD of the unit matrix E_ab
through `MuellerConvolver` at alpha = 0 and M_ab(eta_t) the documented formula at each
sample. Scanvolver's split into five static matrices is not used.

- `make_fourier_config.py CONFIG OUT_CONFIG`: the `[t2b_hwp_fourier]` section. Cases
  `fourier` (the non-ideal table), `fourier_rotating` (the non-ideal matrix of T2b-HWP
  rotated, R(-eta) M R(eta), written as a table by a 64-point FFT: other harmonics
  1.7e-16, rotation reproduced within 2.4e-15) and `mueller` (the same matrix as a
  rotating matrix), at kappa / beta_order 8/8, 12/12, 16/16, and the tolerances.
- `t2b_hwp_fourier_reference.py CONFIG INPUT_DIR ANGLES_DIR OUTPUT_DIR`: the references
  and the negative controls `no_2f`, `phase_sign`, `transpose` (from the table) and
  `opposite_rotation` (from the rotating matrix). Self-checks: the combination built for
  R(-eta) M R(eta) equals `MuellerConvolver(M, alpha = eta)` within 1.2e-15 and the
  opposite rotation is 0.53 off; the table formula reproduces the rotation within
  1.6e-15. Binning as in T2b-HWP.
- `t2b_hwp_fourier_run.jl CONFIG INPUT_DIR OUTPUT_DIR [DEVICE]`: the nine Scanvolver runs.
- `t2b_hwp_fourier_compare.py CONFIG REFERENCE_DIR RUNS_DIR OUTPUT_JSON`: preconditions
  (the required reference checks, both references and the four negative controls with
  their models, complete runs with the expected hits), then masks, convergence (1e-8 at
  16/16), monotonicity, `fourier_rotating` against `mueller` (1e-10) and the negative
  controls (> 1e-3). Exit 1 on any failure.
- `run_fourier.sh [DEVICE]`: all of the above; exit 1 at the first failed step.
- `before_review_fix_20261203/`: `run_fourier.sh` and the compare script before Codex's
  review, which found two P2: the wrapper ignored failures of the run and compare steps,
  and the compare script passed when negative controls were missing. `compare.json` was
  written by this version; the fixed version writes the identical JSON.
- `fixcheck.sh OUT_DIR`: the fixes on independent copies: the real data, four damaged
  references (all controls removed, one removed, a wrong model, a missing summary check)
  and the wrapper with a failing run step, a failing compare step and a clean run.

```bash
O=$RES/t2b_hwp_fourier
mkdir -p $O/scripts $O/logs
cp -r $D/t2b_hwp_fourier/. $O/scripts/
cd $O
scripts/run_fourier.sh 0 > logs/run.log 2>&1
bash scripts/fixcheck.sh $O/fixcheck_20261203 > logs/fixcheck.log 2>&1
```

Max over skies and Stokes of max|dm| / max|m_ref|; masks equal (9,761 valid pixels),
hits 11,232,000. `compare.json` passes.

| case | 8/8 | 12/12 | 16/16 |
|---|---:|---:|---:|
| `fourier` | 2.91e-8 | 1.51e-12 | 3.54e-13 |
| `fourier_rotating` | 2.91e-8 | 1.47e-12 | 3.70e-13 |
| `mueller` | 2.91e-8 | 1.47e-12 | 3.73e-13 |

`fourier_rotating` against `mueller` (Scanvolver against itself): 2.1-3.4e-15. Negative
controls at 16/16: `no_2f` 0.169, `transpose` 0.327, `phase_sign` 2.08,
`opposite_rotation` 2.07. All eight fix checks behave as expected, and the originals'
sha256 is unchanged. Not covered: whether the table's angle and phase conventions match
litebird_sim's `hwp_harmonics` (Patanchon et al., angle rho - phi); the docs call eta
"the paper's rho - psi". Checked on 2026-12-03 in `hwp_convention_lbs/`.

## `hwp_convention_lbs/`: the 0f/2f/4f table conventions against litebird_sim (2026-12-03)

`t2b_hwp_fourier/` compared Scanvolver with references built on the same documented
table formula and on `MuellerConvolver`'s matrix convention. It could therefore not tell
whether the formula's angles and phases are those of litebird_sim's own 0f/2f/4f code
(`hwp_harmonics`, Patanchon et al.), nor whether `MuellerConvolver`'s matrix means what
both sides assume (rows are outputs, rotated as R(-alpha) M R(alpha)). Both are checked
here without Scanvolver, on the CPU of penzias2, with litebird_sim 0.18.0 and healpy
1.20.1 (the `lbs_subpix` environment) and the `fourier` and `fourier_ideal` tables of
`$RES/t2b_hwp_fourier/config.toml`.

- `convention_check.py FOURIER_CONFIG OUT_JSON`, two parts:
  - A. `MuellerConvolver` with a delta beam (`gauss_beam_to_alm`, fwhm 0, lmax 24,
    kmax 2) and a sky band-limited to lmax 24, at 4,000 nside-64 pixel centres with
    random psi and alpha, against the pencil model d = (1,1,0) R(-alpha) M R(alpha)
    R(psi) s, for the identity, a random M and the nine unit matrices E_ab, and against
    the same model with M transposed (must fail). Two skies: one with T power at
    ell < 2, and the same sky without it.
  - B. litebird_sim's kernel `hwp_harmonics.mueller_methods.compute_signal_for_one_detector`
    (the function `fill_tod_with_hwp_harmonics` calls),
    d = p(xi - phi)^T T(rho - phi) R(psi + phi) s with p(x) = (1, cos 2x, sin 2x),
    xi = `pol_angle_rad`, phi = the detector's azimuth in the focal plane, psi = the
    pointing angle and rho = the HWP angle, against Scanvolver's documented pencil model
    d = (1,1,0) M(eta) R(psi_B) s with psi_B = psi + xi and eta = rho - xi, on 20,000
    random samples. Seven (xi, phi) pairs, three of them with xi = phi. The table is used
    unchanged, and moved to the beam frame, R(d) T(eta + d) R(-d) with d = xi - phi,
    written again as a 0f/2f/4f table by a 64-point FFT. Negative controls at
    xi = phi = 0: phase sign, transpose, eta = -rho, eta = 2 rho, psi_B = -psi. Other
    angle mappings at xi = 0.6, phi = 0.
- `convention_check_v1.py`: the first version, part A with the first sky only. Its I -> P
  errors (4.9e-2) were traced to the sky's ell < 2 by the second sky of the current
  version. Kept with its output.

```bash
O=$RES/claude_hwp_convention_20261203
mkdir -p $O/scripts $O/logs
cp $D/hwp_convention_lbs/*.py $O/scripts/
cd $O
/home/penzias/anaconda3/envs/lbs_subpix/bin/python -I scripts/convention_check.py \
  $RES/t2b_hwp_fourier/config.toml convention_check.json > logs/convention_check.log 2>&1
# v1 likewise: convention_check_v1.json, logs/convention_check_v1.log
```

Errors are max|d_a - d_b| / max|d_b|. Part B, litebird_sim's kernel against Scanvolver's
model:

| table | xi = phi, same table | xi != phi, same table | xi != phi, beam-frame table |
|---|---:|---:|---:|
| `fourier` | 3.1-4.3e-16 | 2.9-5.3e-2 | 5.3-7.5e-16 |
| `fourier_ideal` | 2.1-2.2e-16 | 2.6-6.2e-16 | 5.0-5.9e-16 |

The beam-frame table has no other harmonics (4.9e-16), reproduces R(d) T(eta + d) R(-d)
within 3.5e-15, and differs from the original by 2.2-3.3e-2 for `fourier` and by 3.4e-16
for the ideal table. Negative controls for `fourier`: phase sign and eta = -rho 0.574,
eta = 2 rho 0.500, psi_B = -psi 0.549, transpose 0.056 (the ideal table is symmetric, so
its transpose agrees, 2.1e-16). At xi = 0.6, phi = 0, eta = rho - phi with
psi_B = psi + phi, and eta = rho with psi_B = psi, are both 0.345 off.

Part A, `MuellerConvolver` against the pencil model (max over the 12 matrices; transposed:
the random M and the six off-diagonal E_ab):

| sky | as assumed | transposed |
|---|---:|---:|
| T at ell < 2 removed | 4.7e-13 | 1.08-1.46 |
| with T at ell < 2 | 4.7e-13, except I -> Q, U 4.9e-2 (random M 1.2e-2) | 1.08-1.47 |

`MuellerConvolver`'s I -> P leakage omits the sky's ell < 2, the "shifted" model of
`t2b_hwp_lowell/`; otherwise its matrix means what both sides assume.

Conclusions:

- For a detector with xi = phi, the table formula and litebird_sim's kernel agree to
  rounding with eta = rho - xi and psi_B = psi + xi, i.e. `hwp_angle_offset_rad` = -xi.
  The docs' "the paper's rho - psi" means this eta.
- For xi != phi, litebird_sim's table belongs in the beam frame as R(d) T(eta + d) R(-d),
  d = xi - phi: again a 0f/2f/4f table, but a different one per detector (2-3% here).
  The ideal HWP is invariant, which is why T2b-HWP could not see this.
- Finding (P3): `ext/gpu_pointing/hwp_config.jl:37` (Codex commit `2ef4c5d`) passes the one `[hwp]` table to all
  detectors, and per detector only `hwp_angle_offset_rad` can be set. A focal plane needs
  per-detector tables (or the transform from xi and phi), and detectors may share a beam
  group only if their tables are equal too.

## Reviews of the GPU on-the-fly code (Codex)

Scripts Claude used to review Codex's GPU on-the-fly pipeline, kept byte for byte as
they were run (with the absolute paths under `RES`). They only read Codex's worktrees.

### `review_gpu_on_the_fly/`: first review, Codex commit `2f832a5` (2026-12-02)

- `run_final.jl` runs `convolve_pointing_to_hdf5` on the T1 case at kappa / beta_order
  8/8 and 16/16 (GPU 0).
- `compare_otf.py` compares those combined maps with the T2b reference (epsilon 1e-12):
  complete run, masks, weight sum, hits, and error <= 3e-8 (8/8) and 5e-12 (16/16);
  exit 1 otherwise. Writes `$RES/review_codex/compare_otf.json`.
- `payload_probe.jl` prints Codex's memory estimate and pixel-block plan for the
  representative production setting (nside 512, lmax 1024, bnmax 30, kappa 16,
  beta_order 16).

```bash
GEO=/home/penzias/scanvolver_gpu_geometry_20261201     # at 2f832a5
R=$D/review_gpu_on_the_fly
cd $GEO && julia --project=validation/gpu_pointing_geometry $R/run_final.jl $RES/review_codex/otf
$P -I $R/compare_otf.py
cd $GEO && julia --project=validation/gpu_pointing_geometry $R/payload_probe.jl
```

Combined-map error 1.03e-8 (8/8) and 9.36e-13 (16/16); masks (8,695 valid pixels),
weight sum and hits (11,232,000) equal.

### `review_gpu_p2/`: review of the P2 fixes, Codex commit `a85e866` (2026-12-02)

Code under test: `/home/penzias/scanvolver_gpu_p2_20261202`, branch
`codex/gpu-p2-review-fixes-20261202`. `gpu0.sh` and `gpu1.sh` run everything and log
the commits under test; they source `common.sh` from `$RES/review_p2/scripts/`, where
these files were copied. Output in `$RES/review_p2`, logs in `$RES/review_p2/logs/`.

- Regression (`gpu0.sh`): `run_otf.jl` and `compare_otf.py` against the T2b reference,
  then the T2b-HWP runs and comparison of this directory, all on `a85e866`.
- Same beam (`gpu1.sh`): `make_same_beam.py` writes inputs in which beam B is replaced
  by beam A (read by the references) and a config in which detector B has
  `beam_index = 1` (read by the pipeline with the original inputs), so the pipeline
  groups the two detectors. References from `t2b_reference.py` (epsilon 1e-12) and
  `t2b_hwp_reference.py` on those inputs; HWP-free runs with and without grouping;
  the T2b-HWP runs and comparison.
- `probe_p2.jl`: drops one 32-sample time block of detector B inside one pixel block
  (by editing the cached coverage table) and resumes that block. Expected: the hit
  check stops with exactly 32 missed samples and the block is neither committed nor
  marked verified. Also expects HWP and interpolated runs without
  `scan.start_time_simulation_s` to be rejected before `maps.h5` exists.

```bash
mkdir -p $RES/review_p2/scripts $RES/review_p2/logs
cp $D/review_gpu_p2/* $RES/review_p2/scripts/
cd $RES/review_p2 && nohup scripts/gpu0.sh > logs/gpu0.log 2>&1 < /dev/null &
cd $RES/review_p2 && nohup scripts/gpu1.sh > logs/gpu1.log 2>&1 < /dev/null &
```

Combined maps, max over skies and Stokes of max|dm| / max|m_ref|:

| check | 8 / 8 | 16 / 16 |
|---|---|---|
| regression, no HWP (T2b reference) | 1.03e-8 | 9.35e-13 |
| regression, ideal HWP (T2b-HWP reference) | 2.81e-8 | 3.40e-13 |
| regression, non-ideal matrix | 2.91e-8 | 3.71e-13 |
| same beam, no HWP, grouped | 1.05e-8 | 4.70e-13 |
| same beam, no HWP, not grouped | - | 4.79e-13 |
| same beam, ideal HWP, grouped | 2.81e-8 | 3.43e-13 |
| same beam, non-ideal matrix, grouped | 2.91e-8 | 3.74e-13 |

Every comparison passes (exit 0) and every block is hit-verified. `a85e866` differs
from `2f832a5` by at most 3.4e-14 (no HWP) and 2.1e-15 (HWP), with equal hits.
Grouped and ungrouped differ by 2.5e-14; grouping halves the operator builds
(144 -> 72 without HWP). The probe stopped with "pixel block 4 detector 2 missed
samples: actual=1254240, expected=1254272"; both configs without an origin were
rejected.

### `review_gpu_p3/`: review of the P3 crash fixes, Codex commit `eca264a` (2026-12-02)

Code under test: `/home/penzias/scanvolver_gpu_p3_checks_20261202`, branch
`codex/gpu-p3-resilience-checks-20261202`, and `a85e866` for the behaviour before the
fix. The scripts ran from `$RES/review_p3/scripts/`, where these files were copied.
Output in `$RES/review_p3`, logs (with the commits under test) in `$RES/review_p3/logs/`.
Every kill is SIGKILL.

- Pipeline (`run_kill.sh CODE_WORKTREE DEVICE NAME`): `kill_driver.py` runs `kill_run.jl`
  on the T1 case with an ideal HWP (kappa / beta_order 8/8, 8 blocks). One uninterrupted
  reference, then for each delay 0.05 / 0.15 / 0.4 / 0.8 s after the second committed
  block: a killed run, a read with `read_pointing_hdf5`, a `resume=true` run, and a
  comparison with the reference. Writes `$RES/review_p3/NAME/kill_results.json`.
- Synthetic checkpoint at production size, CPU and HDF5 only: nside 512 (3,145,728
  pixels), 32 detectors, 4 skies, 2048-pixel blocks (1,536 blocks). Dataset names,
  shapes, chunks, fill values and commit order follow `open_checkpoint` /
  `commit_block!`; each block gets known values.
  - `run_stress.sh` (`stress_writer.jl`, `stress_check.jl`, `stress_driver.py`): variant
    `rewrite` rewrites the vlen `detector_hwp_modes` in every block as `a85e866` does;
    `once` writes them at creation as `eca264a` does. Each trial resumes the same file
    and is killed at a random 0.05-3 s after its first commit; the check compares the
    committed blocks by slice. `stress_driver.py` was changed between the two stages so
    that a completed file is replaced; the `rewrite` stage never completed a file.
  - `run_stress2.sh VARIANT TRIALS SEED` (`stress_writer2.jl`, `stress_check2.jl`,
    `stress_driver2.py`): `once`, and `early` = `once` with every chunked dataset
    created with `alloc_time = :early`. The check also reads every dataset whole, as
    `read_pointing_hdf5` does; a writer that cannot write at all is counted against
    the previous kill. The optional `KILL_AT` of `stress_writer2.jl` was added after
    these runs; without it the writer is unchanged.
  - `run_alloc_probe.sh`: for `once` and `early`, the writer kills itself between writes
    (start of block 1, after detector 16 of block 301, after detector 32 of block 601,
    start of block 901), the file is checked, `chunk_state.jl` records the chunk count,
    a hash of the chunk addresses and the file size, and the next step resumes; the last
    step runs to completion. `alloc_cost.jl` times the creation of both layouts.

```bash
mkdir -p $RES/review_p3/scripts $RES/review_p3/logs
cp $D/review_gpu_p3/* $RES/review_p3/scripts/
cd $RES/review_p3
scripts/run_kill.sh /home/penzias/scanvolver_gpu_p2_20261202 0 kill_a85e866 > logs/kill_a85e866.log 2>&1
scripts/run_kill.sh /home/penzias/scanvolver_gpu_p3_checks_20261202 0 kill_eca264a > logs/kill_eca264a.log 2>&1
scripts/run_stress.sh > logs/stress.log 2>&1
scripts/run_stress2.sh once 40 3 > logs/stress2_once.log 2>&1
scripts/run_stress2.sh early 40 4 > logs/stress2_early.log 2>&1
scripts/run_alloc_probe.sh > logs/alloc_probe.log 2>&1
```

Pipeline, max over skies and Stokes of max|dm| / max|m_ref| after resuming:

| kill after | `a85e866` | `eca264a` |
|---|---|---|
| 0.05 s | resumed, 1.9e-15 | resumed, 1.9e-15 |
| 0.15 s | resumed, 1.9e-15 | resumed, 1.9e-15 |
| 0.4 s | read and resume fail: `bad heap index` | resumed, 1.9e-15 |
| 0.8 s | read and resume fail: `bad heap index` | resumed, 7.7e-16 |

Resumed runs have masks, hits and weight sum equal to the reference, with every block
committed and hit-verified.

Synthetic checkpoint (libhdf5 2.3.0, HDF5.jl 0.17.4):

| writer | kills | broken | failure |
|---|---|---|---|
| `rewrite` (as `a85e866`) | 8 | 8 | `bad heap index` in `detector_hwp_modes` |
| `once` (as `eca264a`), `run_stress.sh` | 7 | 1 | next writer fails: `addr overflow` (chunk past the end of allocation); slice check passes |
| `once` (as `eca264a`), `run_stress2.sh` | 36 | 1 | whole read of `hits` fails: `addr overflow` |
| `early` | 34 | 0 | - |

In both broken `once` files the committed blocks still read back by slice (1,493 and 90
blocks). In the probe, every kill between writes left a readable, resumable file for
both layouts. With the default allocation the on-disk index holds only committed chunks
(e.g. 19,200 `hits` chunks after 300 blocks). With early allocation the chunk counts,
address hashes and file size (4,896,804,559 bytes) are identical from creation to
completion. Early creation takes 4.8 s; unwritten pixels read 0 (`hits`) and NaN
(`map`) in both layouts.

### `review_gpu_f32/`: review of the many-detector Float32 study, Codex commit `2ef4c5d` (2026-12-02)

Code under test: `/home/penzias/scanvolver_gpu_float32_groups_20261202`, branch
`codex/gpu-many-detector-float32-20261202`; Codex's study in
`/home/penzias/scanvolver_gpu_float32_groups_results_20261202/study`. The
scripts ran from `$RES/review_f32/scripts/`, where these files were copied. Output and
logs (with the commit under test) in `$RES/review_f32`. GPU 0.

- `recheck_f32.py STUDY_DIR OUT_JSON [KIND:COUNT,...]` recomputes Codex's table from the
  saved `maps.h5`, `config.toml` and `measurement.toml`, without Codex's analysis code:
  run records, detector configs, masks, RMS and max-over-max ratios against Float64,
  grouped minus individual, hits and pixel statistics. Reports, does not judge.
- `run_more_detectors.jl CONFIG INPUT_DIR ROOT KIND COUNT [DAYS]` runs Codex's fixture
  (detector formulas copied from `study_many_detector_precision.jl`, so the first 512
  detectors are Codex's) at another detector count, optionally with every detector
  observing DAYS days, in three variants: Float64 grouped, Float32 individual, Float32
  grouped. `run_more_detectors_v1.jl` is the version before DAYS was added; the 2048
  run used it, and with DAYS = 1 both run the same.
- `run_d2048.sh`: 2048 detectors, no HWP, then the recheck.
- `run_days.sh`: 512 detectors x 4 days and 128 x 16 days (the hits per pixel of 2048 x
  1 day), no HWP, then `f32_error_vs_hits.py` (error per hit-count quartile) over all
  no-HWP cases.

```bash
STUDY=/home/penzias/scanvolver_gpu_float32_groups_results_20261202/study
O=$RES/review_f32
mkdir -p $O/scripts $O/logs
cp $D/review_gpu_f32/* $O/scripts/
cd $O
$P -I scripts/recheck_f32.py $STUDY recheck_f32.json
scripts/run_d2048.sh > logs/d2048.log 2>&1
scripts/run_days.sh > logs/days.log 2>&1
```

Codex's numbers are reproduced: RMS ratio against Float64 2.13-2.21e-6, max-over-max
3.33-3.48e-6, grouped / individual RMS at most 1.000774, grouped - individual
max-over-max at most 1.414e-6. Masks equal (12,288 valid pixels), hits and weight sums
bit-identical, other pixel statistics within 1.2e-15. Grouping is real: 72 operator
builds without HWP and 216 with the ideal HWP, against 2304-36864 and 6912-110592
individually.

No HWP, RMS(m32 - m64) / RMS(m64) for Q, and grouped - individual (max over Q and U)
in units of RMS(m64):

| detectors x days | median hits per pixel | Q individual | Q grouped | grouped - individual |
|---|---:|---:|---:|---:|
| 32 x 1 | 213 | 2.21e-6 | 2.21e-6 | 3.6e-7 |
| 128 x 1 | 834 | 2.19e-6 | 2.17e-6 | 2.9e-7 |
| 512 x 1 | 3,275 | 2.19e-6 | 2.07e-6 | 6.3e-7 |
| 2048 x 1 | 13,056.5 | 2.23e-6 | 2.66e-6 | 3.0e-6 |
| 512 x 4 | 13,066.5 | 2.16e-6 | 2.09e-6 | 7.4e-7 |
| 128 x 16 | 13,067 | 2.07e-6 | 2.06e-6 | 2.9e-7 |

T stays at 5e-7 or below. The grouped Q/U error grows with the number of detectors in
the group, not with hits per pixel. The group sum is Float32 (`group_sums` allocated
with `eltype(state.sums)` at `ext/gpu_pointing/on_the_fly.jl:315`, one detector added at
a time at `:358`), and the `e^{2i psi}` moments cancel between detectors of different
orientation. A Float64 group sum is the suggested fix. Wall time at 2048 detectors:
Float64 grouped 438.6 s, Float32 individual 231.7 s, Float32 grouped 88.3 s.

### `review_monopole/`: check of Codex's monopole diagnosis, Codex commit `1bbe5d6` (2026-12-03)

Codex traced the monopole error of `t2b_hwp_lowell/` to the inputs
(`/home/penzias/scanvolver_monopole_20261203`, branch
`codex/fix-monopole-response-20261203`; results and the inputs before the repair in
`/home/penzias/scanvolver_monopole_results_20261203`). Code under test: `eca264a`, the
checkout used on 2026-12-02 (`/home/penzias/scanvolver_gpu_p3_checks_20261202`; `src`,
`ext` and `Project.toml` are the same at `2ef4c5d` and `1bbe5d6`), GPU 1. The scripts ran
from `$RES/claude_monopole_check_20261203/scripts/`, where these files were copied.

- `check_inputs.py BACKUP_DIR CURRENT_DIR`: every dataset and attribute of `sky_alm.h5`
  and `beam_alm.h5` before and after the repair, `blm_teb` against `blm_teb_mmax`, the
  sky a_lm at l < 2 and b_00 against 1/sqrt(4 pi). Reads only.
- `make_injection_inputs.py MONOPOLE_INPUT_DIR BACKUP_BEAM OUT_ROOT`: independent copies of
  the 2026-12-02 monopole-only sky with the repaired beam (`consistent`) and with A's
  `blm_teb` T b_00 + 1e-9 (`a_b00_plus_1e-9`, equal element by element to the backup).
- `compare_incident.py ORIGINAL_RUN INJECTED_RUN CONSISTENT_RUN`: maps and right-hand
  sides of both against the 2026-12-02 run.
- `make_beam_variants.py`: as in `t2b_hwp_lowell/`, but changing `blm_teb` and
  `blm_teb_mmax` alike and checking that they agree before and after.
- `rerun.sh [DEVICE]`: the reproduction (no HWP, 8/8), then the whole `t2b_hwp_lowell/`
  check on the repaired inputs with its committed scripts and the fixed beam variants.
- `normalisation.py LABEL=RUN_DIR:REF_H5:DATASET ...`: the same errors divided by
  max |ref_k| and by max |ref_T|.

```bash
O=$RES/claude_monopole_check_20261203
mkdir -p $O/scripts $O/logs
cp $D/review_monopole/* $O/scripts/
cd $O
$P -I scripts/check_inputs.py /home/penzias/scanvolver_monopole_results_20261203/original_inputs_before_repair $RES/inputs > logs/check_inputs.json
scripts/rerun.sh 1 > logs/rerun.log 2>&1
cd $RES
$P -I $O/scripts/normalisation.py \
  T1_noHWP=review_p2/regression/otf/k16_b16:t2b_r2/reference_eps1e-12/t2b_reference.h5:combined \
  T1_ideal=t2b_hwp/runs/ideal_k16_b16:t2b_hwp/reference/t2b_hwp_reference.h5:ideal/combined \
  T1_mueller=t2b_hwp/runs/mueller_k16_b16:t2b_hwp/reference/t2b_hwp_reference.h5:mueller/combined \
  lowell_noHWP=$O/lowell/otf/k16_b16:$O/lowell/reference/t2b_reference.h5:combined \
  lowell_ideal=$O/lowell/hwp_runs/ideal_k16_b16:$O/lowell/hwp_reference/t2b_hwp_lowell_reference.h5:ideal/combined \
  lowell_mueller=$O/lowell/hwp_runs/mueller_k16_b16:$O/lowell/hwp_reference/t2b_hwp_lowell_reference.h5:mueller/combined \
  lowell_full_sum=$O/lowell/hwp_runs/mueller_full_sum_k16_b16:$O/lowell/hwp_reference/t2b_hwp_lowell_reference.h5:mueller_full_sum/combined \
  > $O/logs/normalisation.txt
```

The diagnosis holds, and the monopole P2 of `t2b_hwp_lowell/` is withdrawn.

- Inputs: only two elements changed (A's `blm_teb` T b_00 0.28209479177387814 ->
  0.28209479277387817, sky 0's T a_00 0 -> 1e-9), and the repair undid exactly these.
  After it, `blm_teb` equals `blm_teb_mmax` everywhere, b_00 = 1/sqrt(4 pi) for both
  detectors and both datasets, and both skies are zero at l < 2.
- Cause: `test_banks.jl` (`2ef4c5d`) line 36 used Julia's default `cp`, which copied the
  symlinks of `own_inputs/` (2026-12-01 23:05, pointing at `$RES/inputs`); lines 41 and 45
  then added 1e-9 through them. Scanvolver reads `blm_teb`
  (`ext/gpu_pointing/beam_bank.jl:52`), the references read `blm_teb_mmax`.
- Reproduction, monopole only, no HWP, 8/8, exact map T = a_00 b_00, Q = U = 0:

| beam | mean T / (a_00 b_00) - 1 | (max - min) / mean T | max abs Q / T | max abs U / T |
|---|---:|---:|---:|---:|
| 2026-12-02 run | +1.30e-9 | 5.31e-9 | 3.47e-9 | 2.81e-9 |
| `a_b00_plus_1e-9` | +1.30e-9 | 5.31e-9 | 3.47e-9 | 2.81e-9 |
| `consistent` | +4.4e-16 | 1.7e-14 | 1.1e-14 | 5.8e-15 |

  `a_b00_plus_1e-9` against the 2026-12-02 run: maps 6.6e-15 / 8.4e-15 / 4.0e-15 of
  max |T|, right-hand side 4.5e-16. `consistent` against it: 4.47e-9 and 7.46e-10, the
  reported error itself.
- `t2b_hwp_lowell/` on the repaired inputs (`lowell/`): with HWP 4.1e-11 (ideal),
  4.3e-11 (mueller), 1.9e-11 (full_sum), down from 6.6e-9, 6.8e-9, 4.9e-9; the
  mismatched pairs 2.6, 1.2, 1.9 and the leakage alone 1.0-1.4e-12 as before;
  `hwp_compare.json` passes. Monopole only 2.3e-13 (was 4.47e-9), dipole only 1.8e-13.
  Monopole flatness 1.3-1.6e-14 with all three beams; b_00-only right-hand side 8.4e-16
  (was 7.5e-10).
- The HWP-free T2b still exceeds 5e-12 (1.35e-11), because errors are divided by each
  Stokes map's own maximum and T is 68 x Q here (4 x in T1). Divided by max |T| it is
  1.6-2.1e-13, the level of T1 (`logs/normalisation.txt`):

| comparison | T / Q / U error over max abs T | max abs T / max abs Q |
|---|---|---:|
| T1, no HWP | 9.4e-13 / 9.2e-14 / 1.3e-13 | 3.9 |
| ell < 2, no HWP | 1.6e-13 / 2.1e-13 / 1.6e-13 | 68 |
| T1, ideal HWP | 8.9e-14 / 8.8e-14 / 8.4e-14 | 4.1 |
| ell < 2, ideal HWP | 2.3e-13 / 5.4e-13 / 2.9e-13 | 75 |

  The rest is the reference's precision: its monopole TOD is flat only within 9.4e-13
  (epsilon 1e-12), while Scanvolver's monopole map is exact within 1.7e-14. The 5e-12
  threshold was not changed.
- Codex's fix: numerics unchanged; every writable fault-injection copy now uses
  `follow_symlinks=true` with an inode check; the remaining symlinks are read only.
  The shared inputs' sha256 was the same before and after these runs.

### `review_gpu_f64_groups/`: review of the Float64 group sums, Codex commit `6fa6e9b` (2026-12-03)

Codex's fix for the P3 of `review_gpu_f32/`. Code under test:
`/home/penzias/scanvolver_float64_group_moments_20261203`, branch
`codex/float64-group-moments-20261203` (from `1bbe5d6`), implementation `6fa6e9b`.
`ext/` and `src/` are unchanged from there to `e63b65f`, the head at review time.
The weighted group sum is now ComplexF64 (`add_group_moments!`). It is written back
to ComplexF32 once per group and pixel block, outside the l loop
(`operator_group_moments!`). Float64 runs compute as before, and the payload
estimate counts the group buffers at 16 bytes.

Codex measured 12 runs on GPU 0, with repaired copies of the shared inputs, in
`/home/penzias/scanvolver_float64_group_moments_results_20261203/runs`. Three cases
(no HWP with 2048 and 512 detectors, ideal HWP with 512), each in four variants:
Float64 grouped, Float32 individual and Float32 grouped at `1bbe5d6`, and Float32
grouped with the fix. Nothing was rerun here.

- `recheck_group_f64.py OUT_JSON CODEX_CASE_DIR [MY_D2048_DIR]` recomputes the errors
  from the saved `maps.h5`, `config.toml` and `measurement.toml`, without Codex's
  analysis code. Definitions as in `review_gpu_f32/f32_error_vs_hits.py`:
  RMS(m - m64) / RMS(m64) per Stokes, max over skies, overall and by hit-count
  quartile, and max|d| / max|m64|. It also checks that configs, masks, summed hits
  and weight sums are equal, and records the precision attributes. With
  MY_D2048_DIR (`$RES/review_f32/runs/none/d2048`) it checks that Codex's 2048
  detectors are those of `review_gpu_f32/` and compares the baseline maps.

```bash
C=/home/penzias/scanvolver_float64_group_moments_results_20261203/runs
O=$RES/review_f64_groups_20261203
mkdir -p $O/scripts $O/logs
cp $D/review_gpu_f64_groups/* $O/scripts/
cd $O
$P -I scripts/recheck_group_f64.py recheck_none_d2048.json $C/none/d2048 \
  $RES/review_f32/runs/none/d2048 > logs/recheck_none_d2048.log 2>&1
$P -I scripts/recheck_group_f64.py recheck_none_d512.json $C/none/d512 > logs/recheck_none_d512.log 2>&1
$P -I scripts/recheck_group_f64.py recheck_ideal_d512.json $C/ideal/d512 > logs/recheck_ideal_d512.log 2>&1
```

All configs, masks (12,288 valid pixels), hits and weight sums are equal. The fixed
runs record `group_moment_precision = Float64` and
`group_moment_accumulation = Float64.v1`. Codex's 2048 detectors are those of
`review_gpu_f32/`, with bit-identical hits. Against my earlier runs, Codex's Float64
map differs by 8.6e-13 in T and 5e-16 in Q/U (the input repair). The Float32
baselines agree within 2.5e-7.

RMS ratios for Q / U, in units of RMS(m64):

| case | Float32 individual - Float64 | Float32 grouped - Float64, before / after | grouped - individual, before / after |
|---|---|---|---|
| no HWP, 2048 | 2.23e-6 / 2.19e-6 | 2.66e-6 / 2.50e-6, 2.18e-6 / 2.13e-6 | 3.0e-6 / 2.8e-6, 5.3e-7 / 5.5e-7 |
| no HWP, 512 | 2.20e-6 / 2.14e-6 | 2.07e-6 / 2.04e-6, 2.18e-6 / 2.13e-6 | 6.3e-7 / 6.1e-7, 3.1e-7 / 3.2e-7 |
| ideal HWP, 512 | 2.19e-6 / 2.16e-6 | 2.17e-6 / 2.14e-6, 2.17e-6 / 2.13e-6 | 4.0e-7 / 4.0e-7, 3.6e-7 / 3.7e-7 |

T is unchanged: grouped - individual is 5.0e-7 at 2048 and 2.7e-7 at 512.

By hit-count quartile at 2048 detectors, grouped - individual Q was 0.9, 1.8, 5.0 and
2.6e-6 before the fix, and is 5.5, 5.4, 5.3 and 5.3e-7 after it.

From Codex's records:
- Estimated peak: +38 MiB at 2048 detectors without HWP (1416 -> 1454 MiB) and +217 MiB
  with the ideal HWP (1879 -> 2096 MiB, three group buffers).
- Recorded moment bytes match the estimate.
- Wall time: +1-3% (2048 detectors without HWP: 78.5 -> 80.9 s).
- Codex's 151 tests: passing in the logs; not rerun here, because GPU 0 was busy
  with the measurements.

### `review_auto_plan/`: review of the HDF5 early allocation, the saved resume plan and the automatic parameters, Codex commits `867f780`, `2fa0707`, `379a688` (2026-12-04)

Three stacked branches of Codex: `codex/checkpoint-early-allocation-20261203`
(`0832817..867f780`), `codex/resume-saved-plan-20261203` (`867f780..2fa0707`) and
`codex/auto-pointing-plan-20261203` (`2fa0707..379a688`). They resolve the P2 of
`review_gpu_p3/` (a kill during a large write corrupts the chunk index) and its P3 (a
resume repartitions with the free GPU memory). New P3: with early allocation every
shard and the merge output allocate the whole file at initialisation. Most of it is
the per-detector datasets, 40 bytes per pixel and detector: 126 GB per file for 1000
detectors at nside 512, three such files with two GPUs.

Results in `$RES/review_auto_plan_20261204` (`O` below). Every GPU run used GPU 1 and
the auto-plan worktree `/home/penzias/scanvolver_auto_pointing_plan_20261203`
(`379a688`) as the Julia project.

- `prepare_inputs.sh` makes physical copies, checked by sha256. `large_inputs/` is
  Codex's lmax1024 / nside512 fixture. `small_inputs/` is the lmax64 / nside32 sky and
  beam of Codex's Float64 group-sum runs, with the config of the auto-plan worktree.
- `audit_allocation.py OUT_JSON ROOT...` opens every checkpoint under Codex's three
  result directories read-only (h5py). Per chunked dataset it reads the allocation time
  from the creation property list and counts allocated against full chunks. It compares
  the largest chunk end with the file size and with the end-of-file address (EOA) parsed
  from the superblock.
- `plan_then_run_no_budget.jl INPUTS ROOT` plans without `device_budget_bytes` and runs
  at once in the same process. It runs one widest block near the equator and records the
  free memory before planning, after it and at the run.
- `auto_vs_default.jl CONFIG INPUTS ROOT COUNT VARIANT` runs Codex's study configuration
  (no HWP, one shared beam, COUNT detectors of one day, Float32, grouped). VARIANT is
  `default` (the defaults), `study` (Codex's study settings) or `auto`
  (`plan_pointing_convolution`). A two-detector warm-up runs first.
- `compare_variants.py OUT_JSON CASE_DIR F64_REFERENCE_DIR CODEX_FIXED_DIR` compares the
  three variants with Codex's Float64 grouped run of the same detectors, and `study` with
  Codex's Float32 run at the same settings (`6fa6e9b`).
- `run_all.sh` was the first queue. It only waited until no process held a GPU, and it
  was stopped. Another session runs its jobs back to back, so the check passed between
  two of them and the next job overlapped `large_no_budget_v2` and the 512-detector
  `default` and `study` runs. Those two were moved to `overlapped/first_queue/`; the
  overlapped `default` took 130.8 s against 43.8 s.
- `run_rest.sh` ran the six comparisons again. It waits until no GPU process and no Julia
  process (the idle IJulia kernel aside) has been seen for ten minutes. During a run it
  samples them every 5 s and repeats a run that overlapped. None did.

```bash
O=$RES/review_auto_plan_20261204
mkdir -p $O/scripts $O/logs && cp $D/review_auto_plan/* $O/scripts/
bash $O/scripts/prepare_inputs.sh
cd $O
$P -I scripts/audit_allocation.py audit_allocation.json \
  /home/penzias/scanvolver_checkpoint_allocation_results_20261203 \
  /home/penzias/scanvolver_resume_saved_plan_results_20261203 \
  /home/penzias/scanvolver_auto_pointing_plan_results_20261203 > logs/audit_allocation.log
setsid nohup bash scripts/run_rest.sh > logs/run_rest.log 2>&1 < /dev/null &
F=/home/penzias/scanvolver_float64_group_moments_results_20261203/runs/none
for n in 512 2048; do
  $P -I scripts/compare_variants.py compare_d$n.json d$n $F/d$n/baseline_f64_grouped $F/d$n/candidate_f32_grouped
done
```

`large_no_budget_v2/` came from `run_all.sh`. `large_no_budget/` (09:58) ran an earlier
version of `plan_then_run_no_budget.jl` without the Symbol-to-String conversion. It
stopped in `TOML.print` after the run, so its `record.toml` is partial; the run itself
was accepted (`run_immediately/summary.toml`).

Results:
- Audit: the 241 checkpoints written by the new code are early, fully allocated and
  within their EOA. The corrupted legacy file
  (`checkpoint_allocation_results_20261203/baseline_random_io/checkpoint_1.h5`) has
  chunks beyond its EOA (3,313,535,770 < 3,316,714,266 bytes).
- No-budget plan: budget 40.6 GB, estimate 30.2 GB. It chose `band_rings` 1,
  `max_pixels` 2048 (2047 blocks), `l_tile` 64, chunk 262144, and the run was accepted
  both times. In the second run, another session's job had started on the same GPU one
  second before. The free memory fell by 278,069,248 bytes between planning and the run,
  and the run's budget was 222 MB below the plan's. The run was still accepted, with the
  plan's fingerprint, because the estimate left 10.2 GB.
- Comparison (lmax64 / nside32, no HWP, one run each):

| variant | blocks | l_tile | sky batch | chunk | estimate | 512 detectors | 2048 detectors |
|---|---:|---:|---:|---:|---:|---:|---:|
| default | 32 | 8 | 2 | 262144 | 1.21 GB | 43.8 s | 166.0 s |
| Codex's study settings | 8 | 8 | 1 | 262144 | 1.52 GB | 20.3 s | 81.7 s |
| automatic | 8 | 64 | 2 | 86400 | 2.67 GB | 20.9 s (+0.1 s planning) | 82.2 s (+1.3 s planning) |

Masks, hits and weight sums equal those of the Float64 reference. RMS(m - m64) /
RMS(m64) for I / Q / U is 2.13 / 2.18 / 2.13e-6 for the default and the study settings,
and 2.19 / 2.25 / 2.20e-6 for the automatic choice, at both counts. Automatic minus
default is at most 1.05e-6 of max|m64|. The study run differs from Codex's run at the
same settings by 1.1-2.8e-7 of max|m64| and is not bit-identical (the known
nondeterministic order of addition).

### `review_plan_reuse/`: review of the DevicePlan reuse, Codex commit `91a7627` (2026-12-04)

Codex's `codex/reuse-device-plans-20261204` (`379a688..91a7627`, implementation
`f97790a`) keeps each detector's `DevicePlan` for the whole run, within
`plan_cache_budget` (default 8 MiB), and replaces the full Manifest check on every
borrow with a comparison of the environment files' size, mtime, ctime and inode. No
findings. One usage note: a plan is accounted at 3,304 bytes (160 of them GPU arrays),
so the default budget retains about 2,540 detectors and rebuilds the rest every block.

Results in `$RES/review_plan_reuse_20261204` (`O` below). Every run used GPU 1. Base
runs used the auto-plan worktree `/home/penzias/scanvolver_auto_pointing_plan_20261203`
(`379a688`) and reuse runs Codex's worktree
`/home/penzias/scanvolver_reuse_device_plans_20261204` (`91a7627`) as the Julia project.
Neither worktree was written to.

- `inputs/` are physical copies of `review_auto_plan_20261204/small_inputs` (the lmax64
  / nside32 sky and beam and the auto-plan worktree's config), sha256 equal.
- `reuse_check.jl CONFIG INPUTS ROOT COUNT HWP BUDGET STRESS` runs COUNT detectors from
  the generator of `review_auto_plan/auto_vs_default.jl` (orientations, focal positions,
  start times and weights unlike Codex's benchmark), one shared beam, one day each,
  Float32, grouped, with Codex's benchmark settings (8 blocks, l_tile 8, sky batch 2,
  chunk 262144, coverage 32, workspace 512 MiB, budget 8 GiB). HWP is `none` or `ideal`.
  BUDGET `base` runs `379a688` without the keyword; otherwise it is `plan_cache_budget`
  in bytes. STRESS `true` adds `GC.gc(true)` and `CUDA.reclaim()` after every block. A
  two-detector warm-up runs first.
- `run_reuse.sh` runs 17 cases, alternating base and reuse runs: 128 detectors with and
  without ideal HWP and 2048 detectors without HWP. The reuse budgets are 8 MiB, 0 and
  one that overflows midway (200,000 bytes for 128 detectors, 3 MiB for 2048, with
  STRESS). It waits until no GPU process and no Julia process (the idle IJulia kernel
  aside) has been seen for 10 min before the first run and 2 min before the others. It
  samples them every 5 s and repeats a run that overlapped. None did.
- `reuse_compare.py OUT_JSON CASE_DIR` compares every run of a case with `base1`. It
  checks the statistics datasets bitwise and as max|x - x_ref| / max|x_ref|, and the
  map as max|m - m_ref| / max|m_ref| per Stokes (max over skies). It checks the cache
  counters against the retained count r: requests 9N, hits 8r, builds r + 9(N - r),
  transient builds 9(N - r).

```bash
O=$RES/review_plan_reuse_20261204
mkdir -p $O/scripts $O/inputs && cp $D/review_plan_reuse/* $O/scripts/
cp $RES/review_auto_plan_20261204/small_inputs/* $O/inputs/
cd $O && setsid nohup bash scripts/run_reuse.sh > logs_run_reuse.log 2>&1 < /dev/null &
for c in c128_none c128_ideal c2048_none; do $P -I scripts/reuse_compare.py compare_$c.json $c; done
```

Results:
- Maps, max|m - m_ref| / max|m_ref| over Stokes and skies:

| pair | 128, no HWP | 128, ideal HWP | 2048, no HWP |
|---|---|---|---|
| base against base (same code) | 1.3-3.7e-7 | - | 1.1-2.0e-7 |
| base against reuse | 1.3-4.2e-7 | 1.4-1.9e-7 | 1.1-2.1e-7 |
| reuse against reuse (with budget 0 and overflow) | 1.3-3.4e-7 | 1.1-1.9e-7 | 1.0-2.4e-7 |

  No pair is bit-identical (the known nondeterministic order of addition). Hits and
  weight sums are bitwise equal in all 17 runs. The Float64 statistics differ by at
  most 1.6e-15. All masks are equal (12,288 pixels).
- The cache counters match r in all 8 reuse runs. A plan is accounted at 3,304 bytes,
  as in Codex's runs. The overflowing budgets retained 60 and 952 plans.
- Time (wall seconds of the run after warm-up):

| case | base | reuse, 8 MiB | reuse, budget 0 |
|---|---|---|---|
| 2048, no HWP | 81.96 / 81.85 / 81.70 | 70.38 / 70.01 / 70.04 | 72.01 |
| 128, no HWP | 5.54 / 5.48 | 4.83 / 4.90 | 4.98 |
| 128, ideal HWP | 19.85 | 19.38 | - |

  Most of the 2048-detector gain comes from the lighter environment check (budget 0
  already gives 72.0 s); retaining the plans gives the last 2 s.

### `review_ringd_f64/`: review of the Float64 ringD recurrence with Float32 storage, commit `b7c7091` (2026-12-08)

The integration branch `multidetector-gpu-20261204` at `b7c7091` (base `78a5fd7`)
evaluates the GPU ringD angle, cosine, seed and recurrence in Float64 for both
precisions and converts only when it stores into the `ComplexF32` or `ComplexF64`
buffer. No code errors. New P3, on the explanation only: Codex's note and
`docs/ringd_precision.md` attribute the polar error to rounding the cosine to Float32.
At θ = 0 and π the cosine is exact in Float32, yet the old Float32 recurrence was
3.1e-3 off at l = 1024. Float64 is 4.5e-12 off there, a ratio close to that of the two
machine epsilons. The Float32 recurrence arithmetic itself contributes as much as the
cosine, and the fix covers both.

Results in `$RES/review_ringd_f64_20261208` (`O` below). `src_old` and `src_new` are
clones of `/home/penzias/scanvolver_publish_20261204` at `78a5fd7` and `b7c7091`, with
one Manifest (CUDA.jl 6.5.1). Every GPU run used GPU 1.

- `ringd_probe.jl LABEL OUTDIR`, run with `--project=src_old` and `--project=src_new`:
  nside 512, lmax 1024, Mmax 60 (κ 16 + bnmax 44), 24 angles (θ = 0, π and 22 ring
  colatitudes from `ring_geometry`, both caps, the cap edges and the equator). Per
  angle and precision: CRC32c of the whole buffer; the Float32 bits against
  `Float32.(Float64)` over the whole buffer; max |d32 - d64| and where; values at
  sampled (l, m, M); fill + kernel time (CUDA events, median of 3).
- `explicit_reference.jl OUTDIR` (CPU, `-t 16`) evaluates Wigner's explicit sum in
  BigFloat (3328 bits) at the sampled points, about 2,500 per angle. It shares nothing
  with the recurrence, the seeds or the scaling. It finds the storage convention (row m,
  column M) and compares old and new, both precisions.
- `run_review.sh` runs the two probes, `Pkg.test()` of `b7c7091`, `b7c7091`'s
  `test/test_ringd_precision.jl` against `78a5fd7` (negative control) and the
  reference. It waits until no GPU process and no Julia process (IJulia aside) has
  been seen for 60 s and logs any other process every 5 s.
- `recompute_maps.py BASE OUT_JSON` recomputes Codex's five-ring comparison (rings 1,
  256, 1024, 1792, 2047; 21 skies; IQU) from Codex's saved maps, opened read-only.
- `map_rerun.jl NAME OUTROOT INPUTS WARM_INPUTS` reruns Codex's Float32 five-ring case
  on `b7c7091` with the configuration, plan options and warm-up of Codex's
  `map_case.jl`, on physical copies of the inputs. `run_maps.sh` instantiates
  `b7c7091`'s validation environment and runs it twice (`rerun_a`, `rerun_b`).
  `compare_reruns.py CODEX_BASE MY_MAPS OUT_JSON` compares the reruns with each other
  and with Codex's runs.

```bash
O=$RES/review_ringd_f64_20261208
B=/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/ringd_mixed_precision_20261206
mkdir -p $O/scripts $O/out $O/logs && cp $D/review_ringd_f64/* $O/scripts/ && cd $O
for v in old:78a5fd7 new:b7c7091; do
  git clone -q /home/penzias/scanvolver_publish_20261204 src_${v%%:*}
  git -C src_${v%%:*} checkout -q ${v##*:}
done
julia --project=src_new -e 'using Pkg; Pkg.instantiate()'
cp src_new/Manifest.toml src_old/ && julia --project=src_old -e 'using Pkg; Pkg.instantiate()'
setsid nohup bash scripts/run_review.sh > logs_run.log 2>&1 < /dev/null &
$P -I scripts/recompute_maps.py $B out/map_recompute.json
mkdir -p map_inputs map_warm_inputs && cp -L $B/inputs/* map_inputs/
cp -L /home/penzias/scanvolver_gpu_geometry_results_20261201/harmonics_only/{sky,beam}_alm.h5 map_warm_inputs/
setsid nohup bash scripts/run_maps.sh > logs_maps.log 2>&1 < /dev/null &
$P -I scripts/compare_reruns.py $B $O/maps out/rerun_compare.json
```

Results:
- Float64: the whole-buffer CRC32c of old and new are equal at all 24 angles.
- New Float32 equals `Float32.(Float64)` bit for bit over the whole buffer
  (2049 x 121 x 1025 entries) at all 24 angles. Imaginary parts are all zero.
- Whole buffer, max |d32 - d64|: old 8.36e-3 (rings 1 and 2047, l = 1024), falling to
  1.2e-6 at the equator; new 2.98e-8 (4.5e-12 at θ = 0 and π, where d64 itself is off).
- Against the explicit sum: old Float32 7.24e-3 (ring 2047, l = 1024), new Float32
  2.98e-8, Float64 1.41e-11 (old and new bitwise equal).
- ringD fill + kernel per ring: Float32 21.0 ms to 28.4 ms, Float64 31 ms in both.
- `Pkg.test()` passed: 5,586 assertions by summing the top-level summaries (5,541 on
  2026-12-04 plus the 45 new ones). Negative control: 31 pass, 14 fail, as in Codex's run.
- Maps, rms(a - b) / rms(Float64) per ring, sky and Stokes (315 rows): Codex's numbers
  are reproduced (worst against Float64: old Float32 1.098e-3, diagnostic `62cdcf7`
  6.008e-5, integrated 6.389e-5; integrated against diagnostic 1.964e-5). The two
  reruns differ by up to 8.8e-6 (median 6.5e-7) and from Codex's integrated run by
  1.5-1.6e-5. So integrated against diagnostic, whose sources compute the same ringD,
  is run-to-run variation. Against Float64 the reruns give 6.3-6.6e-5 at the same row
  as Codex's runs (ring 2047, sky 10, U), a reproducible Float32 error outside ringD.
- Hits and weight sums equal in all runs; the input copies' sha256 were unchanged
  after the reruns. No GPU run overlapped another process.
