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

## T5: moments accumulated over time chunks

`t5_chunks.jl` splits each detector's time stream into 6 equal, 60 equal and 17
uneven chunks (the uneven split starts with chunks of 1 and 2 samples), builds the
existing hit-averaged moments `H_c` of every chunk and ring, and accumulates
`S = sum_c N_c H_c` and the mapmaking statistics (`N`, `sum e^{2i psi}`,
`sum e^{4i psi}`) in the compute precision. The error is absolute in hit-averaged
units, `max |S - S_ref| / N_p` over pixels and moment entries (every entry of a
hit-averaged moment has modulus <= 1).

```sh
julia --project=<this worktree> $D/t5_chunks.jl $D/config.toml $RES/inputs $RES/t5_r2 0
```

Results (2026-12-01, kappa 8, beta_order 8, GEMM moments), worst over rings:

| quantity | detector A | detector B |
|---|---|---|
| Float64 splits vs Float64 unsplit | <= 6.2e-14 | <= 1.2e-13 |
| psi sums (Float64), hits | 2.5e-15, exact | 2.1e-15, exact |
| fault, one chunk dropped (must fail) | 1.0 | 0.64 to 1.0 |
| Float32 unsplit vs Float64 truth | 3.2e-5 | 5.1e-5 |
| Float32 splits vs Float64 truth | 9.6e-6 | 7.4e-6 to 2.1e-5 |
| Float32 splits vs Float32 unsplit (reported) | 3.1e-5 to 3.5e-5 | 5.1e-5 to 6.4e-5 |

Chunking is exact to rounding in Float64, and in Float32 the chunked sums are
closer to the truth than the existing single-pass moments (shorter sums). The
first run (`$RES/t5`, `logs/t5.log`, exit 1) judged Float32 splits against the
Float32 unsplit moments with a fixed 1e-5, the T1 draft value; it failed only
because that reference itself is 3e-5 to 5e-5 off. The rule is now that Float32
splits are no further from the Float64 truth than the Float32 unsplit moments
(`t5_float32_max_ratio_to_unsplit = 1.0`); the rerun is `$RES/t5_r2`.
