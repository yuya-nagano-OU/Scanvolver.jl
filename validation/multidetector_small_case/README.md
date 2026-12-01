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
