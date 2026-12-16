# Matched pairs: two-GPU merge, resume and practical-size cost (2026-12-10)

Status: measured on the GPU machine with the pinned environment (Julia 1.12.6,
CUDA.jl 6.5.1, Falcons 1.1.0 at `0908778`, RTX A6000). The test script and
this text were written by one Claude CLI session. A separate Claude session
reviewed them on 2026-12-16: the numbers match the stored results, and the
test passed again (372/372) on a fresh clone. That is a second session of the
same model, not a review by a different model or person. Numerical source is
`a215b37` (unchanged on this branch).

## 1. Two GPUs, merge and resume against one GPU

Script: `validation/gpu_pointing_geometry/test_detector_pair_parallel.jl OUT`
(devices 0 and 1). Small geometry (nside2, lmax6, band_rings 2) so that every
case has several pixel blocks.

| Case | Pair | HWP | Precision | Base trajectories (weight, beam) | Beam groups | Two GPUs vs one | Resume, two GPUs | Resume, one GPU |
|---|---|---|---|---|---|---|---|---|
| 1 | qpair | ideal | Float64 | A (1, beam 1), B (2, beam 1) | one shared | 1.5e-15 | 1.6e-15 | 1.3e-15 |
| 2 | upair | Mueller | Float64 | A (1, 1), B (2.5, 1), C (0.5, 2) | mixed | 1.4e-15 | 1.6e-15 | 1.7e-15 |
| 3 | qpair | none | Float32 | A (1, 1), B (2.5, 1), C (0.5, 2) | mixed | 5.3e-8 | 8.3e-8 | 4.6e-8 |
| 4 | upair | ideal | Float32 | A (1, 1), B (2.5, 1) | ungrouped | 6.0e-8 | 6.0e-8 | 8.1e-8 |

Each value is the largest relative difference over all floating datasets
compared with the uninterrupted single-GPU run. Every case has four pixel
blocks, split 2 + 2 between the two GPUs. Integer datasets and attributes were
identical in all comparisons. In case 1 the two-GPU map agrees with the
independent CPU four-analyzer reference to 1.1e-14. The run passed 372 of 372
checks in 816 s (output `r2_perf/pair_parallel_test_v2`).

The first run of this script (`r2_perf/pair_parallel_test`) failed 4 of 372
checks. The cause was a bug in the test itself: it compared maps containing NaN
(unobserved pixels) with `==`. The check now uses `isequal` (line 162). The other 368 checks of that run passed.

For every case the script compares the single-GPU run with:

1. the two-GPU run merged by `merge_pointing_hdf5`;
2. a single-GPU run interrupted after one block (`band_limit=1`) and resumed;
3. a two-GPU run interrupted after two blocks and resumed;
4. a rerun of the completed two-GPU output (all blocks reported as resumed,
   datasets unchanged).

Integer data (`hits`, `weight_sum`, `pixel_blocks`, block and prepass
bookkeeping) must be identical. Floating data (`map`, `weighted_rhs`, `h2`,
`h4`, detector psi sums, `inverse_condition`) must agree to 1e-12 (Float64) or
1e-5 (Float32) relative. The pair attributes (`detector_pair`,
`analyzers_per_trajectory`, `detector_diagnostics_scope`,
`pair_operator_convention`, `detector_weights`, `detectors`, `precision`,
`statistics_precision`, `hwp_response`, `run_fingerprint`) must match. An
I-only sky must give zero Q/U. Case 1 is also compared with the independent
CPU four-analyzer reference.

## 2. Practical-size cost

Conditions are the same as the 2026-12-06 single-detector ringD measurement, so
pair mode is the only change: nside512, lmax1024, bnmax30, kappa16,
beta_order16, one year at 5 Hz (157,680,000 base samples), 21 skies, one
common ideal 46 rpm HWP, one base trajectory, and the five complete rings 1,
256, 1024, 1792 and 2047 (4104 pixels, 195,084 selected hits). The synthetic
m<=30 beam is used. Each case ran in its own process on GPU 0 after a warmup,
with GPU 1 idle and no other GPU work. Wall time is the pipeline call; GPU
memory is the peak of `nvidia-smi` samples every 0.5 s for our process tree.

Fixed plan: l_tile 4, sky batch 2, chunk 262144, coverage block 128,
workspace 128 MiB, GPU budget 32 GiB, whole-ring blocks.

| Mode | Precision | Fixed plan wall, median (min-max) [s] | n | s per 10^6 hits | GPU peak [GiB] | Host RSS peak [GiB] | Automatic plan |
|---|---|---|---|---|---|---|---|
| qpair | Float32 | 60.01 (59.59-61.65) | 3 | 308 | 15.67 | 3.43 | 84.38 s, l_tile 64, sky batch 8, same blocks, 22.4 GiB |
| qpair | Float64 | 115.87 (114.90-116.85) | 2 | 594 | 30.58 | 4.69 | 229.34 s, l_tile 64, sky batch 4, rings split (not comparable) |
| none (one detector) | Float32 | 60.09 (59.46-61.08) | 4 | 308 | 15.67 | 3.42 | 84.74 s, l_tile 64, sky batch 8, same blocks, 22.4 GiB |
| none (one detector) | Float64 | 115.30 (114.51-116.10) | 2 | 591 | 30.61 | 4.75 | 229.27 s, l_tile 64, sky batch 4, rings split (not comparable) |
| 2026-12-06, one detector | Float32 / mixed32 / Float64 | 60.55 / 60.78 / 116.16 | 1 each | | 15.67 / 15.61 / 30.51 | | |

The single-detector Float32 row includes the first attempt (one fixed run; the
first script version then stopped at an output-attribute check that does not
apply to single-detector files) and the three fixed runs of the rerun. Float64
was planned with two fixed repeats. Each case ends with one automatic-plan run.
For Float64 the post-run check of that automatic run failed: the automatic plan
split the rings, so the fixed block indices pointed at other pixels. All fixed
runs passed every check. Data: `r2_perf/report_final/r2_timing.csv`,
`r2_summary.json`, `r2_timing.png`, `r2_f32_vs_f64_rings.png`.

- **Pairs cost the same as one detector.** With an ideal HWP both modes apply the
  beam three times per l-tile, and the pair shares one trajectory. The
  measurements agree with the 2026-12-06 single-detector values (60.78 s
  Float32 with Float64 ringD, 116.16 s Float64) to within 1-2 %.
- **Float64 costs about 1.9 times Float32 and twice the GPU memory** (30.6 GiB
  sampled against a planner estimate of 31.1 GiB; budget 32 GiB).
- **Repeat runs are not bitwise identical.** For qpair the relative RMS
  between repeats is 1.6e-16 in Float64 and 9.5e-8 in Float32, from the GPU
  accumulation order. Hits are identical. The qpair Float32 run-to-run scatter
  is about a fifth of the qpair Float32-to-Float64 difference below.
- **Float32 versus Float64 on these rings.** For qpair the relative RMS per
  Stokes is (4-9)e-7 (up to 2.2e-6 on the polar rings) for I, Q and U alike.
  For one detector Q/U is (5-66)e-6, because intensity-sized rounding enters
  polarization. The matched pair removes intensity before polarization is
  formed.
- **Regression.** The single-detector Float64 maps reproduce the 2026-12-06
  reference64 maps (commit `963af53`) to 2.2e-15 relative RMS, with identical
  hits and weights. The single-detector Float32 maps differ from the 2026-12-06
  mixed32 maps (commit `62cdcf7`, Float64 ringD) by 1.4e-6. This equals the
  run-to-run scatter of the current Float32 runs (1.29e-6 to 1.44e-6 between
  the first attempt and the three reruns). The Float32 repeat scatter is
  larger for one detector than for qpair (9.5e-8), for the same reason as the
  Float32 versus Float64 difference below.

## 3. Planner recommendations

For nside512/lmax1024, 21 skies, ideal HWP, Float32 or Float64, on a
48 GiB RTX A6000 with a 32 GiB budget:

| Setting | Recommendation | Evidence |
|---|---|---|
| `l_tile` | 4, set explicitly (or `max_l_tile=4`) | Float32, same blocks: fixed 60.0 s, automatic (l_tile 64, sky batch 8) 84.4 s. Float64: the automatic plan (l_tile 64, sky batch 4) lowered `max_pixels` to 1068 and split rings into 3560 blocks. Its five blocks covered other pixels (197,738 hits), at about twice the time per hit of the fixed plan |
| `sky_batch_size` | 2 (or `max_sky_batch_size=2`) | Same runs. Only the (4, 2) pair was compared with the automatic choice; the two parameters were not varied separately |
| pixel blocks | whole rings (`band_rings=1`, `max_pixels=2048`) at nside512 | 2047 blocks; the largest ring has 2048 pixels. Splitting rings adds blocks and therefore scan regenerations |
| `chunk_capacity`, `coverage_block`, `workspace_limit` | 262144, 128, 128 MiB | Used by every measurement here and on 2026-12-06 |
| GPU budget | 32 GiB per GPU (Float64 peak 30.6 GiB, Float32 15.7 GiB) | Sampled peaks above |
| `kappa`, `beta_order` | 16, 16 | At this geometry and the m<=30 beam, orders 20 and 24 differ from 16 by at most 2.3e-11 relative (2026-12-05 high-order control, selected pixels on the same five rings) |
| `bnmax` | the input beam truncation (30 here) | The stored beams are already truncated at m<=30; a measured beam is needed to set this value |
| precision | Float64. Float32 only where the BB study in `science_pair_bb_20261210.md` supports considering it and its error is accepted for the use (no adoption decision yet) | Float32 halves memory and time |

The automatic planner ranks candidates by a count of chunks, blocks, tiles and
batches, not by measured time. At this size its first choice was slower, so
explicit values are recommended until the cost model is calibrated against
these measurements. That calibration is a separate change; the planner source
was not modified here.
