# Development, review and validation status

Last updated 2026-12-16. This page is the current index. The dated documents
listed below are preserved historical records; where they say that a change
"awaits review" (レビュー待ち), the table gives the later outcome.

Commit IDs are those in this branch's history, which includes the former
`multidetector-gpu-20261204` branch. Several documents quote the IDs of the original
local branches; `docs/` does not rewrite them.

## Implementation and review

| Topic | Record | Commits here | Review outcome |
|---|---|---|---|
| Small-case on-the-fly pipeline (T3-T8) | [gpu_on_the_fly_assessment_20261201.md](gpu_on_the_fly_assessment_20261201.md) | up to `e046735` | Covered by the independent review of the completed on-the-fly path (G1-G8) |
| On-the-fly completion G1-G8 | [gpu_completion_plan_20261201.md](gpu_completion_plan_20261201.md), [gpu_completion_assessment_20261201.md](gpu_completion_assessment_20261201.md) | `5d3e0ea`..`06eb7ad` | Reviewed; the P2 findings were addressed in the next row |
| P2-1..6 fixes | [gpu_p2_assessment_20261202.md](gpu_p2_assessment_20261202.md) | `c02ae75`..`fc472a7` | Re-reviewed: no errors, all P2 resolved |
| Crash/resume metadata fix | [gpu_p3_crash_checks_20261202.md](gpu_p3_crash_checks_20261202.md) | `5f454fa`..`0ca9415` | Reviewed: fix correct; its follow-up P2 (large HDF5 interruption) is the preallocation row |
| Float32 shared-beam group sums | [gpu_float32_detector_groups_20261202.md](gpu_float32_detector_groups_20261202.md), [group_moment_precision_20261203.md](group_moment_precision_20261203.md) | `f4a9e0a`, `dc3c417`, `d2a326d` | Float64 group accumulation reviewed: correct, P3 resolved |
| Monopole diagnosis and input repair | [monopole_input_repair_20261203.md](monopole_input_repair_20261203.md) | `67af30c`..`3eaeec6` | Diagnosis confirmed; the original P2 was withdrawn |
| Checkpoint preallocation | [checkpoint_early_allocation_20261203.md](checkpoint_early_allocation_20261203.md) | `140ae8e`..`390d981` | Re-reviewed: P2 resolved. Remaining P3 is a documented property: initial disk use scales with shards x detectors |
| Saved block layout on resume | [resume_saved_plan_20261203.md](resume_saved_plan_20261203.md) | `cd9c4ec`..`983b5f8` | Reviewed: P3 resolved, no new finding |
| Automatic parameter planning | [automatic_pointing_parameters_20261203.md](automatic_pointing_parameters_20261203.md) | `4e99aaa`, `e94d6fc` | Reviewed: no errors |
| DevicePlan reuse | [device_plan_reuse_20261204.md](device_plan_reuse_20261204.md) | `d1e6389`, `3cbac75` | Reviewed 2026-12-08: no errors |
| Output disk-space preflight | [disk_space_preflight_codex_review_20261204.md](disk_space_preflight_codex_review_20261204.md) | `f484d95`..`2e1e43c` | Review complete (851 checks) |
| GPU validation tests restored | `validation/gpu_pointing_geometry/README.md` | `2b25f5b`..`78a5fd7` | Re-reviewed: findings resolved, no new finding |
| ringD Float64 recurrence, Float32 storage | [ringd_precision.md](ringd_precision.md) | `8a4e8b8` (seed), `b7c7091` | Reviewed 2026-12-08: no code error; the single P3 (explanation) is corrected in that page |
| Matched Q/U detector pairs | [detector_pairs.md](src/man/detector_pairs.md), [hdf5_output.md](src/man/hdf5_output.md#matched-q-or-u-pairs-from-one-beam) | `d47e6c0`..`a215b37` | Reviewed and re-reviewed 2026-12-10: one P2 and two P3 resolved, no open finding |
| Pair two-GPU merge/resume test, practical-size cost | [detector_pair_parallel_performance_20261210.md](detector_pair_parallel_performance_20261210.md) | this branch (validation and documentation only) | Reviewed 2026-12-16 by a separate Claude session: numbers match the stored results; the test passes again (372/372) on a fresh clone |
| Pair full-sky BB, Float32 versus Float64 | [science_pair_bb_20261210.md](science_pair_bb_20261210.md) | this branch (documentation and scripts only) | Reviewed 2026-12-16 by a separate Claude session: tables recomputed from the stored maps; two P2 (scope of the result, wording of the judgment) corrected on this branch |

Reviews were performed by a second agent (Claude or Codex) on the GPU machine with the
pinned environment below. They are engineering reviews, not scientific
acceptance.

## Environment used for the recorded checks

Julia 1.12.6, CUDA.jl 6.5.1, Falcons 1.1.0 at URL revision
`09087784b3f7aff2085b6e8d221d1c4f53e2ef82`, two RTX A6000 GPUs (driver
535.309.01). New checks were not repeated with CUDA.jl 5; the compatibility
bounds in `Project.toml` are unchanged.

## Scientific accuracy status

- **Float64 engineering accuracy.** Representative complete rings at nside512,
  lmax1024, one year at 5 Hz, one detector, 21 skies and an ideal 46 rpm HWP
  agree with an independent TOD reference (litebird_sim/ducc0) to 5.2e-11
  (max difference over reference maximum).
- **Single-detector full-sky Float32 versus Float64** (nside128, lmax256, one
  year at 5 Hz, ideal HWP, I+E+B inputs) was measured. It is retained as a
  single-detector measurement only; an earlier general recommendation to use
  Float64 whenever foregrounds are included was **withdrawn**, because the
  configuration did not separate intensity-to-polarization leakage, HWP
  effects or pair cancellation.
- **Matched-pair full-sky BB / delta-r** (on-the-fly path, nside128,
  lmax256, one year at 5 Hz, synthetic beam shared by both analyzers of a
  pair, no noise; [record](science_pair_bb_20261210.md), reviewed
  2026-12-16). With matched pairs and an ideal HWP, Float32 minus Float64
  stays below delta r = 1e-8 for CMB-dominated skies. For 402 GHz
  foreground-dominated maps it is 2-3e-8 (error auto) and -2.4e-7 (signed,
  known-foreground subtraction). Single-detector mode and runs without a HWP
  are worse. This supports considering Float32 for pair + HWP,
  CMB-dominated maps. No adoption decision has been made, because no accuracy
  threshold has been agreed. Float64 is the safer choice for
  foreground-dominated maps at the 1e-8 level and for single-detector mode.
  The results do not cover beam mismatch within a pair or the scan-buffer
  pair path. The Float32 error contains a coherent gain of 5e-8 to 2e-7 whose
  source has not been identified.
- **Not evaluated:** measured instrument beams (the stored beams are synthetic
  elliptical Gaussians truncated at m<=30), detector-specific HWP responses,
  noise, many-detector focal planes, beam mismatch within a pair, and
  multi-frequency component separation.
