# GPU pointing-to-map completion assessment

> **Status (2026-12-10):** historical record, kept as written. Any pending-review wording below is superseded; see [status.md](status.md) for the review outcome.

Recorded 2026-12-02. Branch `codex/gpu-on-the-fly-completion-20261201`, based on
`7677d82`; numerical measurements below use clean `75fbc2d` unless stated
otherwise. Implementation and execution: Codex, on **penzias2**. Independent
review: Claude, pending. No master push or merge was performed.

The finite G1-G8 engineering plan is complete. The new experimental package
extension supports streamed sky/beam banks, analytic exact/interpolated scans,
Ecliptic/Galactic coordinates, Float32 with Float64 statistics, ideal/Mueller/
Fourier HWP, checkpoints, bounded readers, and isolated multi-GPU workers with
verified merges. Per-detector moments are reused across l tiles; each distinct
beam is applied before summing operators, and the sum is reused across skies.

## What the measurements establish

For the selected one-year/5 Hz, nside512/lmax1024/21-sky condition, generating
pointing and relative angles on the GPU is feasible with bounded memory and
agrees with the current CPU Falcons plus existing RingScanBuffer path. CPU
pointing generation is removed from that path. End-to-end performance also
depends strongly on sky preparation and contraction: it cannot be inferred from
angle-transfer bytes alone.

The early version repeatedly prepared sky coefficients for every pixel block.
A 2 GiB packed CPU-sky cache reduced its timed pipeline from **83.479 s to
58.112 s** (whole benchmark wrappers 84.561 s to 59.255 s), for the same immutable
input bytes. Batch reads fell from 99 to 11, with 88 cache hits. GPU-resident sky
count stayed at two. The earlier source was `f232cb3`; both launches were clean
and archived. Map change was 4.76e-14 or less in max-over-max; statistical sums
can differ at the level of GPU atomic reduction rounding.

### Representative regions, not a complete production map

The existing source run is
`/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/runs/foreground_precision_nside512_20261026`.
Its inputs contain 157,680,000 chronological samples, 21 sky realizations, and
synthetic Gaussian beams. The converted inputs retain **one stored elliptical
beam, source index zero**, and all 21 skies at lmax1024. The source beam is
already truncated at m<=30; this comparison cannot measure omitted modes above
30 or certify a measured instrument beam.
The archived converted beam files predate the producer's metadata correction
and inherit an `Ecliptic` attribute from the source run; their coefficients
are detector-local. They were kept immutable for the before/after comparison.
The corrected producer labels future beam files `beam focal plane` and records
the source sky frame separately; changing this label does not rotate coefficients.

The scan uses 37.5-degree precession, 57.5-degree spin/boresight angle,
192.348-minute precession period, 0.3 rpm spin, one-second quaternion
interpolation, common simulation origin zero, 365 days at 5 Hz. Nine 64-pixel
regions at rings 32, 256, 512, 768, 1024, 1280, 1536, 1792 and 2016 contain
**576 pixels and 38,842 selected hits**. All 576 requested pixels pass the
normal-condition cut. The output contains only 9 of 49,184 planned blocks and
has **run_state=3 (partial)**. Default complete-map readers correctly reject it.

| Path / source | Timed case (s) | GPU peak (MiB) | Tree RSS (MiB) | Worst map difference vs new batch2 |
| --- | ---: | ---: | ---: | ---: |
| Current CPU Falcons + old convolution | 74.065 | 7246 | 5896 | 1.19e-12 |
| Old sorted cache + old convolution | 39.420 | 7246 | 5905 | 7.61e-08 |
| GPU before CPU sky cache (`f232cb3`) | 84.561 | 4622 | 3032 | 4.75e-14 |
| GPU with packed CPU sky cache (`75fbc2d`) | 59.255 | 4718 | 4864 | 0 |

Times above exclude a separate warmup but include the case's own setup, input
hashing and output. They are individual measurements, not distributions or a
full-mission extrapolation. GPU/RSS peaks are sampled only during the timed case.
The CPU-reference path streams all samples in bounded CPU chunks and retains
only ROI hits. The cached path reads the existing sorted scan; it does not pay
to regenerate those pointings. The current CPU and old cached generators have
small long-epoch floating differences, so these two baselines are distinguished.

The new path's coverage prepass processes 157,680,000 samples; sparse block
selection regenerates 52,465,504 samples for these nine regions. It uploads
6,558,188 bytes of block IDs and retains 39,420,000 bytes of coverage metadata.
It builds nine moment states, nine ringD matrices for the chosen rings, and
1,161 l-tile operators, then uploads 99 sky batches. The summed operator peak
payload is 585,676,800 bytes, raw moments 65,961,984 bytes, and one two-sky GPU
tensor 201,621,600 bytes. Payload estimates differ from sampled process memory.

At the optimized Float64/batch2 setting, CPU sky preparation was **3.050 s**,
sky upload **1.156 s**, GPU geometry host-stage time **0.307 s**, coverage
**0.981 s**, moments **0.570 s**, operators **2.949 s**, contraction **32.843 s**,
and setup **16.073 s**. These are host-stage intervals with synchronization at
specified boundaries; asynchronous GPU work can be charged to a later stage.
In particular, the tiny ringD enqueue interval is not a GPU-event timing.
The matching CPU reference spends **35.698 s** preparing pointings and
**36.349 s** in the existing convolution. The original historical whole-scan
CPU Euler timings are a different benchmark, not an additive term in this table.

### Beam-mode, approximation, precision and batch choices

The following differences use the optimized bnmax30, kappa16, beta_order16,
Float64/batch2 case as reference. Max-over-max is computed separately for each
sky and Stokes component, then maximized; RMS ratio is also per component.
All masks and hit counts must match. This provides engineering comparison
material; it sets no scientific tolerance.

| Setting | Timed case (s) | GPU peak (MiB) | Max-over-max | RMS ratio |
| --- | ---: | ---: | ---: | ---: |
| bnmax4 | 40.023 | 2702 | 0.00075 | 0.000344 |
| bnmax8 | 42.923 | 2670 | 9.72e-07 | 4.35e-07 |
| bnmax16 | 49.390 | 3406 | 3.76e-12 | 1.52e-12 |
| bnmax30 / batch2 | 59.255 | 4718 | 0 | 0 |
| bnmax30 / kappa24 / beta20 | 68.584 | 5614 | 1.02e-11 | 3.56e-12 |
| bnmax30 / Float32 | 31.938 | 2576 | 8.45e-05 | 4.35e-05 |
| bnmax30 / batch21 | 56.795 | 7758 | 8.9e-14 | 4.02e-14 |

`order24` changes kappa to 24 and beta_order to 20 at bnmax30. Its difference
tests convergence of the existing approximation against a higher-order setting,
not against an exact TOD oracle. bnmax tests are conditional on this particular
stored m<=30 Gaussian. Independent ducc0/real-space oracles at low lmax remain
covered by the package tests and the earlier T8 evidence. No universal bnmax
recommendation follows from one beam.

The earlier two-detector precision suite fixes the same Chebyshev beta_max when
comparing raw moments. It passed 16/16. Float32 moments differ from Float64 by
9.32e-7 (the existing Float32 reference was 9.79e-7); final-map max-over-max is
at most 2.69e-5, versus 5.75e-4 for the old all-Float32 statistics path in that
case. With Float64 statistics retained, per-pixel error normalized by component
map RMS has median about 1.3-1.7e-6, p99 <=2.38e-5 and maximum 1.014e-4.
Those are observed errors under the recorded condition cut, not acceptance limits.

### Full small maps with increasing detector count

This separate test uses nside32/lmax64, bnmax4, kappa8/beta_order8, two skies,
alternating distinct beams, rotated detector poses, unequal weights, and
staggered one-day intervals. It covers **all 12,288 pixels**, including
unobserved and ill-conditioned pixels. At 128 detectors it processes
11,059,200 samples. It does not represent 128 detectors observed for a year.

| Detectors | Samples | Complete-map time (s) | GPU peak (MiB) | Tree RSS (MiB) | Valid pixels |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 86,400 | 1.399 | 1044 | 2109 | 46 |
| 8 | 691,200 | 5.631 | 1044 | 2164 | 12005 |
| 32 | 2,764,800 | 20.207 | 1172 | 2233 | 12288 |
| 128 | 11,059,200 | 78.231 | 1172 | 2243 | 12288 |

The 128-detector output is compared over every map mask, detector hit count,
weight, h2/h4, inverse condition and raw RHS against an independent CPU-pointing
reference using the existing per-detector mean-moment/convolution path and a
real 3x3 normal solve. Every mask and hit agrees; normalized max map error is 6.6e-15, raw RHS error 5.49e-15, and h2/h4 absolute differences are at most 2.82e-15.
The reference's first-use compilation is not used as a performance baseline.
The earlier 128-detector fixed-single-band experiment remains historical and
is not substituted for this complete-map test.

## Verification and artifacts

All new artifacts are under
`/home/penzias/scanvolver_gpu_completion_results_20261201`.

| Check | Evidence |
| --- | --- |
| Sky-bank batches/linear combinations, batch 5/2/1 | 34/34, `sky_bank_r2/` |
| Interpolation and Galactic complete maps | 51/51, `modes_final/` and measured log |
| Optional extension API and both load orders | `extension_api/`, `extension_reverse.log`; T2 comparison passes |
| Package regression tests, including old HWP/real-space oracles and reader | `package_final.log`: passed |
| Checkpoint failure injection, mismatched resume rejection, fresh/resume comparison | 29/29, `checkpoint_r2/` |
| Reader without Falcons; uncommitted data masking | 11/11, `reader.log` and package tests |
| Float32 same-basis moments and complete-map comparisons | 16/16, `precision_r3/` |
| Byte model and precision units | 10/10, `precision_plan.log`; partition model 12,632/12,632 |
| HWP raw sums, direct/GEMM, chunk boundaries | 93/93 on each CUDA major, `hwp_moments_r2/`, `cuda5_hwp_moments/` |
| Ideal/Mueller/Fourier complete maps and per-detector mode metadata | 57/57, `hwp_pipeline_final/` |
| Multiple processes/GPUs, complete merge and resume | 20/20, `parallel_final/` |
| Partial merge then completion, damaged layout, running shard | 9/9, `partial_merge_final/` |
| Beam streaming/cache, config isolation, live input mutation, custom scan | 22/22, `banks/` |
| Large sparse output metadata and bounded reader | 7/7, `large_metadata/` |
| ringD reuse across split blocks and sky batches | 6/6, `ringd_reuse/` |
| Packed CPU sky cache: exact pack, budget, eviction and maps | 13/13, `packed_sky_cache/` |
| Sky coordinate metadata and explicit Galactic fixture | 4/4, `coordinate_metadata/` |
| One-year start/middle/end landmark pointings | 6/6, `production_pointings_r3/` |
| CUDA 5.11.3 final public API and T2 complete-map comparison | `cuda5_api_final/`, comparison passes |

Landmarks cover 3,072 samples with zero pixel mismatches. Reconstructed GPU
rotations agree with **current Falcons CPU** within 1.97e-15 and psi phase
within 2.67e-15. The old LBS chronological cache differs by about 8.06e-11 in
direction and 8.05e-9 in psi phase over long epochs; bit-identical legacy
pointings are not claimed.

`representative_analysis.json` and `scaling_analysis.json` contain per-case
measurements and errors. `completion_audit.json` links the final checks to
their exact commits, hashes and logs. `*_measure.source.tar.gz` includes src,
ext, validation scripts, Project and Manifest, with hashes in measurement JSON.
The CUDA5 environment is also preserved in `cuda5_environment.source.tar.gz`;
its Project/Manifest hashes were checked unchanged before and after the final
CUDA5 run. The final measurement helper additionally archives the explicit
`--project=PATH` environment, including environments outside the checkout.
Numerical jobs were sequential, with clean source at launch. Initial failed
experiments remain in place: they are not presented as successful validations.
In particular the first legacy-cache attempt used a wrong path; `_r2` is the
corrected run. Early test-harness scope/namespace failures are superseded by
the explicit successful logs listed above.

## Reproduction and review entry

The checkout is `/home/penzias/scanvolver_gpu_geometry_20261201`. The validation
README documents all supported config fields and memory/checkpoint controls.
For a fresh run on Penzias, for example:

```sh
cd /home/penzias/scanvolver_gpu_geometry_20261201
/home/penzias/anaconda3/envs/lbs_subpix/bin/python -I \
  validation/gpu_pointing_geometry/run_completion_checks.py \
  --julia /home/penzias/.juliaup/bin/julia \
  --harmonics /home/penzias/scanvolver_gpu_geometry_results_20261201/harmonics_only \
  --production /home/penzias/scanvolver_gpu_completion_results_20261201/production_l1024 \
  --legacy-scan-cache /mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/runs/foreground_precision_nside512_20261026/inputs/scan_nside512_original.h5 \
  --references /home/penzias/scanvolver_multidet_small_case_results_20261201 \
  --cuda5-project /home/penzias/scanvolver_gpu_completion_results_20261201/cuda5_env \
  --scaling --output /home/penzias/scanvolver_gpu_completion_recheck_NEW
```

Use `--list` to inspect commands without running them. The output directory
must be new. GPU availability is asserted; a skipped GPU suite is not success.
The recipe is intentionally finite and sequential. Individual scripts can be
rerun separately for focused review; final measurements here used the job
list archived as `final_queue.py` plus the corrected cache path in `legacy_retry.py`.

Reviewer entry points:

1. `ext/gpu_pointing/falcons_adapter.jl` and `gpu_geometry.jl`: GPU anchor
   evaluation, frame convention, singularities, lifetimes and sample indexing.
2. `gpu_moments.jl` and `on_the_fly.jl`: raw HWP sums, Float64 statistics,
   `sum w*E_d`, no second multiplication by N, reuse across l tiles/skies.
3. `sky_bank.jl`, `beam_bank.jl`, `pixel_blocks.jl`: bounded reads/caches,
   memory preflight, input-frame validation and file-stamp checks.
4. `checkpoint.jl`, `parallel.jl`, `src/pipeline/pointing_hdf5.jl`: block commit
   ordering, fingerprints, partial masking, isolated workers and strict merge.
5. Compare the independent `reference_buffer.jl`, saved-statistic reconstruction,
   negative tests and measurement snapshots, not just test pass counts.

| Feature | Main commit |
| --- | --- |
| Finite plan | `c760e17` |
| G1 sky batches | `3ec6f8d` |
| G2 analytic interpolation/Galactic | `4dbe8a4` |
| G3 package extension | `455e458` |
| G4 checkpoint/resume | `3b7ce4f` |
| G5 compute precision/statistics | `51e4b2b` |
| G6 HWP and CUDA5 bridge | `a955100` |
| G7 multiprocess GPU workers/merge | `a0d6374` |
| G8 beam streaming, ringD reuse and representative tools | `f232cb3` |
| Measured CPU sky-pack cache and coordinate metadata guards | `75fbc2d` |

The original Claude worktree and its uncommitted changes were preserved and
checked against the pre-existing SHA256 list. No branch was pushed or merged.
The completion status covers this finite implementation/validation plan.
Remaining decisions are **independent review**, upstream Falcons public API
adoption, instrument-specific beam/mode selection, scientific Float32 and HWP
error budgets, and authorization/scope of an eventual full production run.
Noise generation and time-variable weighting remain later work as specified
in the shared research goal.
