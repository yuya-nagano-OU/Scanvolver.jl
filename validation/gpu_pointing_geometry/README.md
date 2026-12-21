# Experimental GPU pointing-to-map path

`using Scanvolver, Falcons` activates `ScanvolverFalconsExt`. It generates
pointings and relative Euler angles in bounded GPU chunks, builds raw scan
moments, applies each detector's own beam, sums weighted operators, and streams
combined IQU maps to HDF5. No chronological or ring-sorted pointing file is an
input. The path and its later fixes (P2/P3, preallocation, resume layout,
automatic planning, DevicePlan reuse, disk preflight, ringD precision and
matched detector pairs) have been independently reviewed; the review outcome
of each change is in [`docs/status.md`](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/814c3a9/docs/status.md). Scientific acceptance
remains separate.

The development records cited in this README were removed from `docs/` after
commit `814c3a9`; the links point to that commit.

## Environment and first run

The validation project pins CUDA.jl **6.5.1** and Falcons **1.1.0**, URL revision
`09087784b3f7aff2085b6e8d221d1c4f53e2ef82`. CUDA.jl **5.11.3** was also tested
in a separate environment with the same Falcons revision and Scanvolver checkout;
that environment is not part of this repository.
The private Falcons bridge deliberately rejects unverified revisions/versions;
the upstream public device-plan API remains a separate proposal. Do not replace
the URL pin with General's older Falcons release for this experiment.

No Manifest is committed: `Pkg.instantiate()` resolves the project from its
`Project.toml` (`[sources]` and `[compat]`). The [quickstart](#quickstart-from-a-fresh-checkout)
below gives runnable commands. Recorded runs used Julia 1.12.6 on two RTX A6000
GPUs with driver 535.309.01.

```julia
using Scanvolver, Falcons, TOML
cfg = TOML.parsefile("validation/multidetector_small_case/config.toml")
summary = convolve_pointing_to_hdf5(cfg, harmonic_input_dir, new_output_dir;
    band_rings=16, coverage_block=32, sky_batch_size=2,
    sky_cache_budget=2<<30, beam_cache_budget=256<<20)
result = read_pointing_hdf5(joinpath(new_output_dir, "maps.h5");
    pixels=1:1024, skies=1:2)
```

`harmonic_input_dir` contains `sky_alm.h5` / `alm_teb` with Julia axes
`(nalm, 3, nsky)` and `beam_alm.h5` / `blm_teb` with `(nalm, 3, nbeam)`.
The T/E/B rows use full triangular healpy packing with
`nalm=(lmax+1)*(lmax+2)/2`. h5py sees the axes in reverse order. Inputs are finite
complex coefficients. Sky-file coordinate metadata, when present, must agree
with the configured sky frame. Beam coefficients are in the local optical
frame (+z boresight, +x polarization reference); sky frame metadata does not
rotate the beams. `../multidetector_small_case/README.md` describes the
two-detector/two-sky case and how to generate its harmonic inputs.

## Quickstart from a fresh checkout

Run from the repository root. Requirements:

- Julia 1.12 as `julia`, with network access for the first instantiate
  (Falcons is fetched from its URL pin).
- Python 3.11 or newer as `python3`, with numpy, h5py, healpy and litebird_sim,
  only to generate the harmonic inputs (recorded inputs used litebird_sim 0.18.0).
- One functional CUDA GPU (device 0) for step 4 only. Steps 1 to 3 need no GPU.

`W` must be a directory that does not exist yet. The scripts refuse to
overwrite their outputs, so give every rerun new paths. Tests read the
generated inputs and never modify them.

```sh
V=validation/gpu_pointing_geometry
S=validation/multidetector_small_case
W=/path/to/new/validation_work   # must not exist yet

# 1. Resolve and precompile the pinned project.
julia --project=$V -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

# 2. Generate the two-sky and two-beam harmonic inputs (fixed seeds in config.toml).
python3 -I $S/generate_harmonics.py $S/config.toml $W/inputs

# 3. Checks without GPU work.
julia --project=$V $V/test_hwp_config.jl $S/config.toml
julia --project=$V $V/test_large_metadata.jl $W/large_metadata
julia --project=$V $V/test_checkpoint_allocation.jl $W/checkpoint_allocation
julia --project=$V $V/test_coordinate_metadata.jl $W/inputs $W/coordinate_metadata

# 4. On GPU 0: the pinned environment and reverse load order (requires a
#    functional CUDA device), then end to end through the public entry with
#    plan cache and resume, for no HWP, an ideal HWP and a Fourier HWP response.
julia --project=$V $V/test_extension_reverse.jl
julia --project=$V $V/test_plan_cache_pipeline.jl $S/config.toml $W/inputs $W/plan_cache_pipeline
```

Each `julia` command exits with a nonzero status when a test fails or errors;
check every status (for example run the block under `set -e`), not only the
printed `Test Summary`. The largest output is the early-allocated checkpoint of
`test_large_metadata.jl`, about 76 MB. More scripts and their arguments are
listed under [Validation scripts](#validation-scripts).

## Configured behavior

The complete example config is `../multidetector_small_case/config.toml`.
The convolution entry reads these sections:

| Section | Fields |
| --- | --- |
| `harmonics` | `nside`, `lmax`, `bnmax`, `coordinates` |
| `scan` | `mode="exact"` or `"interpolated"`, `sampling_rate_hz`, `output_coordinates`, `hwp`, named `preset` or the custom fields below |
| `convolution` | `kappa`, `beta_order`, `precision="Float64"` or `"Float32"`, `rcond` |
| each `detector` | `name`, `focal_theta_deg`, `focal_phi_deg`, `orientation_deg`, `pol_angle_rad=0`, `start_time_s`, `duration_s`, positive `weight`, optional 1-based `beam_index` |

Custom analytic scans specify all four of `precession_angle_deg`,
`precession_period_min`, `spin_rpm`, `spin_angle_deg`. Interpolated scans also
specify `delta_time_s`; each anchor pair is evaluated on the GPU using the
pinned Falcons interpolation grid and normalization.
`scan.start_time_simulation_s` is **required for interpolated scans or HWP** and
fixes one common phase origin for every detector. Missing or non-finite values
are rejected. Ecliptic and Galactic are supported;
skies must already be expressed in the selected frame.

Detector poses and weights are constant. Polarization orientation is in the
detector quaternion, hence a separate nonzero `pol_angle_rad` is rejected.
External measured attitude series and time-varying weights are outside this
high-level analytic pipeline. The lower-level geometry bridge has an anchor
fallback; it does not eliminate transfer of externally supplied attitude data.

### HWP

`scan.hwp` selects `"none"`, `"ideal"`, `"mueller"`, or `"fourier"`.
An enabled `[hwp]` supplies `angular_speed_radpsec`, optional
`start_angle_rad=0`, and `lowell_hwp="shifted"` by default. `mueller` supplies
a four-by-four `mueller` array of rows. `fourier` supplies `mueller_0f` and
optional `mueller_2f` / `mueller_4f`, each with four-by-four `amplitude` and
`phase` arrays. Phases are radians. Response preparation follows the existing
`prepare_hwp_blm` convention and narrow-beam shifted approximation.

The mechanical angle is **in each detector's beam focal plane**:
`eta_d = start_angle_rad + detector.hwp_angle_offset_rad + omega*(t-origin)`.
Supply any instrument-to-detector frame offset explicitly. No automatic
orientation subtraction is invented. The nominal demodulation angle is
`chi=psi+2eta`; raw HWP moments carry the 0f/2f/4f modes separately. Tests cover
ideal, fixed Mueller, and Fourier responses, including interpolated Galactic
pointings and unequal detectors. This verifies implementation consistency,
not a scientific approval of an instrument HWP approximation.

## Automatic execution parameters

`plan_pointing_convolution` chooses a memory-bounded combination of l tiles,
pixel blocks, sky batches, time chunks and ring bands for this path:

```julia
plan = plan_pointing_convolution(cfg, harmonic_input_dir;
    device=0, device_budget_bytes=24<<30)
plan.options
plan.metadata
summary = convolve_pointing_to_hdf5(cfg, harmonic_input_dir, new_output_dir;
    plan.options...)
```

Use `devices=[0,1]` instead of `device=0` for one common plan across workers.
`max_l_tile`, `max_sky_batch_size`, `max_chunk_capacity` and `max_band_rings`
bound automatic candidates. Integer controls fix those candidates; precision,
kappa, beta order and the physical HWP response remain configured values.
The policy ranks feasible candidates by a documented work-count proxy. It uses
no timing measurements and does not promise the fastest setting.

The returned keywords carry a fixed layout and input/config/source fingerprint.
Execution checks that plan against current memory before opening the checkpoint
for writing. Use `resume_from=checkpoint_path` (or its directory) to recover all
saved execution settings and blocks instead of selecting them again. The same
worker setup is required for a parallel restart. See
[`automatic_pointing_parameters_20261203.md`](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/814c3a9/docs/automatic_pointing_parameters_20261203.md) for constraints and
maximum-width memory measurements through lmax1024/nside512/21 skies.

## Memory, reuse, and transfers

For a pixel block, one geometry pass generates all active HWP moments for a
detector, sharing pixel packing, phase/Chebyshev bases and HWP modulation factors.
For identical `beam_index` and the common configured HWP response, accumulate
`sum_d w_d S_d` before applying that beam across l tiles. Distinct beams are
applied separately, then their operators enter `sum_d w_d E_d`. Per-detector
hits and polarization statistics remain separate. **Do not multiply by N again**:
these are raw sums. The summed operator is reused for every sky batch, then one
Float64 normal system is solved per pixel.

Fused HWP mode states and grouped scratch/aggregate states increase live moment
storage. The planner counts these buffers and splits pixels when needed; the
workspace cap and direct fallback remain active. `moment_buffers` and
`footprint_payload_bytes` expose the chosen storage.

Pointing geometry remains Float64. GPU ringD angles, trigonometric functions,
seeds and recurrences also use Float64; a Float32 run stores ringD directly in
`ComplexF32`, without an additional Float64 ringD buffer. This avoids the
high-l polar errors that both the Float32 ring cosine and the Float32
recurrence arithmetic produced (see [`ringd_precision.md`](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/814c3a9/docs/ringd_precision.md)).
Float32 selects moment/operator/harmonic arithmetic while preserving Float64
psi/HWP demodulation and statistics.
Maps and raw RHS are stored as Float64/ComplexF64. Float32's scientific error
tolerance remains a user decision; see the measured comparisons in the report.

Important keyword defaults and controls:

| Keyword | Meaning |
| --- | --- |
| `device=0`, `devices=nothing` | Single device, or one subprocess per GPU for `devices=[0,1]` |
| `band_rings=4`, `max_pixels=typemax(Int)` | Block extent; the planner can split within a ring |
| `coverage_block=128`, `chunk_capacity=1<<18` | Sparse time-block granularity and bounded geometry chunk |
| `selection=:coverage` / `:full` | Conservative sparse regeneration or independent full regeneration |
| `sky_batch_size=8` | At most this many skies resident on the GPU |
| `sky_cache_budget=2<<30` | LRU of already packed CPU sky tensors; zero disables caching |
| `beam_cache_budget=256<<20` | LRU of prepared CPU beams; zero streams each needed beam |
| `plan_cache_budget=8<<20` | Accounted bytes of retained detector DevicePlans; zero disables retention |
| `metadata_budget=256<<20` | CPU coverage tables; excess stays on disk |
| `workspace_limit=512<<20` | GEMM temporary cap; bounded direct-moment fallback |
| `device_budget_bytes=0` | Automatic budget; an explicit budget is capped by available device memory |
| `l_tile=8`, `reclaim_per_band=true` | Harmonic tile and allocator reclamation policy |
| `detector_order` | Permutation, validated for reproducibility experiments |
| `group_beams=true` | Aggregate weighted raw moments for identical beams; false retains individual beam applications |
| `block_indices`, `band_limit` | Intentional partial runs over the global plan |
| `resume=false`, `progress_callback` | Checkpoint reuse and callback after a block commits |

CPU bank construction reads dataset metadata. Actual reads are bounded
hyperslabs. A packed sky/beam cache can temporarily coexist with one incoming
batch; its object-byte budget is not a process-RSS cap. CPU sky packing is
reused within the cache budget; **one sky batch is still uploaded for each
block**. ringD storage is reused for consecutive blocks/batches of the same
ring. No all-detector pointing/Euler arrays or full output sky bank are kept
resident. Output disk size still grows with sky count and map resolution.

One run-local, GPU-local DevicePlan cache reuses detector plans from the hit
prepass across pixel blocks. These are small pose/scan constants, not cached
sample pointings. Retained CuArray owners stay alive until the run ends, including
across GC and allocator reclamation; success and failure both close the cache.
The cache validates the pinned environment at initialization and checks the
active project and Project/Manifest file stamps on every borrow. Direct public
DevicePlan construction still performs the full validation each time.

`plan_cache_budget` is charged to the fixed payload estimate, including automatic
planning and restored layouts. Its accounting includes host plan size, logical
device array bytes and estimated wrapper overhead; physical CUDA allocations can
be larger and still need the separate allocator/library reserve. Plans that do
not fit are constructed transiently and closed after use. Each GPU worker owns
an independent cache. The summary's `plan_cache` records builds, hits and peak
accounted bytes. See [`device_plan_reuse_20261204.md`](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/814c3a9/docs/device_plan_reuse_20261204.md) for validation,
isolated before/after timings and the distinction between upload byte savings
and CPU preparation savings.

The per-detector time-block min/max-pixel table requires a GPU prepass and is
bound to the scan/grid/sample layout. Selected block IDs, the fixed pixel grid,
scan parameters/poses, harmonic batches, and results still cross the host/device
boundary. Per-sample phi/theta/psi and alpha/beta/gamma uploads are removed.
Total transfer cost is therefore not zero. Timings separate CPU sky packing,
sky upload, geometry, moments, operators, contraction, and solves. Some GPU
work is asynchronous: these host-stage timings are not independent GPU-event
profiling intervals. Use end-to-end time and separately sampled process memory.

## Checkpoint, read, and multiple GPUs

An independent full-scan prepass counts exact integer hits for every detector
and planned pixel block. Every block, including partial runs and worker shards,
must match those counts before maps/statistics are flushed and committed.
`prepass_expected_hits` has Julia axes `(block,detector)`; `prepass_completed`
and `block_hits_verified` record verification progress. Merge rechecks detector
hits and consistent independent prepasses. The reader rejects unverified
commits when verification records exist; legacy outputs return
`block_hits_verified=nothing`.
`run_state` codes are 0 running, 1 complete, 2 failed, 3 intentionally partial.
`resume=true` requires the same actual input SHA256, config, numerical sources,
library versions, and global block plan. Do not edit numerical source between
an interrupted run and resume. A failed uncommitted block is fully recomputed.

On resume, the exact pixel blocks and actual `l_tile` are read from the
checkpoint after verifying its provenance digest and stored layout. They are
checked against the current device memory budget before the checkpoint is
opened for writing. Changes in free GPU memory therefore do not silently
repartition an existing run. If the saved plan cannot fit, the error reports
its estimated byte requirement and the available budget; the file is unchanged.
`band_rings`, `max_pixels`, and requested `l_tile` choose a **new** run's layout;
resume gives the saved layout and tile precedence. Other compatibility checks
(inputs, config, coverage granularity, chunk capacity, source, versions, etc.)
still apply. The summary reports `block_plan_source="checkpoint"`, actual
`l_tile`, and the requested tile/pixel controls separately. See
[`resume_saved_plan_20261203.md`](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/814c3a9/docs/resume_saved_plan_20261203.md) for the budget-change regression.
The files are guarded against live input mutation, including cache hits.

`read_pointing_hdf5` does not need Falcons. It accepts contiguous pixel/sky
ranges and requires a complete run plus all block markers by default.
`require_complete=false` masks uncommitted maps as NaN and statistics as zero,
even if an interrupted write left stale finite values. Julia map axes are
`(pixel,stokes,sky)`; raw RHS axes are `(pixel,spin0_or_spin2,sky)`. Statistics
include per-detector hits and psi2/psi4 sums, weight sums, combined mean h2/h4,
inverse conditions and detector HWP mode records. They permit a fresh normal
matrix solve without regenerating pointings. Noise generation is a later task.
With HWP, the legacy-named `detector_psi2_sum` / `detector_psi4_sum` datasets
contain sums in the demodulation angle `chi=psi+2eta`; the file records that
convention explicitly.

With `devices=[0,1]`, separate Julia processes partition the same pixel plan and
write separate shards. A conservative common memory budget keeps layouts
identical. HDF5 files are never concurrently shared by writer processes.
`merge_pointing_hdf5(shard_dirs, new_output_dir; resume=false,
sky_batch_size=8, require_complete=true)` validates fingerprints, layouts,
provenance and non-overlapping block commits, then merges bounded hyperslabs.
Missing/duplicate/running/incompatible shards are rejected. Explicit partial
merge is supported with `require_complete=false`, followed by a complete merge
with `resume=true`. Callbacks are single-process only.

Every shard and the merged output pre-allocate the full dataset shape, so a
two-GPU run needs three full checkpoints. Before any directory or file is
created, or an existing checkpoint is opened for writing, the runners compare
the new bytes from the shared schema (`pointing_checkpoint_bytes`,
`pointing_disk_requirement`) with the free space at the nearest existing
ancestor of each output. The parallel parent sums all shards and the merge per
filesystem before launching workers; workers and the merge recheck their own
files later. Existing checkpoints and coverage files cost nothing, so resume
does not need a second copy. A shortage raises `InsufficientDiskSpaceError`
with needed/available/missing bytes. `disk_space_only=true` returns the report,
`disk_space_check=false` skips it, and `plan.disk_space` lists planned files.
It is a diagnostic, not a reservation. See the review and validation record
[`disk_space_preflight_codex_review_20261204.md`](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/814c3a9/docs/disk_space_preflight_codex_review_20261204.md).

## Validation scripts

Each `test_*.jl` is a standalone script, run from the repository root as
`julia --project=validation/gpu_pointing_geometry SCRIPT ARGS...`; it exits with
a nonzero status when a test fails. In the table, `CONFIG` is
`validation/multidetector_small_case/config.toml`, `INPUTS` the directory made by
`generate_harmonics.py`, and `OUT` a new directory. Argument orders are taken
from the scripts. Only the quickstart commands were rerun for this README.

| Arguments | Scripts |
| --- | --- |
| none | `test_package` (runs `Pkg.test("Scanvolver")`), `test_extension_reverse`, `test_parameter_extension`, `test_parameter_candidates`, `test_parameter_production`, `test_pixel_plan`, `test_precision_plan`, `test_p2_memory`, `test_group_accumulation` |
| `OUT` | `test_large_metadata`, `test_checkpoint_allocation`, `test_disk_space_preflight`, `test_saved_pixel_plan`, `test_blocks`, `test_moments`, `test_hwp_moments`, `test_hwp_batch` |
| `DEVICE OUT` | `test_view_lifetimes` |
| `CONFIG` | `test_hwp_config` |
| `CONFIG OUT` | `test_contract`, `test_device_plan_cache` |
| `INPUTS OUT` | `test_coordinate_metadata` |
| `CONFIG INPUTS OUT` | `test_plan_cache_pipeline`, `test_precision`, `test_banks`, `test_beam_groups`, `test_checkpoint`, `test_disk_space_pipeline`, `test_disk_space_parallel`, `test_extension`, `test_group_pipeline`, `test_modes`, `test_parallel`, `test_parameter_plan`, `test_parameter_parallel`, `test_plan_cache_failures`, `test_saved_plan_resume`, `test_p2_safety`, `test_hwp_pipeline` (optional fourth argument `verify-existing`) |

GPU use: only the four quickstart step 3 scripts are documented to run without
a GPU; assume the others need CUDA device 0. Scripts that call
`assert_pinned_environment()` (for example `test_extension_reverse`) stop
without a functional CUDA device. `test_checkpoint`,
`test_contract`, `test_parallel`, `test_parameter_parallel` and
`test_disk_space_parallel` use devices 0 and 1. `test_device_plan_cache` and
`test_parameter_plan` also use device 1 when it exists. `test_hwp_batch` and
`test_p2_safety` take the device from `P2_TEST_DEVICE` (default 0).

### Scripts with extra prerequisites

These reproduce historical regressions or compare with earlier results. Their
inputs are **not** produced by the quickstart; provide them as described or skip
the script.

- `runtests.jl CONFIG INPUTS OUT` (T4 geometry against CPU pointings): `INPUTS`
  must also hold `pointings_<name>.h5` and `crosscheck_falcons_interp_<name>.h5`
  from `../multidetector_small_case/generate_pointings.jl`, which needs its own
  Falcons environment (see that README).
- `test_input_fixture_copy.jl SOURCE OUT`: `sky_alm.h5` and `beam_alm.h5` in
  `SOURCE` must be **symbolic links**, the alias case of an earlier fixture bug.
  The script copies the link targets into `OUT`, modifies only the copies, and
  checks that the targets keep their SHA256. Regular files in `SOURCE` fail the
  first check by design. Point the links only at harmonic files generated for
  this purpose, never at shared data.
- `test_sky_bank.jl CONFIG INPUTS REFERENCES OUT`: needs
  `REFERENCES/t2a_r2/t2a_maps.h5` from the historical T2a check, whose script is
  not published.
- `test_packed_sky_cache.jl` and `test_ringd_reuse.jl`, both
  `CONFIG INPUTS REFERENCE OUT`: need `REFERENCE/maps.h5`, a complete earlier
  output of the same configuration and inputs.
- `test_verified_merge.jl SOURCE OUT`: `SOURCE` is a complete `maps.h5` with
  hit-verification records. It is copied, not modified.
- `test_partial_merge.jl PARENT OUT`: `PARENT` has the layout of a completed
  `test_parallel.jl` output (`single/`, `parallel/gpu_0`, `parallel/gpu_1`,
  `parallel/maps.h5`).
- `test_merge_mode_metadata.jl PARENT OUT`: needs `PARENT/shard_0.h5`,
  `PARENT/shard_1.h5` and `PARENT/partial/maps.h5` from an earlier merge run.
- `test_production_pointings.jl CONFIG CHRONOLOGICAL OUT`: needs a stored
  chronological pointing file of a production-length scan (not published).
- `test_p2_cuda5.jl CONFIG INPUTS REFERENCE OUT`: needs a separate CUDA.jl
  5.11.3 environment (not provided) and `REFERENCE/ideal_<precision>_grouped/maps.h5`
  from the corresponding CUDA.jl 6 run.

## Historical evidence

The measurement and analysis programs behind the reports below are **not part of
this repository**: `run_completion_checks.py`, `run_measured.py`,
`run_p2_checks.py`, the `benchmark_*.jl`, `prepare_*.py`, `analyze_*.py` and
`audit_*.py` scripts. Their commands cannot be rerun from a fresh checkout. The
reports record the results, the artifacts stay on penzias2, and every result
keeps its recorded commit.

- Completion assessment [`gpu_completion_assessment_20261201.md`](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/814c3a9/docs/gpu_completion_assessment_20261201.md) and
  finite checklist [`gpu_completion_plan_20261201.md`](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/814c3a9/docs/gpu_completion_plan_20261201.md); artifacts in
  `/home/penzias/scanvolver_gpu_completion_results_20261201`. That
  benchmark compared CPU latest-Falcons pointings plus the existing
  RingScanBuffer convolution, old cached pointings plus that convolution, and the
  new path over nine explicit 64-pixel regions (intentionally partial outputs).
  The scaling run evaluated **whole nside32 maps** for 1/8/32/128 detectors, each
  with a staggered one-day interval and two skies; it is not 128 year-long
  observations. Process memory was sampled from the process tree every 0.2 s,
  including runtime/context/allocator allocations; it is not an exact allocator
  high-water mark.
- Earlier T3-T8 small-case results: [`gpu_on_the_fly_assessment_20261201.md`](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/814c3a9/docs/gpu_on_the_fly_assessment_20261201.md);
  artifacts in `/home/penzias/scanvolver_gpu_geometry_results_20261201`.
- P2 review fixes: [`gpu_p2_assessment_20261202.md`](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/814c3a9/docs/gpu_p2_assessment_20261202.md); results in
  `/home/penzias/scanvolver_gpu_p2_results_20261202`, checkout
  `/home/penzias/scanvolver_gpu_p2_20261202`.
- Fresh-clone run of 25 scripts at `2b25f5b`:
  `/home/penzias/scanvolver_multidet_small_case_results_20261201/github_tests_20261204`.
  Its `test_hwp_config` and `test_large_metadata` failures were outdated test
  expectations, corrected in the scripts here; `test_input_fixture_copy` passed
  only with the symlinked source described above. The quickstart record for this
  README is in `/home/penzias/scanvolver_github_test_review_fixes_results_20261204`.

`reference_buffer.jl` (published, included by tests) independently combines
per-detector RHS and real normal matrices using CPU pointings and existing mean
moments. The stored source beam of the historical benchmarks is an existing
synthetic Gaussian truncated to m<=30;
it is not a measured instrument beam. Representative-region agreement,
engineering Float32 errors, and a successful multiprocess test do not certify
scientific tolerances or full-mission production runtime. The report provides
the evidence needed for those later decisions.
