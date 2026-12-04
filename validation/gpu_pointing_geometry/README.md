# Experimental GPU pointing-to-map path

`using Scanvolver, Falcons` activates `ScanvolverFalconsExt`. It generates
pointings and relative Euler angles in bounded GPU chunks, builds raw scan
moments, applies each detector's own beam, sums weighted operators, and streams
combined IQU maps to HDF5. No chronological or ring-sorted pointing file is an
input. Claude reviewed the pre-P2 path; the new P2 changes await further review.
Scientific acceptance remains separate.

## Environment and first run

The validation project pins CUDA.jl **6.5.1** and Falcons **1.1.0**, URL revision
`09087784b3f7aff2085b6e8d221d1c4f53e2ef82`. CUDA.jl **5.11.3** was also tested
in a separate environment with the same Falcons revision and Scanvolver checkout.
The private Falcons bridge deliberately rejects unverified revisions/versions;
the upstream public device-plan API remains a separate proposal. Do not replace
the URL pin with General's older Falcons release for this experiment.

On penzias2 the checkout is `/home/penzias/scanvolver_gpu_p2_20261202`,
Julia is `/home/penzias/.juliaup/bin/julia`, and scientific Python is
`/home/penzias/anaconda3/envs/lbs_subpix/bin/python`. The machine has two RTX
A6000 GPUs, driver 535.309.01, and Julia 1.12.6. Instantiate the validation
project before running its scripts.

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
rotate the beams. `../multidetector_small_case/README.md` describes how to
generate the original two-detector/two-sky fixtures and independent references.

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
`../../docs/automatic_pointing_parameters_20261203.md` for constraints and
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

Pointing geometry remains Float64. Float32 selects moment/operator/harmonic
arithmetic while preserving Float64 psi/HWP demodulation and statistics.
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
accounted bytes. See `../../docs/device_plan_reuse_20261204.md` for validation,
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
`../../docs/resume_saved_plan_20261203.md` for the budget-change regression.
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
It is a diagnostic, not a reservation. See
`../../docs/disk_space_preflight_20261204.md`.

## Reproduction and evidence

`run_completion_checks.py --help` lists the finite validation/measurement
recipe. Use a **fresh output directory**. Benchmarks are sequential to avoid
resource contention. `run_measured.py OUTPUT_PREFIX -- COMMAND ...` saves exact
source SHA256s and a source archive (including the extension and manifest),
commit/dirty status, logs, return code, and 0.2-second process-tree GPU/RSS
samples. Sampled memory includes runtime/context/allocator allocations; it is
not an exact allocator high-water mark. Sampling failure is explicit.

`benchmark_representative.jl` compares CPU latest-Falcons pointings plus the
existing RingScanBuffer convolution, old cached pointings plus that convolution,
and the new path over nine explicit 64-pixel regions. Its outputs are
intentionally partial. `prepare_production_case.py` copies bounded harmonic
slices from an existing run without changing its source files.
`benchmark_scaling.jl` evaluates **whole nside32 maps** for 1/8/32/128 detectors,
each with a staggered one-day interval and two skies; it is not 128 year-long
observations. `reference_buffer.jl` independently combines per-detector RHS and
real normal matrices using CPU pointings and existing mean moments.

The complete evidence and review entry are in
`docs/gpu_completion_assessment_20261201.md`, the finite checklist in
`docs/gpu_completion_plan_20261201.md`, and the Obsidian Goal/shared notes.
Artifacts stay on penzias2 in
`/home/penzias/scanvolver_gpu_completion_results_20261201`.
Earlier T3-T8 small-case results retain their recorded commits under
`/home/penzias/scanvolver_gpu_geometry_results_20261201` and
`docs/gpu_on_the_fly_assessment_20261201.md`.

The stored source beam is an existing synthetic Gaussian truncated to m<=30;
it is not a measured instrument beam. Representative-region agreement,
engineering Float32 errors, and a successful multiprocess test do not certify
scientific tolerances or full-mission production runtime. The report provides
the evidence needed for those later decisions.

P2 review fixes and reproduction: `docs/gpu_p2_assessment_20261202.md`,
`run_p2_checks.py --help`, `benchmark_ring_band.jl`. Results are under
`/home/penzias/scanvolver_gpu_p2_results_20261202`; the P2 checkout is
`/home/penzias/scanvolver_gpu_p2_20261202`. Earlier results retain their recorded commits.
