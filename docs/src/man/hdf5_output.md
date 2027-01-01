# HDF5 output

## On-the-fly output

[`convolve_pointing_to_hdf5`](@ref) writes the combined map of an
[on-the-fly run](gpu_pointing.md) to `maps.h5` in the output directory, next to a
run report, `summary.toml`, and one `coverage_*.h5` file per detector. Read it
with [`read_pointing_hdf5`](@ref), which does not need Falcons:

```julia
result = read_pointing_hdf5("output/maps.h5")
part = read_pointing_hdf5("output/maps.h5"; pixels=1:1024, skies=1:2)
```

| Field | Julia axes | Meaning |
|:---|:---|:---|
| `map` | `(pixel, I/Q/U, sky)` | Combined map in HEALPix RING order; unsolved pixels are `NaN` |
| `hits` | `(pixel, detector)` | Samples of each detector |
| `weight_sum` | `(pixel,)` | Sum of the detector weights over the samples |
| `h2`, `h4` | `(pixel,)` | Weighted means of `exp(2iχ)` and `exp(4iχ)`, with `χ = ψ`, or `ψ + 2η` with a HWP |
| `inverse_condition` | `(pixel,)` | Reciprocal condition number of the normal matrix, compared with `rcond` |
| `weighted_rhs` | `(pixel, spin 0/spin 2, sky)` | Right-hand side of the normal equations |
| `detector_psi2_sum`, `detector_psi4_sum` | `(pixel, detector)` | Per-detector sums of `exp(2iχ)` and `exp(4iχ)` |
| `committed_pixels`, `block_completed`, `run_state` | | Completion records |
| `provenance`, `fingerprint` | | Configuration, input and source hashes |

The last axis has one entry per input sky, or one per seed when a run uses
[a different error in every map](@ref "A different error in every map").
[Detector noise](noise.md) is made from the hits and the per-detector sums of this file.

By default the reader rejects an unfinished run. With `require_complete=false`
it returns the committed pixels and masks the others.

Python readers see the axes in reverse order: `f["map"]` has shape
`(sky, I/Q/U, pixel)`, ready for healpy with RING ordering.

## Scan-buffer drivers

The rest of this page describes the drivers for
[your own pointings](scan_buffer.md). `convolve_to_hdf5` convolves every sky with
every beam on the rings of a scan and writes the `(I, Q, U)` maps to one HDF5
file, ring by ring. `convolve_detector_groups_to_hdf5` does the same with
detector beams combined into groups before the solve. Neither holds a full-sky
map in memory.

### Matched Q or U pairs from one beam

Supply only the Q+ beam and select `detector_pair=:qpair` or `:upair` during
preparation. The same scan buffer serves both co-pointed analyzers:

```julia
# cp.numofbeam is the number of supplied Q+ beams, not twice that number.
beam = prepare_blm(cp, qplus_blm; detector_pair=:qpair, precision=Float32)
sky = prepare_alm(cp, raw_alms; precision=Float32)
path = convolve_to_hdf5(cp, buffer, sky, beam;
    output_path="pair_maps.h5", beam_batch_size=1)
ring_map = read_group_ring_hdf5(path, 1)  # (sky, source_beam, I/Q/U, ring_pixel)

# With HWP=true, rotate the physical analyzer before the HWP response:
beam = prepare_hwp_blm(hwp_cp, qplus_blm;
    detector_pair=:upair, precision=Float32)
```

`qpair` means Q+/Q- at 0/90 degrees; `upair` means U+/U- at 45/135
degrees, relative to the supplied Q+ beam's frame. The input must be a Q+
beam calibrated to that frame. The intensity pattern and the orientation of
an elliptical intensity beam remain identical. Only the polarization
response rotates. This assumes perfectly matched intensity beams and equal
detector weights, with no detector noise; use explicit beams and the grouped
driver for beam mismatch or other detector weights.

Both modes work with T/E/B or spin beam inputs, Float32/Float64, and the
fixed or Fourier HWP response, including `lowell_hwp=:full_sum`. The common
HWP is applied **after** constructing the two physical analyzers. A prepared
HWP beam alone cannot supply this operation, since it no longer retains
the unmixed physical beam.

The result is one combined IQU map per supplied Q+ beam, using the existing
detector-grouped HDF5 schema. `beam_ids`, `beam_metadata` and
`beam_batch_size` count source beams (pairs). The expanded analyzer IDs,
offsets and labels are also recorded. `rings/hit_count` counts samples in
the base trajectory; it does not count both analyzers separately.

Scan geometry, scan moments, ringD, sky synthesis and beam-independent kernels
are reused for both analyzers. Applying each analyzer's beam still takes
work. Orthogonal analyzers cancel their ideal common intensity contribution
in the pair polarization, but sufficient scan-angle/HWP coverage is still
required to recover both Q and U. Non-ideal HWP leakage is not calibrated
out by the nominal map-maker.

To obtain raw paired beams for another driver, use
`detector_pair_beams(qplus_blm; detector_pair=:upair)`. This returns two
independent arrays per source beam in consecutive order. It does not by
itself arrange shared trajectory execution in other drivers.

### Individual explicit beams

Pass a `ConvolutionParams`, a `RingScanBuffer`, and prepared skies and beams of
the same precision:

```julia
using Scanvolver

# cp, buffer, raw_alms and raw_blms come from your inputs.
alm = prepare_alm(cp, raw_alms; precision=Float32)
blm = prepare_blm(cp, raw_blms; precision=Float32)
path = convolve_to_hdf5(cp, buffer, alm, blm;
    output_path="/absolute/existing/output-directory/map.h5",
    beam_batch_size=2,
    devices=[0, 1],
    beta_order=8,
    l_tile=:auto,
    max_l_tile=32,
    sky_ids=["sky-$i" for i in 1:cp.numofsky],
    beam_ids=["beam-$i" for i in 1:cp.numofbeam],
    metadata=Dict("scan_id" => "identifier-of-input-scan"),
    progress_callback=r -> println("saved ring ", r.ring),
)
ring_map = read_ring_hdf5(path, 1)                      # (sky, beam, I/Q/U, ring_pixel)
subset = read_ring_hdf5(path, 1; skies=1:1, beams=1:2)
```

- The output directory must exist, and an existing file is never overwritten.
- `rings` defaults to every ring in the buffer; pass a vector or range of ring
  numbers to run a subset.
- `beam_metadata` takes vectors with one value per beam, for example the beam
  orientation or the input file. `metadata` takes any values HDF5 can store.
  IDs follow the order of the prepared inputs.
- The compute precision is that of the prepared inputs, and `map_precision`
  defaults to it. Other defaults: `rcond=1e-2`, `unseen=NaN`,
  `moment_method=:direct`.
- Pixels without hits, rings that were not requested, and pixels whose scan
  does not cover enough polarization angles (see `ring_stokes`) are `unseen`.
- With `HWP=true`, use `prepare_hwp_blm` and a buffer carrying HWP angles;
  see [HWP convolution](hwp_convolution.md). Noise is rejected.
- With more than one device, start Julia with at least one thread per GPU.

### Runtime options

The keyword arguments to `convolve_to_hdf5` control GPU scheduling, memory
use, numerical output and bookkeeping. The defaults are intended to be a
reasonable starting point; in particular, `l_tile=:auto` normally removes the
need to tune the tile width by hand.

| Keyword | Default | Meaning |
|---|---:|---|
| `output_path` | required | New HDF5 file to create. Its parent directory must exist, and an existing path is never overwritten. |
| `beam_batch_size` | `:auto` | Number of beams applied together. `:auto` uses batches of about 20 beams, fewer if the GPU memory requires it (see below); a positive integer fixes it. `convolve_detector_groups_to_hdf5` has `group_batch_size`, counted in detector groups, with the same default. |
| `devices` | `[0]` | Zero-based CUDA device IDs, or `:auto` for every CUDA device that has a Julia thread. Each device needs one Julia thread. |
| `rings` | every buffered ring | Unique ring numbers to process, all inside the `RingScanBuffer`. |
| `beta_order` | `8` | Chebyshev order used for the automatic small-angle Wigner representation. |
| `l_tile` | `:auto` | Multipole tile width. `:auto` chooses the widest tile allowed by the memory budget. |
| `max_l_tile` | `:auto` | Upper limit on the automatically selected tile width. `:auto` is 8: wider tiles measured no faster (see below). |
| `spin_reduction` | `:auto` | Use independent real Stokes sky modes when the exact reality conditions hold. `:on` requires them; `:off` selects the full-complex path. See [spin reduction](spin_reduction.md). |
| `memory_fraction` | `:auto` | `:auto` counts the cuFFT workspace of each ring in the tile size and uses 95% of the available GPU memory. A number in `(0, 1]` is the fraction the explicit tile buffers may take, with the cuFFT workspace left to the remainder. |
| `moment_method` | `:direct` | GPU scan-moment implementation. `:direct` needs no workspace. `:gemm` pads every pixel to the ring's largest hit count: on a three-year LiteBIRD-like scan (Float32, κ=20, `bnmax=150`) it was 2–3x faster for the moments and about 1.3x over the whole run, with 24–43 GB of workspace on 1024-pixel rings. It falls back to `:direct`, with a warning, when that workspace exceeds the memory budget or the kernels' Int32 indexing. |
| `map_precision` | input precision | Element type of the output map, either `Float32` or `Float64`. Compute precision comes from the prepared inputs. |
| `rcond` | `1e-2` | Relative conditioning threshold for the per-pixel `(I,Q,U)` solve. Insufficiently constrained pixels become `unseen`. |
| `unseen` | `NaN` | Value written for unobserved or insufficiently constrained pixels. It must be finite or `NaN`, not infinity. |
| `reclaim_interval` | `16` | Number of rings processed by each GPU worker between `CUDA.synchronize()` and `CUDA.reclaim()` calls. Set to `0` to disable periodic reclamation. |
| `sky_ids`, `beam_ids` | `"1"`, `"2"`, ... | Labels stored along the corresponding HDF5 axes. Their lengths must match `numofsky` and `numofbeam`. |
| `metadata` | empty | Run-level values stored in the HDF5 `metadata/` group. |
| `beam_metadata` | empty | Per-beam vectors stored in `beam_metadata/`; every vector must have one element per beam. |
| `batch_callback` | `nothing` | Called after one beam batch has been written. The supplied CPU array is borrowed and ring-local. |
| `progress_callback` | `nothing` | Called after a ring has been completely written and marked complete. |

`reclaim_interval` controls a memory-management tradeoff, not the numerical
algorithm. CUDA.jl normally caches released allocations for reuse. Periodic
reclamation returns unused cached allocations and can keep long runs within a
tighter memory envelope, but synchronization and later reallocation add some
overhead. Lower the interval if cached GPU memory becomes a problem; increase
it, or use `0`, when allocation reuse and throughput are more important. The
counter is maintained independently by each GPU worker, so the default means
reclamation after every 16 rings handled by that device, not every 16 rings
globally.

## The β range

`beta_max` follows from the output resolution: HEALPix's centre-to-corner
radius, rounded up with a margin for the Float64 rotation arithmetic and the
conversion to the compute precision.

```text
radius   = max_pixrad(Resolution(nside_output))
margin   = 64*eps(Float64) + 8*eps(compute_precision)*radius
beta_max = nextfloat(compute_precision(radius + margin))
```

In Float32 this is about 0.004172565 rad at nside 256 and 0.002087058 rad at
nside 512. One `ScanMomentPlan` builds both the Wigner table and the scan
moments. Before the moments of a ring are built, every observed β is checked to
be finite and inside `[0, beta_max]`; a sample outside stops the run rather than
being extrapolated. The automatic range does not choose the Chebyshev order:
`beta_order` is a setting, and it is stored in the file.

## Order of work

With HWP, automatic batching uses the effective beam cutoff and counts one
resident scan-moment set per active Fourier mode. Tiles share the same sky U
across modes and stream one kernel K at a time.

1. Each GPU holds all skies, the Wigner table and a ringD context.
2. For each ring, the angles, the scan moments and ringD are built once, and
   the accumulators for all beams are allocated batch by batch.
3. For each `l` tile, the beam-independent kernel K and the sky ring U are built
   once; every beam batch is applied to the same K and U and accumulated.
4. After the last tile, each batch is solved for `(I, Q, U)` and written. The
   ring is marked complete once all its batches are written.

Beam batches are slices of the already prepared beams, so no beam is
conjugated twice. One cuFFT plan per shape is reused across the tiles of a ring
and destroyed when the ring ends.

The only all-beam array on the GPU is the current ring's accumulator,
`sizeof(Complex{T}) * num_sky * num_beam * active_pixels * 2` bytes; the beam
intermediates are bounded by the batch size. The host holds the inputs, the
scan buffer, the beam batches and the current ring's batch maps. Skies are not
split.

`l_tile=:auto` picks the widest tile that fits the GPU memory still available
once the moments, ringD and accumulators are allocated. The explicit buffers
(K, full U, gathered U and the beam workspace) come from the closed-form model
`streamed_tile_bytes`. With `memory_fraction=:auto` the cuFFT workspace is added
to them: `sky_ring_fft_workspace_bytes` asks cuFFT (`cufftEstimateMany`) what
the ring's transform needs, which is either nothing or one more copy of U
depending on the ring length, and the tile may then use 95% of the available
memory. A numeric `memory_fraction` keeps the earlier rule, in which the cuFFT
workspace is not counted and has to fit in the unused fraction. If not even one
multipole fits, the run fails.

Should the device still run out of memory inside an automatic tile, the ring's
accumulators are cleared and its tiles restart at half the width, down to one
multipole. `rings/tile_retries` counts these restarts; a nonzero value means the
model missed something on that ring. A fixed `l_tile` is never changed.

`beam_batch_size=:auto` calls `plan_beam_batches` once, before anything is
uploaded. The beams are split into the fewest batches of about 20 each (whole
detector groups in `convolve_detector_groups_to_hdf5`). The plan is checked on
the widest ring (`4 * nside` pixels, all hit) of the device with the least free
memory: `resident_ring_bytes` (skies, table, ringD, moments, all-beam
accumulators) is taken off the free memory, and if a batch of that size does not
fit with at least one multipole, the largest batch that does is used.

Both automatic sizes come from a timing sweep rather than from the memory
limit, because filling the GPU buys no speed. One RTX A6000, Float32, nside 512,
lmax 1200, bnmax 120, kappa 10, two full rings with 64 hits per pixel, seconds
per ring (equatorial ring 1024 / ring 511):

| 10 skies, 40 beams | `l_tile` 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| batch 5 | 36.2 / 39.7 | 35.6 / 39.1 | 35.6 / 39.3 | 35.3 / 39.3 |
| batch 10 | 28.0 / 31.5 | 27.5 / 31.4 | 27.6 / 31.2 | 27.7 / 31.7 |
| batch 20 | 26.7 / 30.3 | 26.8 / 30.4 | 26.7 / 30.4 | 26.7 / 31.5 |
| batch 40 | 26.8 / 30.3 | 26.9 / 30.6 | 27.8 / 31.0 | 27.4 / 33.7 |

With 5 skies and 5 beams in one batch, `l_tile` 4, 8, 16, 32 and 64 took
8.1, 8.1, 8.4, 8.4 and 8.5 s on ring 1024 and 9.9, 9.8, 10.4, 11.0 and 11.3 s on
ring 511. The sweep is one configuration on one GPU model; other shapes may
have a different optimum, and explicit values override the automatic ones.
The value used is stored in the
`beam_batch_size` attribute and `batch_size_setting` says whether it was
`auto` or `manual`; `memory_fraction_setting` and `max_l_tile_setting` do the
same for the resolved numbers in `memory_fraction` and `max_l_tile`. The same function can be called beforehand to see the plan:

```julia
plan = plan_beam_batches(cp, Float32; available_bytes=CUDA.free_memory())
plan.batch_size, plan.l_tile, plan.tile_bytes, plan.resident_bytes
```

Changing `beam_batch_size` changes the output width of the contraction GEMM and
with it cuBLAS's summation order, so runs with different batch sizes agree to
rounding rather than bit for bit. The effective beams themselves are identical.

## File layout

Schema `EBCoDeCMB.beam_batched_hdf5.v1`:

| Item | Meaning |
|:---|:---|
| `map` | On disk `(sky, beam, 3, pixel)`: Stokes I/Q/U, HEALPix RING order |
| `sky_ids`, `beam_ids` | Input IDs along each axis |
| `beam_metadata/` | Per-beam vectors |
| `metadata/` | User-supplied run conditions |
| root attributes | Schema, precisions, nside, `l` range, bnmax, κ, β range and order, batch and tile settings, rcond, unseen |
| `rings/pixel_first`, `rings/pixel_last` | Global pixel range of each ring, **1-based and inclusive** |
| `rings/requested`, `rings/completed` | 0/1 flags for requested rings and fully written rings |
| `rings/device`, `rings/observed_beta_max` | GPU used and the largest observed β |
| `rings/elapsed_seconds` | Wall time of a ring, from its angles to its written and flushed map |
| `rings/*_builds`, `rings/tile_count`, `rings/beam_applications` | Reuse counters |
| `rings/estimated_tile_bytes`, `rings/accumulator_bytes` | Explicit GPU buffer estimates, not measured peaks |
| `run_state` | 0 running, 1 every requested ring complete, 2 failed |

HDF5.jl reverses dimensions, so reading `file["map"]` directly in Julia gives
`(pixel, stokes, beam, sky)`; `read_ring_hdf5` returns Scanvolver's
`(sky, beam, stokes, ring_pixel)`. C-order readers see
`(sky, beam, stokes, pixel)`, with pixels contiguous on disk.

`map` is chunked and written one ring at a time. All HDF5 access and the
callbacks run under one lock, and the file is closed only after every GPU worker
has joined. A ring's map is written and flushed before its `completed` flag is
written and flushed. On an error the GPU resources are released, the error
propagates, and the rings completed so far stay recorded. There is no guarantee
against a killed process or a power loss, and no automatic resume: check
`rings/completed` before reading a partial file.

`batch_callback` receives a borrowed, ring-local CPU array after it is written
and before the ring is marked complete; `progress_callback` is called after the
completion record. Exceptions from callbacks propagate.

## Detector groups

`convolve_detector_groups_to_hdf5` convolves every input detector beam,
combines consecutive detectors into groups at the sufficient-statistic level,
and solves once per group. The default order is `Qp, Qm, Up, Um`, with
orientation offsets `0, pi/2, pi/4, 3pi/4`, and each group forms

```text
d0 = (d0_Qp + d0_Qm + d0_Up + d0_Um) / 4
d2 = (d2_Qp - d2_Qm + i d2_Up - i d2_Um) / 4
```

before the solve, which follows Scanvolver's `x2 = Q + iU` convention.

The file (schema `EBCoDeCMB.detector_grouped_hdf5.v1`) has `map` axes
`(sky, detector_group, stokes, pixel)` on disk; the input-beam and group IDs and
metadata; the detector labels, offsets and weights; and the ring records above,
with `group_reductions`, `input_accumulator_bytes` and
`grouped_accumulator_bytes` in place of `accumulator_bytes`.
`read_group_ring_hdf5` returns `(sky, detector_group, stokes, ring_pixel)`.
