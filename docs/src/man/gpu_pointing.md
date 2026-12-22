# GPU on-the-fly pointing

Loading Falcons.jl together with Scanvolver activates the package extension
`ScanvolverFalconsExt`:

```julia
using Scanvolver, Falcons, TOML
cfg = TOML.parsefile("config.toml")
plan = plan_pointing_convolution(cfg, harmonic_input_dir; device=0)
summary = convolve_pointing_to_hdf5(cfg, harmonic_input_dir, new_output_dir;
    plan.options...)
maps = read_pointing_hdf5(joinpath(new_output_dir, "maps.h5"))
```

The extension generates pointings and relative Euler angles on the GPU in
bounded time chunks, so no chronological or ring-sorted pointing file is
needed. For each pixel block it accumulates raw scan moments for every
detector, applies each detector's own beam (detectors that share a beam and
the common HWP response are summed before the beam is applied), and solves one
Float64 normal system per pixel. The result is **one combined I/Q/U map per
input sky** for all configured detectors.

## Configuration

The TOML configuration has `[harmonics]` (`nside`, `lmax`, `bnmax`,
coordinates), `[sky]`, `[scan]` (scan mode, sampling, precession/spin
parameters, common time origin, `hwp = "none"`, `"ideal"`, `"mueller"` or
`"fourier"`), `[hwp]`, `[convolution]` (`kappa`, `beta_order`, `precision`,
`rcond`, optional `detector_pair`) and one `[[detector]]` entry per
trajectory (focal-plane position, orientation, polarization angle, start time,
duration, weight and beam index). Harmonic inputs are `sky_alm.h5` and
`beam_alm.h5` in full healpy packing; beam coefficients are in the local
optical frame.

One HWP response applies to all detectors. Detector-specific HWP tables and
detector noise are not supported.

## Planning, checkpoints and several GPUs

[`plan_pointing_convolution`](@ref) chooses `l_tile`, sky batch, pixel blocks,
time-chunk capacity, ring bands and workspace within a GPU memory budget, keeping
`kappa`, `beta_order`, precision, beam truncation and the HWP model as
configured. Explicit positive values fix a parameter; impossible requests are
rejected rather than silently degraded.

Output is written per pixel block with verified integer hit counts from an
independent prepass. An interrupted run resumes from its committed blocks with
`resume=true`, reusing the saved layout and refusing changed inputs, settings or
source. `devices=[0,1]` runs one worker per GPU on disjoint blocks and merges
the verified shards with [`merge_pointing_hdf5`](@ref). Checkpoints are fully
preallocated, and the required disk space is checked before writing.

## Production-size settings

The automatic planner ranks candidate plans by counting chunks, blocks, tiles
and batches, not by measured time. At production size its first choice was
slower than a fixed plan, so set the values below explicitly until its cost
model is calibrated. They were measured for nside 512, lmax 1024, `bnmax` 30,
21 skies, an ideal HWP and one base trajectory, on one 48 GiB RTX A6000:

| Setting | Value |
|---|---|
| `l_tile` | 4 (or `max_l_tile=4`) |
| `sky_batch_size` | 2 (or `max_sky_batch_size=2`) |
| Pixel blocks | whole rings: `band_rings=1`, `max_pixels=2048` |
| `chunk_capacity`, `coverage_block`, `workspace_limit` | 262144, 128, 128 MiB |
| `device_budget_bytes` | 32 GiB per GPU |
| `kappa`, `beta_order` | 16 and 16; orders 20 and 24 changed the result by at most 2.3e-11 relative |
| `bnmax` | the truncation of the input beam |

With these settings, five complete rings (4104 pixels, 195,084 hits from one
year at 5 Hz) took 60 s in Float32 and 116 s in Float64, about 310 and 590 s
per million hits. The GPU memory peaks were 15.7 GiB and 30.6 GiB. A matched
Q/U pair costs the same as one detector. The automatic plan took 84 s for the
same Float32 blocks.

## Precision

`precision="Float32"` selects Float32 scan moments, operators and harmonic
contractions. Pointing geometry, ringD recurrences, shared-beam group sums,
psi/HWP demodulation and mapmaking statistics remain Float64, and the stored
maps and RHS are Float64 in either case. See [Float32 or Float64](precision.md)
for the measured accuracy and how to choose.

## Further detail

The repository file `validation/gpu_pointing_geometry/README.md` documents the
pinned validation environment (CUDA.jl 6.5.1, Falcons 1.1.0 at a fixed URL
revision), every keyword, the memory model and the validation tests. The
Falcons calls go through a private bridge pinned to that revision; an upstream
public Falcons API has not yet been agreed.
