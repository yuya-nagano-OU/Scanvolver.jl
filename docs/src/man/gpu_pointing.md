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

For pointing systematics, `[systematics.pointing_error]` gives shared
detector-frame offsets and Gaussian jitter settings, with optional
`[detector.pointing_error]` overrides. The GPU regenerates the error from the
seed, stable detector name and mission sample index. The coverage prepass also measures the
maximum perturbed relative angle. It determines the Wigner interval and
selects Fourier and Chebyshev orders within the conservative memory
reservation. See [instrument systematics](systematics.md).
The `[systematics.gain_error]` table sets fractional signal gain errors,
including common or differential analyzer gains with time variation.

## Planning, checkpoints and several GPUs

[`plan_pointing_convolution`](@ref) chooses `l_tile`, sky batch, pixel blocks,
time-chunk capacity, ring bands and workspace within a GPU memory budget.
Precision, beam truncation and the HWP model follow the configuration. For
pointing-error runs, the configured `kappa` and `beta_order` are lower bounds
(or `"auto"`); the measured interval determines the final numerical orders.
Explicit positive execution parameters fix their value; impossible requests
are rejected rather than silently degraded.

Output is written per pixel block with verified integer hit counts from an
independent prepass. An interrupted run resumes from its committed blocks with
`resume=true`, reusing the saved layout and refusing changed inputs, settings or
source. `devices=[0,1]` runs one worker per GPU on disjoint blocks and merges
the verified shards with [`merge_pointing_hdf5`](@ref). Checkpoints are fully
preallocated, and the required disk space is checked before writing.

## Precision

`precision="Float32"` selects Float32 scan moments, operators and harmonic
contractions. Pointing geometry, ringD recurrences, shared-beam group sums,
psi/HWP demodulation and mapmaking statistics remain Float64, and the stored
maps and RHS are Float64 in either case. Whether Float32 is accurate enough is
a scientific decision for each application.

## Further detail

The repository file `validation/gpu_pointing_geometry/README.md` documents the
pinned validation environment (CUDA.jl 6.5.1, Falcons 1.1.0 at a fixed URL
revision), every keyword, the memory model and the validation tests. The
Falcons calls go through a private bridge pinned to that revision; an upstream
public Falcons API has not yet been agreed.
