# On-the-fly pointing

This is the standard way to run Scanvolver. The scan is described in a
configuration, and the pointings and relative Euler angles are generated on the
GPU in bounded time chunks, so no pointing file or scan buffer is needed.
Loading Falcons.jl together with Scanvolver activates it:

```julia
using Scanvolver, Falcons, CUDA, TOML
cfg = TOML.parsefile("config.toml")
plan = plan_pointing_convolution(cfg, input_dir; device=0)
summary = convolve_pointing_to_hdf5(cfg, input_dir, new_output_dir; plan.options...)
result = read_pointing_hdf5(joinpath(new_output_dir, "maps.h5"))
```

[Getting started](../getting_started.md) installs the required versions and runs
a complete small example.

For each pixel block the driver accumulates raw scan moments for every
detector, applies each detector's own beam (detectors that share a beam and
the common HWP response are summed before the beam is applied), and solves one
Float64 normal system per pixel. The result is **one combined I/Q/U map per
input sky** for all configured detectors.

## Inputs

`input_dir` contains `sky_alm.h5` (dataset `alm_teb`) and `beam_alm.h5`
(dataset `blm_teb`), with Julia axes `(nalm, 3, nsky)` and `(nalm, 3, nbeam)`.
Rows are T/E/B in full healpy packing. The sky coefficients are in the frame
given by `harmonics.coordinates`; the beam coefficients are in the local optical
frame, with the beam axis along +z and the polarization reference along +x. See
[Getting started](../getting_started.md#1.-Write-the-harmonic-inputs-(CPU)) for
how to write them and [Inputs and conventions](inputs.md) for the packing.

## Configuration

`cfg` is an ordinary dictionary, so values can also be set or changed in Julia,
for example `cfg["convolution"]["kappa"] = 16`.

**`[harmonics]`**

| Key | Meaning |
|:---|:---|
| `nside` | Resolution of the output map |
| `lmax` | Band limit; must match the packing of both input files |
| `bnmax` | Largest azimuthal mode of the input beams |
| `coordinates` | `"Ecliptic"` or `"Galactic"`: the frame of the sky coefficients |

**`[scan]`**

| Key | Meaning |
|:---|:---|
| `preset` | A Falcons satellite preset such as `"LiteBIRD"`, `"Planck"` or `"PICO"` |
| `precession_angle_deg`, `precession_period_min`, `spin_angle_deg`, `spin_rpm` | A custom scan in place of `preset`; give all four |
| `sampling_rate_hz` | Sampling rate |
| `mode` | `"exact"` evaluates the attitude at every sample; `"interpolated"` interpolates between anchors `delta_time_s` apart |
| `delta_time_s` | Anchor spacing; required for `"interpolated"` |
| `start_time_simulation_s` | Common time origin of all detectors; required for `"interpolated"` and with a HWP |
| `output_coordinates` | Must equal `harmonics.coordinates` |
| `hwp` | `"none"`, `"ideal"`, `"mueller"` or `"fourier"` |

**`[hwp]`**, unless `scan.hwp = "none"`

| Key | Meaning |
|:---|:---|
| `angular_speed_radpsec` | Rotation speed: `2π * rpm / 60` |
| `start_angle_rad` | HWP angle at the time origin; default 0 |
| `mueller`, or `mueller_0f`, `mueller_2f`, `mueller_4f` | Response tables; see [HWP convolution](hwp_convolution.md) |
| `lowell_hwp` | `"shifted"` (default) or `"full_sum"` |

**`[convolution]`**

| Key | Meaning |
|:---|:---|
| `kappa` | Scan Fourier band; see [Choosing kappa](kappa_estimation.md) |
| `beta_order` | Chebyshev order within a pixel |
| `precision` | `"Float64"` or `"Float32"`; see [Float32 or Float64](precision.md) |
| `rcond` | Pixels whose normal matrix has a reciprocal condition number at or below this value become `NaN` |
| `detector_pair` | `"none"` (default), `"qpair"` or `"upair"`; see [Detector pairs](detector_pairs.md) |
| `method` | `"operator"` (default) or `"local_signal"`; see [Convolution method](@ref) |

**`[[detector]]`**, one entry per detector

| Key | Meaning |
|:---|:---|
| `name` | Label stored in the output |
| `focal_theta_deg`, `focal_phi_deg` | Position in the focal plane, relative to the boresight |
| `orientation_deg` | Rotation of the beam and its polarization axis about the beam axis; see [Orientation of an on-the-fly detector](@ref) |
| `pol_angle_rad` | Must be 0; use `orientation_deg` |
| `start_time_s`, `duration_s` | Observing span |
| `weight` | Positive weight in the combined map |
| `beam_index` | 1-based beam in `beam_alm.h5`; defaults to the position of the entry |
| `hwp_angle_offset_rad` | Added to the HWP angle for this detector; default 0 |

One HWP response applies to all detectors. Detector-specific HWP tables are not
supported. White detector noise is added to the finished maps; see
[Detector noise](noise.md).

For pointing systematics, `[systematics.pointing_error]` gives shared
detector-frame offsets and Gaussian jitter settings, with optional
`[detector.pointing_error]` overrides. The GPU regenerates the error from the
seed, stable detector name and mission sample index. The coverage prepass also measures the
maximum perturbed relative angle. It determines the Wigner interval and
selects Fourier and Chebyshev orders within the conservative memory
reservation. See [instrument systematics](systematics.md).
The `[systematics.gain_error]` table sets fractional signal gain errors,
including common or differential analyzer gains with time variation.

The `[systematics.polarization_angle_error]` table sets a constant error of the
analyzer angle, `angle_rad`, in radians (default 0). A
`[detector.polarization_angle_error]` table overrides it for one detector. The
error rotates only the polarization response of the beam: the pointing, the beam
shape and the intensity response do not change, and the map is still solved with
the nominal angle. With `polarization_angle_output = "delta"` in
`[convolution]`, the maps contain only the change caused by the error; the
default `"signal"` gives the full signal. See
[Polarization angle error on the GPU](@ref) for the sign convention and the
combination with a HWP.

## Convolution method

`method` selects the order of the calculation. The maps agree to rounding error.

| `method` | Calculation |
|:---|:---|
| `"operator"` | Combines the scan with the beam, then applies the result to every sky |
| `"local_signal"` | Combines every sky with the beam around each pixel centre, then reads the samples |

With `"operator"`, one more sky costs little, but another pointing error repeats
the whole calculation. With `"local_signal"`, the scan is only needed to read the
samples, so another pointing error costs little. It is required for
[a different error in every map](@ref "A different error in every map").

```toml
[convolution]
method = "local_signal"
```

Both methods support several detectors, [detector pairs](detector_pairs.md), gain
errors, polarization angle errors and every HWP response. With `"local_signal"`,
detectors with the same `beam_index` and polarization angle error share the
combination of sky and beam, and each of them reads its own samples.

## Planning, checkpoints and several GPUs

[`plan_pointing_convolution`](@ref) chooses `l_tile`, sky batch, pixel blocks,
time-chunk capacity, ring bands and workspace within a GPU memory budget.
Precision, beam truncation and the HWP model follow the configuration. For
pointing-error runs, the configured `kappa` and `beta_order` are lower bounds
(or `"auto"`); the measured interval determines the final numerical orders.
Explicit positive execution parameters fix their value; impossible requests
are rejected rather than silently degraded.

Output is written per pixel block with verified integer hit counts from an
independent prepass. To resume an interrupted run from its committed blocks,
plan again from its output directory:

```julia
plan = plan_pointing_convolution(cfg, input_dir; resume_from=output_dir)
convolve_pointing_to_hdf5(cfg, input_dir, output_dir; plan.options...)
```

This reuses the saved layout and refuses changed inputs, settings or source.
Planning with `devices=[0,1]` instead of `device` runs one worker per GPU on
disjoint blocks and merges the verified shards with
[`merge_pointing_hdf5`](@ref). Checkpoints are fully preallocated, and the
required disk space is checked before writing.

## Production-size settings

The automatic planner ranks candidate plans by counting chunks, blocks, tiles
and batches, not by measured time. At production size its first choice was
slower than a fixed plan, so set the values below explicitly until its cost
model is calibrated. They were measured for nside 512, lmax 1024, `bnmax` 30,
21 skies, an ideal HWP and one base trajectory, on one 48 GiB RTX A6000:

| Setting | Value |
|:---|:---|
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
