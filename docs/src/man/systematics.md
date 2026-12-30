# Instrument systematics

Scanvolver can inject a detector-frame pointing error before the harmonic
convolution. The measured signal is calculated from the true optical
attitude, while samples remain assigned to the nominal HEALPix pixels and
the mapmaking solve uses nominal polarization angles (and HWP phases).

A pointing error is a rigid rotation of the beam; it applies to arbitrary
prepared beam harmonics, including asymmetric and polarized beams.

## On-the-fly GPU pointing

Add a pointing-error table to the configuration used by
`plan_pointing_convolution` and `convolve_pointing_to_hdf5`. For example,
a constant 1-arcminute x offset and independent 10-arcsecond RMS jitter on
each axis are:

```toml
[systematics.pointing_error]
dx_rad = 0.0002908882086657216
dy_rad = 0.0
sigma_x_rad = 0.0000484813681109536
sigma_y_rad = 0.0000484813681109536
seed = 42
```

All angular fields default to zero and the seed defaults to zero. The
`sigma_x_rad` and `sigma_y_rad` values are standard deviations along the
Scanvolver optical axes. A detector's optional `[detector.pointing_error]`
table overrides these defaults field by field, for example with a different
mean displacement or jitter amplitude. Stochastic detectors require unique,
stable names. A matched analyzer pair on a single supplied trajectory
shares that trajectory's pointing error.

The optical attitude is `Rz(phi) Ry(theta) Rz(psi)`. At psi = 0, positive
dx moves toward increasing colatitude (south) and positive dy toward
increasing longitude (east). Away from psi = 0, both axes rotate with the
full detector attitude. Falcons' quaternion is converted by
right-multiplying `Rz(-pi/2)` before applying the optical offset:

| Scanvolver optical axis | Falcons detector axis |
| --- | --- |
| +x | -y |
| +y | +x |

Convert a displacement specified in the Falcons detector frame by taking
`dx = -dy_falcons` and `dy = dx_falcons`. The same convention is used by
the scan-buffer and on-the-fly paths.

```julia
using Scanvolver, Falcons, TOML

cfg = TOML.parsefile("config.toml")
plan = plan_pointing_convolution(cfg, harmonic_input_dir; device=0)
summary = convolve_pointing_to_hdf5(cfg, harmonic_input_dir, output_dir;
    plan.options...)
```

The GPU generates two normal variates with Philox4x32-10 and the Box-Muller
transform. A stable SHA-256 key and stream identifier use the seed, detector
name, sampling rate and shared clock origin. The counter uses the observation
start's mission sample index plus the local zero-based sample index. The
mission index is the floor of (start time - origin) times the sampling rate,
with near-integer values snapped to the grid to absorb time arithmetic
roundoff. The origin is `scan.start_time_simulation_s` (zero seconds if
absent). Keep the detector name, seed, rate and origin consistent across
time windows; the same sample grid then produces the same jitter across
independently started runs, time chunks, detector permutations, subsets,
and GPU workers. For off-grid starts the counter labels the containing
sample-clock bin. The Philox generator changes the seeded sequences from
the earlier SplitMix64 implementation.

The seed, clock and model parameters enter the checkpoint provenance. The
output metadata includes the RNG algorithm, key scheme, counter rule,
clock origin and sampling rate for stochastic runs. Fixed-only runs record
`rng="none"`. The `offset_bound_rad` summary value is the conservative upper
bound on displacement; the scan-buffer metadata records the largest actual
supplied displacement. No pointing-error or pointing time-stream arrays are
needed.

The random model is independent Gaussian jitter at each sample. Its finite
uniform grid bounds the largest possible normal radius. Time-correlated
jitter and a common telescope attitude perturbation (including off-axis
detector roll) require distinct physical models. Time correlations can
reduce the rate at which jitter averages down in the maps. Detector-frame rigid
displacements here use the minimal rotation of the complete optical beam.
The parameter planner reserves memory using the conservative angular bound. During the existing coverage prepass the
GPU evaluates the nominal and perturbed attitudes and reduces both to
their largest relative beta in each time chunk. The maximum over all detectors is rounded upward with
a small numerical margin before constructing the Wigner table. No additional
scan pass or per-sample angle arrays are saved.

### A different error in every map

`seeds` replaces `seed` and computes one map per seed in a single run. It needs
`method = "local_signal"`:

```toml
[convolution]
method = "local_signal"

[systematics.pointing_error]
sigma_x_rad = 0.0000484813681109536
sigma_y_rad = 0.0000484813681109536
seeds = [1, 2, 3]
```

| Input skies | `seeds` | Output maps |
|:---|:---|:---|
| One | Any number | Map `i` has the input sky and the error of `seeds[i]` |
| Several | One per sky | Map `i` has sky `i` and the error of `seeds[i]` |

Each map equals the map of a separate run with `seed = seeds[i]`, up to rounding
error and the tolerance `pointing_wigner_atol`: all maps of a run share one beta
interval and one `kappa` and `beta_order`, which cover every seed. The offsets
`dx_rad` and `dy_rad` are common to all maps. At least one detector needs a
positive `sigma_x_rad` or `sigma_y_rad`. Hits and polarization statistics do not
depend on the error and are stored once.

With several detectors, map `i` combines all of them, and every detector draws
its own error from `seeds[i]`, as in a run with `seed`. Both analyzers of a
[detector pair](detector_pairs.md) share the error of their trajectory.

The seeds are recorded in the summary (`pointing_error.seeds`) and as the
attribute `pointing_error_seeds` of `maps.h5`; the attribute `map_sky_index`
gives the input sky of each map.

### Numerical orders

The optional convolution settings below select the absolute Wigner-element
approximation tolerance and let both numerical orders be determined from the
measured interval:

```toml
[convolution]
kappa = "auto"
beta_order = "auto"
pointing_wigner_atol = 1e-5
```

Explicit integer values remain lower bounds for the measured calculation.
The planner reserves the orders required on the conservative interval; the
actual orders can only decrease from this reservation. The bounds used for
choosing them apply across the entire real angle interval and all multipoles,
using the banded rotation generator for omitted Fourier elements and the
first-kind Chebyshev interpolation remainder. The tolerance bounds analytic
Wigner-element truncation/interpolation. Numerical roundoff and final map
accuracy require convergence checks. For small systematic difference maps,
especially intensity-to-polarization leakage, compare Float32 against
Float64 at the science target precision.

The execution summary's `pointing_science` table reports the observed and
guarded beta maxima, the conservative planning bound, requested minima,
actual kappa and beta_order, and the tolerance. It is recorded before
committing map blocks; resume restores these settings, and merging verifies
that shards used the same numerical orders and guarded interval.

For a systematic difference, first run the perturbed calculation through
its coverage prepass. Reuse its measured numerical plan in the nominal
configuration:

```toml
[convolution]
kappa = "auto"
beta_order = "auto"
pointing_wigner_atol = 1e-10
pointing_reference_plan = "/absolute/path/perturbed/maps.h5"
```

New measured pointing plans cover both the nominal and the perturbed
attitudes from the same coverage pass. This also handles displacements
that reduce the maximum distance to a pixel centre. The reference may
be a partial checkpoint once its science plan exists.
Both calls use its guarded beta interval, Wigner and Chebyshev orders,
pixel-block partition and harmonic tile. The parameter planner also
reuses its execution controls. An incompatible harmonic configuration,
precision or tighter tolerance than the reference supports is rejected.
The nominal coverage pass checks the fixed interval for every generated
sample; a reference interval that is too small is rejected.
A reference made by an earlier measured-plan implementation is still
accepted if its interval covers the new run.
The reference fingerprint and numerical controls are saved in provenance.
Resume and parallel workers require the same reference. A shared plan
controls numerical approximation differences; a tolerance convergence
test remains necessary when the systematic map is much smaller than
the nominal map. Use a stricter tolerance such as 1e-10 for scientific
difference-map tests. The 2^-32-radian beta rounding grid stabilizes
independent worker prepasses; merging rejects differing guarded intervals.


## Signal gain error on the GPU

The `systematics.gain_error` table specifies a fractional instrumental
gain perturbation. The observed beam-convolved signal is multiplied by
`1 + offset + drift_per_s * t + amplitude * sin(2π * frequency_hz * t + phase_rad)`,
with `t` measured in seconds from `scan.start_time_simulation_s` (zero if
absent). All settings default to zero. A nonzero amplitude requires a
positive frequency in Hz. The gain must remain positive and finite for
the observation. Both `plan_pointing_convolution` and
`convolve_pointing_to_hdf5` accept these settings.

For a fixed common 0.1% gain error use

```toml
[systematics.gain_error]
offset = 0.001
```

For a matched pair, use the optional `plus` and `minus` tables to set the
physical analyzer gains independently. The member names refer to Q+/Q-
or U+/U- according to `convolution.detector_pair`. Both analyzers use the
same pointing trajectory and pointing error. For example a fixed gain
difference of 0.2% is

```toml
[systematics.gain_error.plus]
offset = 0.001

[systematics.gain_error.minus]
offset = -0.001
```

A common time-varying fractional gain with a one-hour period and a
linear drift is

```toml
[systematics.gain_error]
amplitude = 0.001
frequency_hz = 0.0002777777777777778
phase_rad = 0.2
drift_per_s = 1e-9
```

A detector-local `[detector.gain_error]` table overrides shared scalar
defaults. The member tables override the resulting common parameters,
with detector-local member settings taking precedence. The gain model
can be combined with `pointing_error`, including sample-indexed pointing
jitter. Nominal mapmaking weights, hit counts and polarization moments
are independent of the gain.

For paired data the GPU accumulates signal moments weighted by the mean
gain and, when the two gain laws differ, the half-difference of the gains.
If the signal of the analyzers is I+P and I-P, the pair sum and difference
therefore contain `g_mean*I + g_diff*P` and
`g_mean*P + g_diff*I`, respectively. Here I and P stand for the arbitrary
beam-convolved intensity and polarization components, including HWP
optics. The common geometry is generated once per bounded chunk; no full
gain time series is stored. The planner reserves the additional moment
buffers, and the output records the gain convention and configuration.
The gain parameters participate in the checkpoint fingerprint.

For the gain contribution alone, set:

```toml
[convolution]
gain_output = "delta"
```

The returned map and weighted RHS then contain only the gain-induced
perturbation at the configured optical attitudes. A common fractional
gain is accumulated directly as the mean perturbation, and the differential
term as the half-difference. The nominal normal matrix, hits and
polarization statistics are retained. A detector with no gain perturbation
contributes zero signal to this map but retains its nominal mapmaking
weight. The default `gain_output = "signal"` produces the full gain-modified
map. Direct delta output avoids subtracting two independently accumulated
Float32 maps and avoids rounding the small mean perturbation through
`1 + gain`. Use this mode for small gain systematics, and verify its
precision against Float64. A pure differential constant or linear gain
also skips the zero mean-gain operator. For combined pointing and gain settings it
isolates the gain contribution at the perturbed pointing.

A warning is emitted when a shared member parameter shadows a local
scalar, when time-dependent gain has no explicit mission origin, when
a sinusoidal modulation exceeds the sampling Nyquist frequency, or
when the fractional drift term exceeds unity across the observation.
The established parameter priorities and sampled gain remain the same.


## Polarization angle error on the GPU

An analyzer calibration offset is applied to the polarization response of
the supplied beam at fixed optical pointing. For a constant error in radians:

```toml
[systematics.polarization_angle_error]
angle_rad = 0.008726646259971648 # +0.5 degrees
```

A detector-local `[detector.polarization_angle_error]` table can override the
shared angle. Both physical analyzers of a matched Q/U pair receive the
same angle, retaining their orthogonality and common pointing trajectory.
The beam T coefficients are unchanged, and the physical beam E/B
coefficients transform by

```math
\begin{pmatrix} b'_E\\b'_B\end{pmatrix} =
\begin{pmatrix}\cos 2\delta&-\sin 2\delta\\
\sin 2\delta&\cos 2\delta\end{pmatrix}
\begin{pmatrix}b_E\\b_B\end{pmatrix}.
```

This polarization-space rotation precedes any HWP Mueller preparation.
It works with arbitrary beam coefficients, including asymmetric beams.
The nominal mapmaking angles and normal matrix are preserved. For a
circular co-polar beam at a fixed sky position, the corresponding
demodulated polarization is `(Q+iU) exp(-2im*angle_rad)` without an HWP
and `(Q+iU) exp(2im*angle_rad)` with an ideal rotating HWP in Scanvolver's
beam convention. The error refers to the analyzer response in its focal
plane. It is distinct from a rigid optical roll error, which rotates the
entire beam, and from a mechanical HWP angle error.

To compute the polarization-angle contribution directly:

```toml
[convolution]
polarization_angle_output = "delta"
```

The delta beam uses the difference of the E/B rotation from identity,
evaluated using `cos(2δ)-1 = -2sin(δ)^2`. The T component of the delta
beam is zero. The map and weighted RHS are the difference from zero
polarization-angle error at the other configured systematics, with the
same nominal hit and crosslink statistics. The default output is
`"signal"`, which returns the full signal. The direct delta avoids
subtraction of two accumulated maps, particularly for small angles in
Float32. If gain and angle both request delta output, the signal is the
product of those two perturbations.

Angle-specific prepared beams are cached by the input beam index and
polarization angle; only detectors with identical rotated beams are
grouped. There is no per-sample angle array or scan buffer. The
configuration and per-detector angle metadata are stored in HDF5 and
used for resume and parallel consistency checks. Constant angles are
supported; time-varying analyzer errors require an additional model.

## Fixed or sampled pointing error using a scan buffer

```julia
error = PointingError(dx=deg2rad(1/60), dy=0.0) # one arcminute
convolve_to_hdf5(cp, buffer, alm, blm;
    pointing_error=error,
    output_path="pointing_error.h5")
```

The two components are angular displacements in radians along the detector
frame x and y axes of the nominal attitude `Rz(phi) Ry(theta) Rz(psi)`. Their
Euclidean norm is the angular displacement on the sphere. The full beam
and its polarization basis rotate together.

For jitter or a time-varying pointing error, components can be vectors.
In original time-stream order (including samples outside retained rings),
use:

```julia
scan = build_pointing_error_scan_buffer(cp, PointingError(dx, dy),
    phi, theta, psi; rings=target_rings)
convolve_to_hdf5(cp, scan.buffer, alm, blm;
    pointing_error=scan.pointing_error,
    output_path="jitter.h5")
```

The builder also accepts an iterable of scan chunks and HWP inputs in the
same way as `build_ring_scan_buffer`. It reorders the offset vectors with
the retained samples and returns an `AlignedPointingError` bound to that
particular buffer. If offsets already follow an existing buffer's retained
sample order, explicitly use `align_pointing_error(buffer, PointingError(dx, dy))`
before convolution. Raw sampled vectors cannot be passed directly to a
scan-buffer driver.

The scan-buffer drivers share the supplied trajectory and pointing error
across the beam batch (including detector groups and matched pairs).

## Scan-buffer Wigner approximation and output

The Chebyshev interval is automatically enlarged to cover the maximum
pointing displacement. Use `pointing_error_beta_max(cp, error)` in
`estimate_kappa(; nside, lmax, nmax, beta_max=...)` to select a Fourier band
for the extended interval. Check convergence in `cp.κ` and `beta_order` for
the physical error and multipole range of interest.

HDF5 output records the maximum angular displacement and the detector-frame
rotation convention. It records constant offset values; for sampled offsets
retain the original error time series with the run's input data.
