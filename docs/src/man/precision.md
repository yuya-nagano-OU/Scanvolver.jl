# Float32 or Float64

Every driver takes a compute precision: `precision=Float32` or `Float64`, or
`precision = "Float32"` under `[convolution]` in the on-the-fly configuration.
This page explains what the setting changes, what has been measured and how to
choose.

## What Float32 changes

`Float32` selects a compute precision, not a storage precision.

- Scan moments, beam operators and harmonic contractions use Float32.
- GPU ringD angles, trigonometric functions, seeds and recurrences are always
  evaluated in Float64. A Float32 run rounds once when it stores the ringD
  buffer as `ComplexF32`; no extra Float64 buffer is allocated.
- Pointing geometry, psi/HWP demodulation, shared-beam group sums and the
  per-pixel normal-equation statistics stay Float64.
- On the on-the-fly pointing path ([`convolve_pointing_to_hdf5`](@ref)) the
  stored I/Q/U maps and raw RHS are always Float64, so Float32 does not halve
  the output size. The scan-buffer drivers store the element type selected by
  `map_precision` (default: the input precision).

Float32 uses about half the GPU memory and half the run time of Float64 (see
[Production-size settings](gpu_pointing.md#Production-size-settings)).

## Measured accuracy

The beams in these measurements are synthetic elliptical Gaussians truncated
at ``m \le 30``, and no noise is added. All runs use the on-the-fly pointing
path.

| Comparison | Setup | Result |
|:---|:---|:---|
| Float64 against an independent TOD reference (litebird\_sim/ducc0) | nside 512, lmax 1024, one detector, one year at 5 Hz, 21 skies, ideal 46 rpm HWP, five complete rings | Largest difference 5.2e-11 of the reference maximum |
| Float32 − Float64 maps, matched Q pair | nside 512, lmax 1024, same five rings | Relative RMS (4–9)e-7 for I, Q and U (up to 2.2e-6 on the polar rings) |
| Float32 − Float64 maps, one detector | same | Q/U relative RMS (5–66)e-6: intensity-sized rounding enters polarization |
| Float32 − Float64 BB, matched pair with ideal HWP, CMB-dominated skies | nside 128, lmax 256, one year at 5 Hz, full sky, both analyzers of the pair built from one beam | Below ``\Delta r = 10^{-8}`` |
| Same, 402 GHz foreground-dominated maps | same | ``\Delta r`` of 2–3e-8 from the error auto-spectrum, and −2.4e-7 signed after subtracting the known foreground |
| Same, one detector or no HWP | same | Larger than with a matched pair and a HWP |

The Float32 error contains a coherent gain of 5e-8 to 2e-7 whose source has
not been identified.

Repeat runs are not bitwise identical, because the GPU accumulation order
varies. For a matched pair the relative RMS between repeats is 1.6e-16 in
Float64 and 9.5e-8 in Float32; hit counts are identical.

## Choosing

No accuracy threshold has been agreed, so no general decision to adopt
Float32 has been made. Within the measurements above:

- **Use Float64** for foreground-dominated maps at the ``\Delta r \approx 10^{-8}``
  level, for single-detector runs and for runs without a HWP.
- **Use Float64 on the scan-buffer pair path** as well. It builds the I+P and
  I−P beams and combines them in the working precision, so in Float32 it
  subtracts rounded intensity values. Its Float32 BB error has not been
  measured.
- **Float32 can be considered** for matched Q/U pairs with a HWP on the
  on-the-fly path and CMB-dominated maps, if an error below
  ``\Delta r = 10^{-8}`` is acceptable for the application.

Not evaluated: measured instrument beams, beam mismatch within a pair,
detector-specific HWP responses, noise, many-detector focal planes and
multi-frequency component separation.
