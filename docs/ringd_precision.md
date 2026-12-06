# GPU ringD precision

`ringd_context(cp; precision=Float32)` stores its result in `ComplexF32`.
The ring angle, trigonometric functions, seed and scaled Wigner-d recurrence
are evaluated on the GPU in Float64. Each result is converted only when it is
stored. There is no additional Float64 ringD array. Float64 output uses the
same recurrence and retains `ComplexF64` storage.

This applies to both the scan-buffer and on-the-fly pointing pipelines. Float32
moments, beam operators and harmonic contractions remain Float32; geometry,
mapmaking statistics and the final stored maps retain their existing types.
The memory planner continues to count the selected ringD storage precision.

## Why the recurrence uses Float64

Near the poles, the ring colatitude is close to zero or pi, and its cosine is
close to +1 or -1. Rounding that cosine to Float32 can substantially perturb
the high-ell recurrence. Computing only the seed in Float64 does not prevent
this error. Casting the original ring angle to Float32 also loses information,
particularly near the south pole.

The regression in `test/test_ringd_precision.jl` uses the independent identity
`d^ell_(0,0)(theta) = P_ell(cos(theta))`, evaluated with a 256-bit Legendre
recurrence through ell=1024. It checks both poles, near-pole angles, an
intermediate angle and the equator. It also checks that Float32 storage is
reused and agrees with a single rounding of the Float64 GPU output. The old
Float32 recurrence fails the polar accuracy checks. GPU-free CI skips this
precision test; GPU results must be checked separately.

## Measured diagnostic comparison

The pre-integration comparison ran sequentially on GPU 0 of Penzias (two RTX
A6000 GPUs installed), with CUDA.jl 6.5.1. Actual GPU ringD outputs at eight
colatitudes, selected m/M values and
all ell through 1024 were compared with an independent 384-bit reference.
The largest sampled absolute error decreased from 5.9e-3 to 3.0e-8 when the
recurrence used Float64 and the output was stored in Float32. Retaining a
Float32 cosine while using a Float64 recurrence reproduced the large error.

An end-to-end comparison used nside512, lmax1024, one year at 5 Hz, one detector,
21 skies, a common ideal 46 rpm HWP, and five complete rings including both
poles. The synthetic elliptical Gaussian beam had FWHM 50 arcmin, ellipticity
1.1 and existing m<=30 truncation. Across the 315 sky/Stokes/ring combinations,
the worst relative map RMS difference from Float64 decreased from 0.11% to
0.0060%. The original worst combination improved by about 87 times; the new
worst combination was elsewhere. After warmup, the measured pipelines took
60.55 and 60.78 seconds, with sampled GPU peaks of 15.67 and 15.61 GiB. These
were single measurements, not a statistical timing study.

The five-ring result does not establish a full-sky BB or delta-r error budget.
Residual errors from the remaining Float32 calculations still need scientific
acceptance criteria. The diagnostic evidence is retained on Penzias under
`/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/ringd_mixed_precision_20261206`.

Existing on-the-fly checkpoint source fingerprints change with this numerical
update. Older runs require their original source; use a new output directory
for calculations with the updated recurrence.

## Integration checks

On Penzias, Julia 1.12.6 and CUDA.jl 6.5.1:

- `Pkg.test("Scanvolver")` with GPUs available: 5,720 passing assertions,
  including all 45 new polar accuracy/storage assertions.
- New regression against the old implementation: 14 failures as expected,
  showing that it detects the original problem.
- Float32 no-HWP, ideal-HWP and Fourier-HWP plan-cache/restart checks: 33 pass.
- Float32 ideal-HWP two-GPU parameter planning and restart: 19 pass.
- Precision-specific memory-planning checks: 10 pass.

CUDA.jl 5 was not rerun for this update. The existing compatibility bounds
are unchanged.
