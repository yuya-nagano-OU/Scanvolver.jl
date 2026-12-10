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

The old Float32 path lost accuracy near the poles for two separate reasons,
and each one alone produced polar errors of order 1e-3 at ell=1024:

1. **Angle and cosine rounding.** Near the poles the ring colatitude is close
   to 0 or pi and its cosine is close to +1 or -1. Rounding that cosine (or the
   ring angle itself, particularly near the south pole) to Float32 perturbs the
   high-ell recurrence. Keeping only the cosine in Float32 while running the
   recurrence in Float64 reproduced a 7.3e-3 error.
2. **Float32 recurrence arithmetic.** At theta=0 and theta=pi the cosine and
   the seed are exact in Float32, yet the old Float32 recurrence still differed
   from the Float64 result by 3.1e-3 at ell=1024. The corresponding Float64
   error at theta=0 was 4.5e-12. Their ratio, about 7e8, is close to the ratio
   of the Float32 and Float64 machine epsilons (5.4e8): rounding inside the
   three-term recurrence itself grows near the poles.

Computing only the seed in Float64 fixes neither problem. Evaluating the angle,
trigonometric functions, seed **and** recurrence in Float64 removes both; the
result is rounded to Float32 only once, when stored.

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
colatitudes, selected m/M values (|M| up to 50) and all ell through 1024 were
compared with an independent 384-bit recurrence reference. The largest sampled
absolute error decreased from 5.9e-3 to 3.0e-8 when the recurrence used Float64
and the output was stored in Float32. Retaining a Float32 cosine while using a
Float64 recurrence reproduced the large error (7.3e-3); rounding only the
angle to Float32 gave 1.5e-5. The Float64 output differed from that reference
by at most 1.38e-12 over the same samples.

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

## Independent review (2026-12-08)

An independent review of this change found no code error. Twenty-four
colatitudes were checked (both poles, rings 1-8 and 2040-2047, the polar-cap
boundaries and the equator) with nside512, lmax1024 and Mmax=60:

- Float32 ringD equals a single rounding of the Float64 ringD, bit for bit,
  over entire buffers at all 24 angles. Float64 ringD is bit-identical to the
  previous implementation.
- Against an independent explicit Wigner-d sum evaluated with 3328-bit
  BigFloat (no shared recurrence, seed or scaling), about 2,500 sampled
  (ell, m, M) points per angle gave maximum errors of 7.24e-3 (old Float32),
  2.98e-8 (new Float32) and 1.41e-11 (Float64, at ring 1, ell=1024).
- The Float64 value 1.41e-11 and the 1.38e-12 of the 384-bit comparison above
  come from different sample sets (angles, |M| range and reference) and are
  not directly comparable.
- Remaining Float32 map differences of about 6e-5 (relative RMS) in the
  five-ring comparison are from the other Float32 stages (moments, operators
  and contractions), not from ringD.

The only finding was the incomplete explanation of the polar error, corrected
in the section above. Review scripts are on the published branch
`claude/multidet-small-case-20261201` under
`validation/multidetector_small_case/review_ringd_f64/`.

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
