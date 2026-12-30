# Scanvolver and SBM systematics validation

Use the notebook Julia environment and a Python environment containing the
SBM HWP branch, NumPy, Healpy and h5py. The runs below use Float64
Scanvolver. All outputs are in fresh run directories.

## Fixed absolute pointing

Prepare a shared full-sky pixel-centred scan (nside 8, lmax 12, 24 visits
per pixel), deterministic T/E/B coefficients and a Gaussian co-polar beam.
The two programs use the same crossing-angle convention after the
conversion `psi_SBM = -psi_Scanvolver`. In SBM the absolute-offset direction
parameter is the negative of the azimuth measured from the Scanvolver
optical x axis. Healpy's spin-1 synthesis from positive scalar coefficients
gives the positive covariant gradient, so the scalar eth field is its
negative.

```bash
run=$(mktemp -d)
python validation/systematics/compare_pointing_sbm.py prepare "$run"
julia --project=notebook validation/systematics/fixed_pointing.jl "$run"
python validation/systematics/compare_pointing_sbm.py compare "$run" --sbm-source /path/to/SBM
```

The nominal I/Q/U maps agreed to 1.04e-14 maximum absolute error. SBM's
`SignalFields.abs_pointing_field` uses a first-order expansion of the
displacement. Scanvolver rotates the complete optical beam and computes
the finite spherical-harmonic sum. On halving the displacement, the
residual RMS decreases by a factor of four.

| Offset (rad) | Absolute residual RMS | Residual/pointing signal RMS | Relative L2 BB difference |
| ---: | ---: | ---: | ---: |
| 0.004 | 8.25e-6 | 1.112% | 7.12e-4 |
| 0.002 | 2.06e-6 | 0.556% | 3.56e-4 |
| 0.001 | 5.16e-7 | 0.278% | 1.78e-4 |
| 0.0005 | 1.29e-7 | 0.139% | 8.88e-5 |

The test compares difference maps and saves BB spectra in the NPZ
artifacts. Sky amplitudes are synthetic arbitrary units.

## Signal gain error

```bash
run=$(mktemp -d)
julia --project=notebook validation/systematics/test_gain_error.jl "$run"
PYTHONPATH=/path/to/SBM python validation/systematics/compare_gain_sbm.py "$run"
```

The first test checks the fractional gain law and mission clock. The
on-the-fly cases use a general asymmetric polarized beam (lmax 3),
fixed differential gain, a time-dependent single-detector gain, a
time-dependent Q pair with non-ideal five-mode HWP, and a U pair with
ideal HWP, common pointing jitter and independent time-dependent gains.
The oracle computes direct finite Wigner TOD, applies the physical
analyzer gains, and solves the nominal real least-squares system.

| Case | Maximum absolute I/Q/U difference |
| --- | ---: |
| Fixed Q pair, no HWP | 8.83e-15 |
| Time-dependent gain, single detector | 4.55e-14 |
| Time-dependent Q pair, five-mode HWP | 9.05e-15 |
| Same Q pair, full selection, direct moments | 8.99e-15 |
| Time-dependent U pair, ideal HWP, shared pointing jitter | 6.33e-15 |

The SBM comparison uses a noiseless full-sky one-year analytic scan with
a unit temperature monopole, a common axisymmetric beam, 63,115 samples
per analyzer, nside 4, and gain errors +0.013 and −0.009. The monopole
eliminates within-pixel signal variation so SBM's pixel-domain
`SignalFields.diff_gain_field` can be compared without a pixel sampling
approximation. All 192 pixels are valid. Scanvolver and SBM difference
Q/U maps agreed to 9.54e-18 maximum absolute error and BB to 5.93e-21.
The test fixture and NPZ store the exact shared geometry, difference maps
and spectra. A larger-sky comparison with nonconstant T or P would also
include SBM's pixel-centre approximation.

The reference SBM snapshot is commit
1bb1961490a36f932812163fc775979ab5498006. The Julia version used was 1.12.6 with
CUDA.jl 5.11.3 and Falcons 1.1.0.

The plotting helper produces Mollweide Q/U difference and residual maps,
and BB comparison and residual panels from each saved NPZ.

```bash
python validation/systematics/plot_comparison.py "$run/pointing_delta_0.0005.npz" "Fixed absolute pointing"
python validation/systematics/plot_comparison.py "$run/gain_sbm_maps.npz" "Fixed differential gain"
```

The package test suite passed, including 18 new gain configuration and
mission-time tests. The pre-existing CUDA-6-specific test was skipped
under CUDA.jl 5.11.3.

The multi-pair validation passed 25/25 checks after correcting gain
metadata handling on resume. With two distinct gain laws on a shared
beam, the grouped map, individual detector order, resumed checkpoint,
and two-GPU result agreed with direct TOD to a maximum absolute error
of 9.0e-15. The Float32 grouped result differed from the Float64 oracle
by 2.20e-7. The repeated SBM check reproduced the same Q/U and BB errors.

The existing GPU pointing-systematics regression was rerun with the final
gain implementation and passed all 202 checks in one execution, including
coverage, measured beta, Float32, nonideal HWP, resume, and the two-GPU test.

## Actual sample positions versus pixel centres

A full-year analytic LiteBIRD scan (Falcons, 0.02 Hz, 631,152 samples)
uses the same pointing and angle data for both map makers. The common
sky is the earlier Planck CMB realization truncated at lmax 40 and the
beam is a 5-degree Gaussian. The test uses nside 16 and 32 and Float64.
The pointing case uses an ideal HWP and a one-arcminute detector-frame
fixed offset. The gain case uses a Q pair without HWP, with fractional
gain errors +0.001 and −0.001. Every pixel is valid in both resolutions.
The independently generated scan hit counts agree exactly with the GPU
outputs.

```bash
run=$(mktemp -d)
python validation/systematics/compare_subpixel_sbm.py prepare "$run" /path/to/previous/year/inputs.h5
julia --project=notebook validation/systematics/subpixel_scan.jl "$run"
python validation/systematics/compare_subpixel_sbm.py compare "$run" /path/to/SBM
```

Each systematic difference map is the map with the specified systematic
minus its own nominal map. The reported Q/U residual RMS is normalized
by the RMS of the SBM difference map. The BB relative L2 is the L2 norm
of the per-multipole spectrum difference divided by the L2 norm of the
SBM spectrum. The integrated BB power ratio uses the sum of
`(2l+1) C_l^BB` over l=2..40.

| Quantity | nside 16 | nside 32 |
| --- | ---: | ---: |
| RMS distance of samples to pixel centre (arcmin) | 92.64 | 46.35 |
| Pointing Q/U relative difference, centred Scanvolver vs SBM | 0.200% | 0.180% |
| Pointing Q/U relative difference, actual Scanvolver vs SBM | 56.61% | 25.29% |
| Pointing Q/U relative difference, actual vs centred Scanvolver | 56.58% | 25.28% |
| Pointing BB relative L2 difference, actual vs SBM | 47.41% | 19.36% |
| Pointing integrated BB power ratio, actual/SBM | 0.93935 | 1.05242 |
| Gain Q/U relative difference, actual Scanvolver vs SBM | 6.45% | 5.39% |
| Gain BB relative L2 difference, actual vs SBM | 0.733% | 0.462% |
| Gain integrated BB power ratio, actual/SBM | 0.96751 | 0.99121 |

The centred nominal Scanvolver maps match SBM, and an independent real
pair-difference least-squares solve at the pixel centres confirms the
SBM gain maps to 1.5e-16 or better in absolute Q/U. The actual-versus-centred
Scanvolver difference uses the same harmonic physics and nominal
mapmaking angles. The quoted differences are for this scan, sky band
limit, beam, and coarse resolution. Changing nside also changes the
number and angular distribution of samples per pixel.

The run writes the summary `subpixel_comparison.json`, per-resolution
difference maps and a BB NPZ.

### Full-sky nside 512 extension (2026-12-22)

The same lmax 40 CMB sky, 5-degree Gaussian beam, one-arcminute fixed
pointing offset and 0.2% differential gain were used. The sample rate was
increased to 5 Hz for the same one-year scan, giving 157,788,000 samples
and all 3,145,728 pixels valid. The minimum/median hit counts were 5/48.
This resolution comparison keeps the previous sky and beam and changes
the scan sampling density to accommodate the higher pixel count.

The two A6000 GPUs independently ran the pointing and gain cases.
The SBM reference uses only nine necessary cross-link modes from the
identical GPU-observation geometry. The reference uses SBM SignalFields
and covariance construction and the identical mapmaking linear system
solved in batches. The batched calculation was validated against the
earlier nside 32 SBM result. Pixel hit counts agree exactly. Normalized
polarization moments agree to less than 7e-16.

| Quantity | nside 512 |
| --- | ---: |
| Pointing Q/U residual RMS | 4.1885e-4 |
| Pointing Q/U relative RMS | 1.16314% |
| Pointing BB relative L2 | 0.81065% |
| Pointing total BB ratio, actual/SBM (ell 2–40) | 1.00064445 |
| Gain Q/U residual RMS | 7.6474e-5 |
| Gain Q/U relative RMS | 0.31525% |
| Gain BB relative L2 | 0.0013551% |
| Gain total BB ratio, actual/SBM (ell 2–40) | 0.99995645 |

The pointing comparison includes the finite-rotation vs first-order
SBM approximation as well as the within-pixel effect. The absolute
reference pointing Q/U RMS is 0.0360103, and the absolute gain
reference Q/U RMS is 0.0242584. These are in the input sky's units.
There is no sky mask. The Wigner plan used measured beta_max
0.0023386292 rad, kappa=6, beta_order=8 and an absolute analytic
Wigner tolerance of 1e-10.

Measured raw wall times (including compilation and setup) were 435.1 s
for the pointing nominal case, 390.8 s for the pointing error case,
311.7 s for the gain nominal case, and 498.7 s for the differential gain
case. Each pair of runs was sequential while the two pairs ran in parallel.

```bash
# Prepare fixture.h5 and inputs/ with compare_subpixel_sbm.py prepare.
julia --project=notebook validation/systematics/subpixel_highres.jl "$run" crosslinks
julia --project=notebook validation/systematics/subpixel_highres.jl "$run" pointing
julia --project=notebook validation/systematics/subpixel_highres.jl "$run" gain
python validation/systematics/compare_subpixel_highres.py "$run" /path/to/SBM
```

The run directory holds the maps, coverage, SBM reference fields, JSON,
comparisons and plots.

### 30 arcmin, lmax 1200, nside 512 (2026-12-22)

The input uses the same l<=128 CMB realization as the previous test,
with l=129..1200 taken from the stored independent Planck r=0 CMB
seed-0 realization. The circular Gaussian FWHM is 30 arcmin, bnmax=2.
The year-long 5 Hz scan and reference cross-links are unchanged
(157,788,000 samples; all 3,145,728 pixels valid). The fixed pointing
error is 1 arcmin and the pair gain difference is 0.2%. The gain
calculation uses a Q pair without HWP as in the preceding
comparison.

The complete independent Gaussian TOD maps use the band-limited
smoothed scalar and spin-2 sky synthesized at each actual pointing
with DUCC synthesis_general (epsilon=1e-11), including the finite
rigid pointing rotation and nominal mapmaking weights. A streamed
CPU Falcons reference uses the same physical scan. As a controlled
comparison the pointing directions can be moved to the nominal
pixel centres while retaining the same nominal detector and HWP
angles. No full pointing time stream is stored.

The method reproduces all four previous nside32/lmax40 production
Scanvolver maps to max absolute 1.54e-10. At lmax1200 the committed
equatorial production blocks agree with the direct Gaussian maps:
pointing max abs 6.35e-7 (relative IQU RMS 1.03e-9), gain max abs
9.53e-8 (relative IQU RMS 1.37e-10). A later read-only cross-check of
62,274 pointing and 76,656 gain pixels gave Q/U residual RMS divided
by the systematic Q/U RMS of 1.00e-7 and 1.35e-8, respectively.
All hit counts agree. The full general-beam Scanvolver production
calculations completed on 2026-12-23. The full-sky pointing and gain
difference Q/U relative RMS discrepancies against the independent
Gaussian TOD are respectively 3.14e-9 and 4.85e-10.

| Relative comparison | Pointing Q/U RMS | Pointing BB L2 (ell 2–1200) | Gain Q/U RMS | Gain BB L2 (ell 2–1200) |
| --- | ---: | ---: | ---: | ---: |
| Actual positions vs SBM | 12.368% | 2.552% | 3.813% | 0.02920% |
| Centred positions vs SBM | 1.8466% | 0.16117% | 1.64e-11 (fraction) | 1.99e-12 (fraction) |
| Actual vs exact centred | 12.231% | 2.590% | 3.813% | 0.02920% |

For ell=2–200 the actual/SBM BB L2 difference is 4.953% for pointing
and 0.02893% for gain. The total BB power ratios in this band are
1.03987 and 0.997379. For ell=2–1200 the total power ratios are
0.998666 and 0.995398. The relative spectral L2 difference and total
power ratio are different statistics. The exact centred control
separates the first-order SBM pointing approximation from the
within-pixel effect at this beam scale.

The actual-position Gaussian independent TOD computation completed
in 116.8 s after the synthesis convention check. The full general-beam
production jobs, one per GPU, use the checkpointed pilot block and
auto-selected Wigner orders (pointing kappa=15, beta_order=12,
measured beta_max=0.0023386292 rad). The production memory plans reserve
36 GiB per GPU and the representative pilot calls took 87.8 s for
pointing and 60.6 s for gain, including initialization/prepass. Both production jobs and the persistent comparison process completed
successfully; the full maps and comparison plots are available in the
persistent run directory.

The run directory contains:

- Inputs and shared scan provenance: `inputs_provenance.json`.
- Independent actual/centred results: `direct_gaussian_comparison.json`,
  `direct_centered_gaussian_comparison.json`,
  `subpixel_decomposition.json`.
- Production validation: `pilot_committed_maps.h5`,
  `production_committed_crosscheck.json`.
- Production progress: `production_pointing.log`, `production_gain.log`;
  exit markers `production_pointing.exit`, `production_gain.exit`.
- Full production comparison on completion: `subpixel_comparison.json`
  and `production_comparison.log`.

The scripts are `prepare_30arcmin_sbm.py`, `subpixel_highres.jl`,
`compare_subpixel_highres.py`, `stream_gaussian_pointings.jl`, and
`gaussian_tod_oracle.py`. The latter has a `--centered` switch.

### I-to-P leakage and 2x2/3x3 estimators

The 30-arcmin test was repeated using intensity only on the same
actual and pixel-centred trajectories, with no input polarization.
Define v=(cos chi,sin chi), mu=<v>, S=<v v^T>, and d as the
intensity signal in the stream being fit. The normalized estimators
are p2=S^{-1}<v d> and
p3=(S-mu mu^T)^{-1}(<v d>-mu<d>). A pixel-constant d is fitted
exactly by the 3x3 intercept and projects into p2 when mu is nonzero.
Actual samples have an intra-pixel covariance of v and intensity.
The public SBM differential-gain 2x2/3x3 fields and absolute pointing
3x3 first-order fields were checked against these equations.

All 3,145,728 pixels satisfy the required conditioning for the
ideal-HWP single-detector fits. The scalar-nuisance 3x3 fit of the
no-HWP pair difference excludes four pixels using rcond>0.001;
all gain comparisons use that common mask.

| T-only signal and fit | Actual Q/U RMS | SBM/pixel-centre Q/U RMS | Actual BB variance ell=2..200 | SBM/pixel-centre BB variance ell=2..200 |
| --- | ---: | ---: | ---: | ---: |
| Nominal intensity, 3x3 | 1.62612 | 0 | 0.0301826 | 0 |
| Nominal intensity, 2x2 without I subtraction | 27.7039 | 27.7356 | 1.60785 | 1.57088 |
| Fixed pointing difference, 3x3 | 0.729973 | 0.732441 | 0.00327379 | 0.00314806 |
| Fixed pointing difference, restricted 2x2 | 0.728074 | 0.730549 | 0.00300817 | 0.00287602 |
| Differential gain, 3x3 with nuisance intercept | 0.00170457 | 0 | 2.90766e-8 | 0 |
| Differential gain, 2x2 pair difference | 0.0411010 | 0.0411908 | 0.000907272 | 0.000909656 |

The nominal actual 2x2 after subtracting the pixel-centred T has
Q/U RMS 1.57715, illustrating the importance of the treatment of
intensity. At fixed estimator dimension the direction of the
SBM-centred approximation error depends on the signal and the
multipole range. For example, the 3x3 fixed pointing difference
has a slightly higher centre-SBM Q/U RMS, while the ell<=200 BB
power is about 3.8% lower. A matched physical pair whose joint
normal matrix has vanishing spin-2 sum is equivalent to a 2x2
polarization fit of the pair difference. The 3x3 fit of the
difference instead includes a scalar leakage nuisance component.

Reproduction:
```bash
python validation/systematics/i2p_estimators.py "$run" /path/to/SBM
python validation/systematics/plot_i2p_estimators.py "$run"
```

Artifacts in the 30-arcmin run directory include
`i2p_estimators_comparison.json`, `i2p_estimators_maps.h5`,
`i2p_tod_rhs.h5`, and `i2p_estimators_bb.png`.


### Numerical and scientific review follow-up

The gain GPU validation additionally checks no-HWP Upair with differential
gain, a common-only pair, an independent Falcons time array, mixed nominal
and gain-bearing trajectories, direct gain delta output, parallel
checkpoint/resume and Float32 cancellation against direct Wigner TOD.
It compares independently planned and shared-reference pointing differences
at Wigner tolerances 1e-5, 1e-8 and 1e-10.

To compare gain delta precision on the 30-arcmin production fixture:

```bash
julia --project=notebook validation/systematics/test_gain_delta_highres.jl "$run" "$new_output"
```

To repeat the temperature-only SBM sensitivity study using three complete
sky realizations (packed T/E/B arrays with the same convention as the fixture):

```bash
python validation/systematics/sbm_pointing_sensitivity.py "$run" "$new_output" seed0.npy seed1.npy seed2.npy
```

Exact Gaussian synthesis at actual sample positions is compared against
the validated SBM first-order temperature-only centre identity. The
10-Hz scan is decimated to 5 and 2.5 Hz, using a common valid-pixel mask.
The 5-Hz case also varies the displacement direction, CMB realization,
and displacement amplitude. The JSON and NPZ record BB transfer,
residual spectra, nominal/perturbation cross power, the total spectrum
including that cross term, and the stitched-input continuity diagnostic.
Results are specific to these simulated scans and skies.

The follow-up run on 2026-12-23 used nside512, lmax1200, the 30-arcmin
beam, and 3,145,718 common valid pixels (10 masked at 2.5 Hz).
The table gives the exact actual-position to first-order SBM BB power
ratio over ell=2..200, with temperature-only skies:

| Case | 2x2 | 3x3 |
| --- | ---: | ---: |
| 2.5 Hz, seed0 | 1.030171 | 1.026770 |
| 5 Hz, seed0 | 1.046640 | 1.040324 |
| 10 Hz, seed0 | 1.051362 | 1.044537 |
| 5 Hz, direction 2 | 1.065847 | 1.063893 |
| 5 Hz, direction 3 | 1.041432 | 1.038973 |
| 5 Hz, seed1 | 1.043961 | 1.039735 |
| 5 Hz, seed2 | 1.048436 | 1.043085 |
| 5 Hz, half displacement | 1.046359 | 1.041152 |

For the 3x3 density series, the full-band residual BB variance is
0.005924, 0.003896 and 0.003472 at median hits 24, 48 and 96.
The decreasing residual variance does not follow a 1/N law on this
nested trajectory. Over ell=2..200 the transfer increases from 0.9896
to 1.0092, while the actual-to-SBM power ratio rises. Over the full
ell=2..1200 band the ratios are below unity in these eight cases.
The 3x3 exact-centred to first-order relative Q/U residual falls
from 1.8104% at 1 arcmin to 0.9048% at 0.5 arcmin, consistent with
a second-order absolute truncation error.

The independently streamed normal moments in the Gaussian oracle
match the stored GPU h2, h4 and pair h4 to maximum absolute errors
3.81e-9, 7.56e-9 and 6.86e-9. The production difference-map relative
Q/U RMS discrepancies with this independently measured normal matrix
are 2.87e-9 (pointing) and 4.85e-10 (gain).

In the follow-up run directory, the independent density/sky/direction results, per-ell spectra and
plot are under `sbm_sensitivity/`, with the source continuity
diagnostic in `sky_boundary_teb.json`.

The 143 small GPU review checks and the additional 7 checks combining
direct gain delta, Fourier HWP and pointing jitter passed, including
shared reference planning/resume/two-GPU merge. The combined HWP
case agreed with direct Wigner TOD to 7.81e-17. The existing 202
GPU pointing-systematics checks and Pkg.test also passed (one
existing skipped test in the package tests). The pointing difference relative RMS
against direct Wigner TOD was:

| Wigner element atol | Independent plans | Common measured plan |
| --- | ---: | ---: |
| 1e-5 | 5.32136e-4 | 1.89744e-5 |
| 1e-8 | 8.51706e-7 | 3.93104e-8 |
| 1e-10 | 7.20227e-10 | 4.09655e-11 |

The new measured interval includes the maximum over both the nominal
and perturbed attitudes, including when a displacement reduces beta.
In the small Float32 gain fixture the direct delta error RMS was
4.86e-13, versus 3.50e-8 for two-run subtraction.

At nside512/lmax1200, ring 1024 (2,048 pixels), the Float32 gain delta
relative Q/U RMS error against the completed Float64 maps was
5.27e-7 for direct output and 1.69e-5 for subtraction (32x
improvement). The pure differential output built 76 operators,
compared with 152 for the full differential signal, and the nominal
run built 76. The wall times in this fixture include differing
compilation times. The old 17ccd1d nominal maps were reproduced
using hash-verified inputs with maximum absolute difference 5.42e-14.

## Polarization-angle error versus SBM

The static analyzer offset rotates the physical input beam E/B
coefficients before HWP mixing, using the nominal scan and mapmaking
normal matrix. The pair members share the same offset. The GPU
prepared-beam cache distinguishes the angle as well as the beam index.
The direct delta output analytically forms the beam difference from
the nominal response to avoid Float32 subtraction of full maps.

The arbitrary-beam direct Wigner fixture is shared with the gain test.
Run the targeted angle validation with:

```bash
julia --project=notebook validation/systematics/test_polarization_angle_error.jl "$new_output"
```

The dedicated unit and GPU checks cover single analyzers, Q/U pairs,
ideal and Fourier HWP, combined pointing and gain errors, grouped
detectors with different angles, checkpoint resume, two-GPU merge,
and a very small Float32 angle delta. The physical analyzer angle
is held fixed throughout the scan.

For the SBM comparison we use the prior 30-arcmin Gaussian fixture and
the same nside512, 5-Hz full-year trajectory. Generate an E-only sky
at lmax40 and lmax1200, then use SBM's public spin-field coupling and
normal-matrix construction with the exact spin-2 angle perturbation.
The independent Gaussian TOD streams the actual sample positions,
accumulating the crosslinks independently. SBM's centred solution is
checked against the analytical rotated polarization field.

```bash
python validation/systematics/prepare_polarization_angle_sbm.py "$previous_30arcmin_run" "$new_output"
python validation/systematics/compare_polarization_angle_sbm.py "$new_output/lmax1200" "$new_output/lmax1200/oracle" /path/to/SBM
julia --project=notebook validation/systematics/run_polarization_angle_sbm.jl "$new_output/lmax1200" "$new_output/lmax1200/gpu_hwp" hwp 0
python validation/systematics/check_polarization_angle_gpu.py "$new_output/lmax1200/gpu_hwp" "$new_output/lmax1200/oracle" hwp
```

The default offset is +0.5 degrees, adjustable on the comparison scripts.
The high-cutoff GPU check commits equatorial ring 1024 (2,048 pixels);
the lmax40 setting runs all nside512 pixels through the general GPU path.
The two modes are a single ideal-HWP detector (3x3 IQU fit) and a
no-HWP matched Q pair (2x2 polarization fit).

The lmax1200 independent TOD and SBM comparison gives:

| Mode | Q/U residual relative RMS | BB actual/SBM ell 2–200 | BB actual/SBM ell 2–1200 | GPU vs TOD relative RMS on equatorial ring |
| --- | ---: | ---: | ---: | ---: |
| Ideal HWP | 4.5910% | 0.994921 | 0.969957 | 3.964e-10 |
| Q pair without HWP | 4.3931% | 0.994962 | 0.969953 | 4.144e-10 |

At ell=601–1200 the integrated BB ratios are respectively 0.899691
and 0.893975. The perfectly centred E-only leakage satisfies
`C_BB/C_EE = sin²(2δ)`, approximately 3.04586e-4 at 0.5 degrees,
as also recovered by the SBM calculation. These ratios describe this
sky and scan, with no general claim about other systematic errors.

The comparison JSON, NPZ, HDF5 maps and figures of the 2026-12-23 run are in
its `science/` directory.

At lmax40, both general GPU runs covered all 3,145,728 pixels. The
ideal-HWP Q/U relative RMS discrepancy against the independent TOD
was 2.804e-11, and the Q pair was 2.835e-11. Their actual/SBM Q/U
relative residuals were respectively 0.22961% and 0.21811%;
full-band BB ratios 0.999889 and 0.999904. The 72-block wall times
were 433.6 s and 290.5 s, including setup, independent coverage
prepass and compilation.

The angle unit tests and 106 arbitrary-beam GPU checks passed. For an
angle of 1e-7 rad the Float32 direct delta relative error was
6.285e-7 compared with 6.735 for two full-map subtraction.
The full package tests passed (one existing skipped test).

The final input-coefficient type tests passed (16 assertions total),
and the 150 existing GPU gain and shared-pointing-plan assertions
passed after the angle-beam cache and HWP changes.

## Random pointing jitter versus SBM

The comparison uses SBM `maika/random-pointing` at commit
`a63adb25cde9c745b7db0437754353e0550a139c` (SBM 0.5.0):
`pointing_jitter_covariance` calculates the first-order pixel
covariance of independent isotropic Gaussian sample displacements,
and `pointing_jitter_maps` draws map amplitudes. The first-order
model omits the second-order mean smoothing. The covariance is
compared with the exact circular-beam Scanvolver sample displacement,
using the same Philox stream as its GPU path. A centre-linear control
uses the identical sample offsets. One antithetic +/- seed separates
the even-order contribution.

The same nominal data and offsets are used with Basis.qu and Basis.iqu
for each signal. A single ideal-HWP intensity-only detector probes I-to-P
leakage even with a restricted 2x2 fit; a matched co-pointed pair's
physical difference has a polarization-only response. The 3x3 fit of
that pair-difference stream is the nuisance-intercept alternative.
The combined I+P single detector is also evaluated. For paired 2x2/3x3
SBM draws, projection of the 3x3 covariance to the 2x2 fit agrees with
the public 2x2 covariance to relative precision 3.6e-15 or better.

Reproduce the run (Python environment with SBM 0.5.0 dependencies):

```bash
python validation/systematics/prepare_random_pointing_sbm.py "$previous_30arcmin_run" "$run" /path/to/SBM
julia --project=notebook validation/systematics/run_random_pointing_sbm.jl "$run" hmaps 0
python validation/systematics/random_pointing_tod.py "$run" /path/to/SBM --sigma-arcsec 10
python validation/systematics/analyse_random_pointing_sbm.py "$run" /path/to/SBM --stage predict
python validation/systematics/analyse_random_pointing_sbm.py "$run" /path/to/SBM --stage compare
julia --project=notebook validation/systematics/run_random_pointing_sbm.jl "$run" nominal 1 40
julia --project=notebook validation/systematics/run_random_pointing_sbm.jl "$run" jitter 0 40
python validation/systematics/check_random_pointing_gpu.py "$run/lmax40"
python validation/systematics/plot_random_pointing_sbm.py "$run/lmax1200"
```

Use lmax1200 in the GPU runner to compare representative equatorial
ring 1024; append `pair` to run the actual matched Q pair behind
the HWP. The already-computed common normal statistics and weighted
RHS also give both fit dimensions without new scan buffers.
No changes to the main Scanvolver numerical code or to SBM are
required for the comparison.

### Result, 2026-12-23

nside512, 30-arcmin Gaussian beam, 1 year, 5 Hz (157,788,000 samples),
sigma=10 arcsec per axis. Actual high-cutoff (lmax1200) independent harmonic
TOD used four Scanvolver jitter seeds 42–45, and SBM used eight independent
Gaussian map realizations. All 3,145,728 pixels passed the common mask.
The centre derivatives matched exact numerical directional derivatives
at 1.8e-9 relative or better.

| Signal | Fit | Actual/SBM mean BB, ell 2–200 | Actual/SBM mean BB, ell 2–1200 | Exact vs independent SBM map correlation |
| --- | --- | ---: | ---: | ---: |
| Temperature only | 2x2 | 1.002240 | 1.000495 | 0.000286 |
| Temperature only | 3x3 | 1.002904 | 1.000481 | 0.000507 |
| Shared pair difference (P only) | 2x2 | 1.001418 | 1.001134 | 0.001899 |
| Shared pair difference (P only) | 3x3 | 0.999516 | 1.000725 | 0.001793 |
| Single I+P | 2x2 | 0.999935 | 0.999801 | 0.000605 |
| Single I+P | 3x3 | 1.000033 | 0.999674 | 0.000692 |

The high-cutoff temperature-only 3x3/2x2 full-band BB ratio is
1.061841 (exact) and 1.061855 (SBM draws). The covariance predicts
1.061894. The same-seed centre-model to exact TOD Q/U relative RMS
difference is about 15.1% for temperature-only and 23.0% for the
polarization-only case, despite the agreement in ensemble BB.
The even-order component's BB power is about 0.008–0.020% of the
exact jitter power at this sigma. The 2–30 ratios have standard
errors of about 2.4–3.0% from the finite number of realizations;
the full-band ratios agree within about 0.12%.

The generic GPU path was verified at lmax1200 on 2,048 pixels
(relative Q/U RMS discrepancies below 5.1e-9), and at lmax40 over
all 3,145,728 pixels (below 6.4e-9) using seed42. The physical
matched HWP pair on the high-cutoff ring has exactly zero
temperature-only Q/U perturbation, and its polarization-only
2x2 map agrees with independent TOD to 5.01e-9 relative.
The full high-cutoff ensemble comparison uses the GPU-verified
independent Gaussian harmonic TOD, with the generic GPU high-cutoff
check covering the representative ring.

In the result directory, the top-level `result_summary.json` records ratios and standard errors;
`lmax1200/` and `lmax40/` contain `comparison.json`, `spectra.npz`,
`comparison_maps.h5`, and the 12 figures each. The corresponding
GPU comparison, partial or full, is recorded in `gpu_comparison.json`.

For the polarization-only shared-pair case the full-band EE actual/SBM
ratios are 1.008408 (2x2) and 1.007299 (3x3). At ell=201–600 they
are 1.033692 and 1.030323. In the antithetic seed42 calculation,
removing the even-order contribution gives exact odd/centre-linear
EE ratios 0.999868 and 0.999607 in the same band, whereas the full
exact/centre-linear ratios are 1.030876 and 1.028543. This isolates
the mean smoothing contribution omitted by the SBM first-order model.
The corresponding odd/even EE and BB comparison is stored in
`antithetic_ee_bb.json`.

### Beam-width comparison: 12 arcmin (2026-12-23)

Keep the exact sky coefficients, lmax1200, nside512, one-year scan,
10-arcsec per-axis jitter and the previous four/eight realization
ensemble. The 12-arcmin Gaussian beam was calculated from the
same sky and the scan h-maps were reused after configuration and mode
checks. The nominal and perturbed TOD uses actual sample positions.
The general GPU path was rechecked on the same 2,048-pixel ring.

```bash
python validation/systematics/prepare_random_pointing_sbm.py "$previous_30arcmin_run" "$run" /path/to/SBM --fwhm-deg 0.2 --lmax 1200 --reuse-hmaps "$previous_jitter_run"
python validation/systematics/random_pointing_tod.py "$run" /path/to/SBM --sigma-arcsec 10 --lmax 1200
python validation/systematics/analyse_random_pointing_sbm.py "$run" /path/to/SBM --stage predict --lmax 1200
python validation/systematics/analyse_random_pointing_sbm.py "$run" /path/to/SBM --stage compare --lmax 1200
python validation/systematics/compare_random_pointing_beam_widths.py "$previous_jitter_run/lmax1200" "$run/lmax1200"
python validation/systematics/plot_random_pointing_sbm.py "$run/lmax1200"
```

| Signal | Fit | Exact/centre Q/U map residual RMS | BB power, 12/30 arcmin | BB actual/SBM, ell 2–200 | BB actual/SBM, ell 2–1200 |
| --- | --- | ---: | ---: | ---: | ---: |
| Temperature only | 2x2 | 32.14% | 4.0680 | 1.000411 | 1.000029 |
| Temperature only | 3x3 | 32.20% | 4.0665 | 1.001188 | 0.999904 |
| Shared pair difference (P only) | 2x2 | 42.86% | 18.0112 | 0.995327 | 1.000665 |
| Shared pair difference (P only) | 3x3 | 42.97% | 18.0090 | 0.993973 | 1.000407 |
| Single I+P | 2x2 | 32.18% | 4.0789 | 0.999772 | 0.999589 |
| Single I+P | 3x3 | 32.25% | 4.0773 | 0.999867 | 0.999152 |

The same-seed map residual approximately doubles, while the full-band
BB ensemble ratios remain within 0.085% of unity. The 3x3/2x2 actual
BB power ratio is 1.06145–1.06155, versus 1.06158–1.06191 for SBM draws.
For the shared pair, the full-band EE actual/SBM ratio is 1.02237
(2x2) and 1.02091 (3x3). Seed42 odd-only/centre EE is 0.99715 and
0.99726 respectively, indicating that the even-order smoothing
contributes the excess. The low-ell BB ratio uncertainty (ell 2–30)
is about 2.9–3.8% (standard error).

The independent high-cutoff TOD processed 157,788,000 samples in
474.5 s. The nominal/jitter GPU comparison on the equatorial ring
agreed to relative Q/U RMS below 6.3e-9 in all six modes. The actual
co-pointed detector pair's temperature-only Q/U was exactly zero.

The common bandlimit retains the comparison at fixed sky resolution.
For the native sky lmax1535 and the 12-arcmin beam, ell >1200 contains
1.19% of smoothed scalar temperature gradient power and 4.69% of
smoothed polarization gradient power. The native bandwidth is
therefore relevant for further high-resolution studies. These numbers
are diagnostic fractions of gradient power rather than errors on
the reported spectra.

The summary JSON, antithetic EE/BB comparison, beam-bandlimit
diagnostic, and `lmax1200/` spectra, maps, covariance, GPU comparison,
and 15 plots are saved in the result directory. The beam-width comparison plot and
JSON show actual/SBM covariance and actual/same-seed centre ratios.

### Addition of foregrounds at 140 GHz (2026-12-23)

Use the 12-arcmin CMB fixture and add the stored Galactic PySM d1 and
s1 foreground harmonics at 140 GHz, rotated to ecliptic coordinates.
The source files have native lmax1535; truncate to the common lmax1200.
The CMB coefficients, beam, h-maps, scan, and random seeds are identical
to those of the 12-arcmin comparison. A check of the corresponding
402-GHz stored templates against the earlier Galactic uK_CMB PySM
maps at lmax128 gave component ratios within 6.0e-9 of unity.

```bash
python validation/systematics/prepare_random_pointing_foreground.py "$cmb_12arcmin_run" "$run" /path/to/d1/alm_FG_nside512_d1_140GHz.npy /path/to/s1/alm_FG_nside512_s1_140GHz.npy --frequency-ghz 140
python validation/systematics/random_pointing_tod.py "$run" "$run/SBM" --sigma-arcsec 10 --lmax 1200
python validation/systematics/analyse_random_pointing_sbm.py "$run" "$run/SBM" --stage predict --lmax 1200
python validation/systematics/analyse_random_pointing_sbm.py "$run" "$run/SBM" --stage compare --lmax 1200
python validation/systematics/compare_random_pointing_foreground.py "$cmb_12arcmin_run/lmax1200" "$run/lmax1200"
python validation/systematics/plot_random_pointing_sbm.py "$run/lmax1200"
```

| Signal | Fit | Exact/SBM BB, ell 2–200 | Exact/SBM BB, ell 2–1200 | Foreground-added/CMB BB, ell 2–1200 |
| --- | --- | ---: | ---: | ---: |
| Temperature only | 2x2 | 0.92220 +/- 0.04413 | 0.99356 +/- 0.02172 | 3.10658 |
| Temperature only | 3x3 | 0.93849 +/- 0.04762 | 0.99030 +/- 0.02264 | 3.10629 |
| Shared pair difference (P only) | 2x2 | 0.99388 +/- 0.00730 | 1.00158 +/- 0.00085 | 1.13567 |
| Shared pair difference (P only) | 3x3 | 0.99394 +/- 0.00675 | 1.00145 +/- 0.00084 | 1.13592 |
| Single I+P | 2x2 | 0.90190 +/- 0.04735 | 0.97853 +/- 0.02274 | 3.09996 |
| Single I+P | 3x3 | 0.89581 +/- 0.04941 | 0.97911 +/- 0.02311 | 3.09967 |

Uncertainties are ensemble standard errors from four exact TOD and
eight independent SBM map realizations. The temperature-containing
cases have substantially more realization variance with the foreground.
For single I+P, the ratios of paired exact and centre-linear
realizations averaged over seeds are 0.97429 +/- 0.01095 (2x2)
and 0.96251 +/- 0.00765 (3x3) at ell 2–200, and
1.00241 +/- 0.00557 and 0.99878 +/- 0.00669 at ell 2–1200.
These paired results and the independent-ensemble standard errors
are needed when interpreting the lower ell discrepancy.

The exact seed42/centre-linear relative Q/U residual RMS is
30.5–30.7% for temperature-containing signals and 42.0–42.1% for
the shared-pair P-only signal. The Galactic plane (abs(b) < 20 deg)
accounts for 78.2–78.4% of the temperature-containing exact map
variance and about 79.1% of the SBM covariance variance.
With CMB only the corresponding fraction is about 35.6%.
The shared-pair EE exact/SBM full-band ratios are 1.02053 and
1.01925. The antithetic seed42 odd/centre EE ratios are 0.99769
and 0.99764. The even-order smoothing therefore remains relevant.

With the foreground-added native lmax1535 sky, ell >1200 contains
0.79% of temperature gradient power and 4.47% of polarization
gradient power after convolution with the 12-arcmin Gaussian.
The figures and spectra use the common lmax1200.

The full TOD processed 157,788,000 samples in 465.4 s.
On the same equatorial 2,048-pixel ring, the six general GPU
comparisons agree with the independent TOD to relative Q/U RMS
below 6.3e-9. The physical co-pointed detector pair has exactly
zero temperature-only Q/U.

In the result directory, `result_summary.json` includes the foreground comparison,
GPU comparison, provenance and bandlimit diagnostic.
The `lmax1200/foreground_comparison.json` includes separate
power ratios and Galactic-region map statistics. The maps and
spectra are saved as in the previous experiment, with 15 figures.

### Addition of foregrounds at 402 GHz (2026-12-23)

The 12-arcmin beam, nside512, lmax1200, one-year 5-Hz scan,
10-arcsec independent per-axis jitter and random seeds are unchanged.
Use the same foreground preparation with the 402-GHz d1 and s1 files
and `--frequency-ghz 402`. The full finite-offset TOD took 482.3 s
for 157,788,000 samples. The general GPU ring comparison has
relative Q/U RMS discrepancies below 6.6e-9 in all six modes;
the physical common-offset HWP pair has exactly zero temperature-only Q/U.

| Signal | Fit | Exact/SBM BB, ell 2–200 | Exact/SBM BB, ell 2–1200 |
| --- | --- | ---: | ---: |
| Temperature only | 2x2 | 0.84568 +/- 0.07670 | 0.98415 +/- 0.03841 |
| Temperature only | 3x3 | 0.87470 +/- 0.08426 | 0.98013 +/- 0.04083 |
| Shared pair difference (P only) | 2x2 | 0.99579 +/- 0.01452 | 1.00655 +/- 0.00227 |
| Shared pair difference (P only) | 3x3 | 0.99400 +/- 0.01630 | 1.00630 +/- 0.00254 |
| Single I+P | 2x2 | 0.81469 +/- 0.08359 | 0.95801 +/- 0.04192 |
| Single I+P | 3x3 | 0.80537 +/- 0.08530 | 0.95862 +/- 0.04283 |

The independent four/eight realization uncertainty is substantially
larger with strongly anisotropic temperature foregrounds. The Galactic
plane (abs(b) < 20 deg) contains 99.7% of temperature-containing
jitter Q/U variance. For the combined signal, the 402/140 GHz
full-band BB power ratio is about 2632. The same-seed exact/centre
linear ratios averaged over the four paired realizations are
0.94220 +/- 0.02102 and 0.92488 +/- 0.01268 at ell 2–200, and
1.00372 +/- 0.01181 and 0.99692 +/- 0.01251 at ell 2–1200
(2x2 and 3x3). These are finite-realization results.

The additional first-order calculation evaluates the analytic
sample-displacement gradients at actual sample positions and
accumulates their independent variances through the nominal Q/U
map estimator. The identical pixel-centre calculation recovers
SBM's variance maps with relative L2 residuals below 2.1e-9.
The resulting expected white EE/BB power ratios for the combined
signal are:

| Sky | 2x2 | 3x3 |
| --- | ---: | ---: |
| CMB only | 1.000033 | 1.000039 |
| CMB + 140 GHz foreground | 0.998522 | 0.998284 |
| CMB + 402 GHz foreground | 0.997235 | 0.996674 |

The first-order ensemble expectation is therefore within 0.34% of
the pixel-centre SBM prediction in these cases. At 402 GHz the shared
pair's finite-offset full-band BB actual/SBM ratio is about 1.0065,
and the antithetic seed's even-order BB fraction is about 0.61–0.64%.
Its odd/centre EE and BB ratios are close to one. The finite-offset
nonlinear terms and finite-realization C_l scatter are relevant in
addition to the position dependence of first-order covariance.

For the combined native lmax1535 sky with a 12-arcmin beam, ell >1200
contains 0.61% of temperature gradient power and 2.75% of
polarization gradient power.

The additional validation commands are:

```bash
python validation/systematics/random_pointing_position_covariance.py "$run" "$run/SBM"
python validation/systematics/compare_random_pointing_frequencies.py "$cmb_12arcmin_run/lmax1200" "$fg140_run/lmax1200" "$run/lmax1200"
```

The first-order covariance was evaluated on each of the CMB, 140-GHz
and 402-GHz runs. The result directory contains the combined summary JSON, direct first-order position
covariance, foreground and frequency comparison JSON, spectra,
GPU verification, representative maps and 18 figures.

## Local-signal method

```bash
run=$(mktemp -d)
julia --project=notebook validation/systematics/test_local_signal.jl "$run"
```

The test compares `convolution.method = "local_signal"` with the operator
method and with the direct Wigner sum of the gain test. It covers every HWP
response, gain and polarization angle errors, Q and U pairs, several detectors
with one or more beams, one seed per sky, several seeds on one sky, split rings,
interrupted and resumed runs, Float32, and the settings that must be rejected.
With two GPUs it also checks a parallel run.

| Case | Maximum difference from the operator method | From the direct sum |
| --- | ---: | ---: |
| No HWP | 4.0e-14 | 3.3e-14 |
| No HWP, detector weight 0.7 | 3.3e-14 | 3.4e-14 |
| Ideal HWP | 5.3e-16 | 7.7e-15 |
| Ideal HWP, no pointing error | 7.1e-16 | 8.8e-15 |
| Fourier HWP | 6.7e-16 | 7.7e-15 |
| Time-dependent gain, no HWP | 2.3e-14 | 3.3e-14 |
| Gain delta, Fourier HWP | 5.4e-17 | 1.6e-16 |
| Polarization angle error, ideal HWP | 6.4e-16 | 7.7e-15 |
| Polarization angle delta, no HWP | 5.0e-17 | 4.6e-17 |
| Q or U pair, no HWP | 3.9e-16 | 7.8e-15 |
| Q pair, different gains, ideal HWP | 5.6e-16 | 7.8e-15 |
| U pair, different gains, Fourier HWP | 4.4e-16 | 7.8e-15 |
| Two detectors, no HWP | 1.6e-15 | 1.1e-14 |
| Three detectors with their own errors, ideal HWP | 7.8e-16 | 8.5e-15 |
| Two U pairs, Fourier HWP | 4.4e-16 | 9.9e-15 |
| Two Q pairs with two polarization angles, ideal HWP | 4.4e-16 | 1.0e-14 |

Full-size checks: nside 512, lmax 1200, one detector, one year at 5 Hz, circular
beam, ideal HWP, Float64, on one RTX A6000.

| Comparison | Pixels | Maximum I/Q/U difference | RMS difference |
| --- | ---: | ---: | ---: |
| Fixed offset, complete operator run | 3,145,728 | 8.0e-12 | 7.7e-14 |
| 10-arcsec jitter, one of three seeds, operator run with that seed | 7,712 | 1.3e-10 | 1.4e-11 |

The second row uses different beta intervals in the two runs, so it is limited
by `pointing_wigner_atol = 1e-10`. Maps of two seeds differ by an RMS of
0.09 to 0.18.

| Run | Wall time |
| --- | ---: |
| One sky, one error | 293 s |
| One sky, three seeds | 285 s |
| Eight skies with eight seeds, scaled from every eighth pixel block | 874 s |

The same check for detector pairs and several detectors used every eighth pixel
block, with 10-arcsec jitter and one sky. Two operator blocks of 2,048 pixels
inside them were compared, and the hits were equal. The full-sky times are scaled
from the measured blocks.

| Detectors | Maximum difference | RMS difference | Full sky |
| --- | ---: | ---: | ---: |
| One Q pair | 2.6e-13 | 4.0e-14 | 270 s |
| Two U pairs, different gains | 3.5e-13 | 4.9e-14 | 282 s |
| Four detectors, one beam | 4.6e-13 | 5.6e-14 | 298 s |
| Two detectors, two polarization angles | 3.4e-13 | 5.6e-14 | 450 s |

Another detector with the same beam adds only its reading. Another beam or
polarization angle repeats the combination of sky and beam.

Asymmetric beams were run over the full sky with the same scan, 10-arcsec jitter
and one sky. Eight operator blocks from the north to the south pole, 11,808 pixels
in total, were compared, and the hits and valid pixels were equal. The weakly
asymmetric beam adds small `n = 0, 1, 2` terms in T, E and B to the circular beam.
The elliptical beam is a Gaussian with axis ratio 1.1 and the geometric mean width
of the circular beam, kept up to `n = 4`.

| Beam | Detectors | `bnmax` | Maximum difference | RMS difference | Full sky | Estimated memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Weakly asymmetric | One detector | 2 | 5.3e-13 | 6.7e-14 | 488 s | 5.98 GiB |
| Elliptical | One Q pair | 4 | 3.4e-13 | 4.0e-14 | 523 s | 6.48 GiB |

These times are measured, not scaled. On every eighth pixel block, the maps of the
Q pair with the elliptical beam differ from those with the circular beam by an RMS
of 0.45 in I and 0.02 in Q and U.
