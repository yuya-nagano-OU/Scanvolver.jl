# Matched detector pairs with shared GPU pointing

Use one Q+ beam and one trajectory for each matched detector pair. Select the
pair in the configuration of an [on-the-fly run](gpu_pointing.md):

```julia
cfg["convolution"]["detector_pair"] = "qpair"  # or "upair"; default "none"
plan = plan_pointing_convolution(cfg, inputs)
summary = convolve_pointing_to_hdf5(cfg, inputs, output; plan.options...)
```

Both values of [`convolution.method`](@ref "Convolution method") support pairs.
With a scan buffer, the same physical model is selected during beam preparation;
see [HDF5 output](hdf5_output.md#Matched-Q-or-U-pairs-from-one-beam).

Each `cfg["detector"]` entry specifies a **base trajectory**, using its Q+
beam index. Do not duplicate entries or beam files for the generated partner.
The trajectory's quaternion and the shared HWP angle stay in the base beam
frame. Q+/Q- use offsets 0/90 degrees and U+/U- use 45/135 degrees. Only
the polarization response rotates; the intensity beam and its ellipse do not.
The input Q+ beam must be calibrated to this nominal analyzer frame.

The on-the-fly driver combines all supplied trajectories into its usual
single IQU map per input sky. Each analyzer receives the configured trajectory
weight. This assumes matched intensity beams, equal weights within each pair,
and the existing noiseless calculation. The general explicit-detector route
remains available for beam mismatch. A pair still needs scan-angle/HWP
coverage to determine both Q and U.

## Reuse and arithmetic

This section describes `method = "operator"`. `"local_signal"` uses the same I and
P beams and the same statistics.

Let I be the intensity-only beam and P the polarized part of the Q+ beam,
rotated by 45 degrees for `upair`. The pair beams are I+P and I-P.
Their spin-0 sum uses 2I; the spin-2 sum uses 2P for `qpair`, +2iP for
`upair` without HWP, and -2iP for `upair` with HWP. This follows the existing
nominal phase 2ψ without HWP and 2ψ+4η with HWP, including the analyzer offsets.

Prepare I and P separately **before** applying the common Mueller response.
This keeps common intensity out of the polarization operator without
subtracting two rounded signals. It supports ideal, fixed Mueller and Fourier
HWP models, including `lowell_hwp="full_sum"`. Physical non-ideal HWP leakage
is retained; the nominal map-maker does not calibrate it away.

One input beam hyperslab is read on a cache miss. The paired channels use
the same coverage prepass, GPU trajectory, raw scan moments, beam-independent
kernel, ringD and sky synthesis. The I and P beam applications still take
work. Exactly zero channel/mode components are marked at beam preparation
and skipped during application. With an ideal HWP this uses three beam
applications per l-tile (I: constant, P: cos4/sin4), rather than six.
`summary["counts"]["beam_applications"]` records the actual applications in
the current invocation, separately from the shared `operator_builds` count.
Only one channel's effective-beam tile is resident at a time, so the
existing device-memory bound remains applicable. The planning cost proxy
conservatively counts both beam channels. Prepared CPU beam storage may increase and stays
subject to the existing cache budget.

Channel accumulation uses a dedicated CUDA kernel, without contiguous
CuArray views that retain the effective tile's storage until host GC.

The normal statistics are combined analytically: pair weight = 2wN, h2 sum
= 0, and h4 sum = +2wΣexp(4iχ) for Q pairs or -2wΣexp(4iχ) for U pairs,
where χ=ψ without HWP and χ=ψ+2η with HWP.

## Provenance and sample counts

`hits`, `detector_psi2_sum`, `detector_psi4_sum`, the independent prepass and
`counts.selected_hits` continue to describe **base trajectories**. They count
each generated time sample once. `weight_sum`, `weighted_rhs`, `h2`, `h4`
and the IQU map include both analyzers. Thus a unit-weight pair has total
`weight_sum` twice its base hit count.

HDF5 attributes `detector_pair`, `analyzers_per_trajectory=2` and
`detector_diagnostics_scope` record this distinction. The pair option is part
of config provenance and checkpoint fingerprints; changing it cannot resume
an old run. Pixel-block resume and parallel shard merge keep the same
transaction and sample-verification rules.

## Small regression

```sh
julia -t 2 --project=validation/gpu_pointing_geometry \
  validation/gpu_pointing_geometry/test_detector_pair_pointing.jl \
  /absolute/new/output-directory

# Checks channel indexing and storage release with host GC disabled briefly:
julia --project=validation/gpu_pointing_geometry \
  validation/gpu_pointing_geometry/test_detector_pair_memory.jl \
  /absolute/new/memory-check-directory

# After that test has created its fixtures:
julia --project=validation/gpu_pointing_geometry \
  validation/gpu_pointing_geometry/test_detector_pair_cache.jl \
  /absolute/new/output-directory
```

This uses the independently generated LBS elliptical analyzer beams in
`test/data/detector_pair_lbs.jl`. CPU Falcons pointings plus explicit beam
convolution provide the reference. It checks Q and U pairs, Float32/64,
separate I/P/full skies, all common HWP response types, one beam read,
base-sample counts, grouped trajectories, a four-analyzer reference with
unequal trajectory weights, automatic planning, saved-block resume, and
rejection of a different pair mode on resume. The reference builds HWP tables
independently of the production configuration parser. The package test
`test/test_detector_pair_physics.jl` fixes the U sign against the ordinary
single-detector mapmaker under uniform angular coverage, including a wrong-sign
control. These small regressions do not constitute a full-sky BB/Δr adoption
measurement.
