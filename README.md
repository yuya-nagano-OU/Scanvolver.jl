# Scanvolver.jl

[![CI](https://github.com/yuya-nagano-OU/Scanvolver.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/yuya-nagano-OU/Scanvolver.jl/actions/workflows/CI.yml)
[![Docs (dev)](https://img.shields.io/badge/docs-dev-blue.svg)](https://yuya-nagano-ou.github.io/Scanvolver.jl/dev/)

Scanvolver.jl is a Julia package for GPU-accelerated, scan-aware beam
convolution in cosmic microwave background (CMB) sky simulations. It builds
reusable scan-dependent effective kernels and applies them across many sky and
beam realizations without constructing prohibitively large full-sky
intermediate tensors.

The package is under active development. The public API and numerical details
may change before the first stable release.

## Requirements

- Julia 1.12
- CUDA.jl 5 or 6
- An NVIDIA GPU with a functional CUDA setup for convolution routines

The package can be loaded and its CPU preparation/reference routines can be
tested without a GPU. Functions whose names end in `_gpu` and the `*_to_hdf5`
drivers require `CUDA.functional() == true`.

Recorded GPU checks used Julia 1.12.6, CUDA.jl 6.5.1 and, for the on-the-fly
pointing path, Falcons 1.1.0 pinned to URL revision
`09087784b3f7aff2085b6e8d221d1c4f53e2ef82`. CUDA.jl 5 remains within the
compatibility bounds but was not rerun for the latest changes.

## Precision

`precision=Float32` selects a compute precision, not a storage precision:

- Scan moments, beam operators and harmonic contractions use Float32.
- GPU ringD angles, trigonometric functions, seeds and recurrences are always
  evaluated in Float64; a Float32 run rounds once when storing the ringD buffer
  in `ComplexF32` ([details](docs/ringd_precision.md)). No additional Float64
  ringD buffer is allocated.
- Pointing geometry, psi/HWP demodulation, shared-beam group sums and the
  per-pixel normal-equation statistics remain Float64.
- In the on-the-fly pointing path (`convolve_pointing_to_hdf5`) the stored IQU
  maps and raw RHS are always Float64/ComplexF64, so a Float32 run does not
  halve the output size. The scan-buffer drivers store the element type
  selected by `map_precision` (default: the input precision).

Whether Float32 is accurate enough is a scientific decision for each use; see
the [scientific accuracy status](docs/status.md#scientific-accuracy-status).

## Installation

Scanvolver.jl is not registered in Julia's General registry. Install it directly
from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/yuya-nagano-OU/Scanvolver.jl")
```

For development, clone the repository and activate it:

```julia
using Pkg
Pkg.activate("path/to/Scanvolver.jl")
Pkg.instantiate()
```

## Quick start: prepare harmonic inputs

The following CPU-only example constructs a convolution configuration and
prepares one sky and one beam from HEALPix/healpy packed non-negative-mode
coefficients. The three rows are interpreted as `(T, E, B)`.

```julia
using Scanvolver

lmax = 8
ncoeff = (lmax + 1) * (lmax + 2) ÷ 2

cp = ConvolutionParams(
    nside_output=4,
    lstart=0,
    lstop=lmax,
    lmax=lmax,
    numofsky=1,
    numofbeam=1,
    bnmax=2,
    κ=4,
)

alm_teb = zeros(ComplexF64, 3, ncoeff)
blm_teb = zeros(ComplexF64, 3, ncoeff)

prepared_alm = prepare_alm(cp, alm_teb)
prepared_blm = prepare_blm(cp, blm_teb)
```

Full-sky convolution is `convolve_to_hdf5`: it takes the configuration, a
pixel-ordered scan buffer and the prepared skies and beams, convolves every
ring on one or more GPUs, and writes the `(I, Q, U)` maps of every sky and beam
to an HDF5 file ring by ring.

## GPU on-the-fly pointing (Falcons extension)

`using Scanvolver, Falcons` loads `ScanvolverFalconsExt`. It generates
pointings and relative Euler angles on the GPU, accumulates raw scan moments,
combines many detectors with their own beams and weights, and writes one
combined IQU map per input sky with verified pixel-block checkpoints:

```julia
using Scanvolver, Falcons, TOML
cfg = TOML.parsefile("config.toml")
plan = plan_pointing_convolution(cfg, harmonic_input_dir; device=0)
summary = convolve_pointing_to_hdf5(cfg, harmonic_input_dir, new_output_dir;
    plan.options...)
```

Use `devices=[0,1]` for one worker per GPU followed by a verified merge.
Setup, configuration keys, memory planning, resume and the validation tests
are described in [the GPU pointing README](validation/gpu_pointing_geometry/README.md).
The Falcons calls go through a private bridge pinned to the revision above;
an upstream public Falcons API has not been agreed yet.

## Matched Q/U detector pairs

Supply one Q+ beam per pair and select `detector_pair`:

```julia
# Scan-buffer drivers: one combined pair map per input Q+ beam.
beam = prepare_blm(cp, qplus_blm; detector_pair=:qpair)   # or :upair

# On-the-fly path: each [[detector]] entry is a base trajectory with its Q+ beam.
cfg["convolution"]["detector_pair"] = "qpair"            # or "upair"
```

The default is `:none` / `"none"`, the unchanged single-analyzer behaviour.
`qpair` forms Q+/Q- (analyzers at 0/90 degrees) and `upair` U+/U- (45/135)
from the TEB beam before any HWP mixing: Q+=(T,E,B), Q-=(T,-E,-B),
U+=(T,-B,E), U-=(T,B,-E). Only the polarization response rotates; the
intensity beam shape and ellipse orientation stay common. In the on-the-fly
path the intensity and polarization parts are prepared separately before the
HWP, so a common intensity signal is not subtracted after rounding. The
scan-buffer drivers instead build the two analyzer beams (I+P and I-P) and
combine their accumulators in the working precision; Float32 BB has not been
measured for that path.

In the on-the-fly output, `hits` and the per-detector diagnostics count each
base-trajectory sample once, while `weight_sum`, the normal-equation
statistics, the RHS and the IQU map include both analyzers (a unit-weight
pair has `weight_sum` equal to twice its hits). Several trajectories in pair
mode are map-made jointly; two trajectories give four analyzers.
See [detector pairs](docs/src/man/detector_pairs.md) and
[HDF5 output](docs/src/man/hdf5_output.md#matched-q-or-u-pairs-from-one-beam).

## Documentation

- [Status](docs/status.md): review outcome of each change, recorded
  environment, and what has and has not been scientifically evaluated.
- [Documentation site (dev)](https://yuya-nagano-ou.github.io/Scanvolver.jl/dev/):
  the Documenter site built from `main`; `stable/` appears with the first tagged
  release. Sources are in [docs/src](docs/src/index.md); build locally with
  `julia --project=docs docs/make.jl`.
- [Matched Q/U detector pairs](docs/src/man/detector_pairs.md): one Q+ beam and
  one trajectory per pair, shared scan-buffer or GPU on-the-fly execution.
- [GPU on-the-fly pointing](validation/gpu_pointing_geometry/README.md):
  Falcons-driven pointing generation, multi-detector combination, planning,
  checkpoints, multi-GPU merge and the validation tests.
- [GPU ringD precision](docs/ringd_precision.md): Float64 recurrence with
  Float32 storage, polar accuracy regression and measured map differences.
- [Matched-pair full-sky BB, Float32 versus Float64](docs/science_pair_bb_20261210.md):
  C_l^BB and delta r for CMB and 402 GHz foreground, with HWP, single-detector
  and two-pair controls, on the on-the-fly path with both analyzers built from
  one beam. It shows where Float32 can be considered; no adoption decision.
- [Pair two-GPU checks and practical-size cost](docs/detector_pair_parallel_performance_20261210.md):
  merge/resume against one GPU, nside512/lmax1024 timing and memory, and
  recommended planner settings.
- [Rotating HWP convolution](docs/src/man/hwp_convolution.md): Mueller mixing, 0f/2f/4f focal-plane Mueller tables in the form of Patanchon et al., the `2ψ+4η` convention, phase-bearing scans, and V=0 scope.
- [Real Stokes spin reduction](docs/src/man/spin_reduction.md): independent sky modes, real contraction and memory accounting.
- [Instrument systematics](docs/src/man/systematics.md): detector-frame pointing and signal gain errors with nominal mapmaking.
- [Kappa estimation](docs/src/man/kappa_estimation.md): choose a candidate Fourier band
  with `estimate_kappa(; nside, lmax, nmax)` on the CPU (default `ε=1e-5`,
  optionally the sole positional argument), including
  the normalization, endpoint-only scope, and convergence-test caveats.
- [HDF5 convolution and output](docs/src/man/hdf5_output.md): complete calls to
  `convolve_to_hdf5` and `convolve_detector_groups_to_hdf5`, runtime parameter
  defaults and tuning guidance, GPU scheduling, and the output-file schema.
- [Tutorial notebook](notebook/tutorial.ipynb): generate a year of Falcons.jl
  pointings in monthly chunks for a few rings, prepare harmonic inputs, run
  GPU convolution, and read and plot the HDF5 results. See the
  [notebook setup](notebook/README.md) for its environment and GPU requirements.

## Current scope

- Packed harmonic sky and beam preparation
- CPU and GPU scan moments
- CPU-only kappa-band estimation from Wigner-d amplitudes
- Wigner--Chebyshev tables built on the CPU and uploaded to the GPU
- GPU effective-kernel construction and beam application
- Full-sky convolution to HDF5, with beams processed in batches
  (`convolve_to_hdf5`) or combined into detector groups
  (`convolve_detector_groups_to_hdf5`)
- Multi-GPU ring scheduling
- Per-pixel `(I, Q, U)` solve for each ring
- Matched Q/U detector pairs from one Q+ beam (scan-buffer and on-the-fly)
- GPU on-the-fly pointing with many detectors, a common HWP, automatic memory
  planning, checkpoints and two-GPU merge (Falcons extension)

Current limitations:

- Production convolution requires CUDA; CUDA is not an optional dependency in
  this development release.
- Rotating HWP/Mueller convolution supports TEB inputs with V=0; use `prepare_hwp_blm` for HWP runs, with either a rotating matrix (`mueller`) or 0f/2f/4f tables (`mueller_0f`, `mueller_2f`, `mueller_4f`). One table applies to all beams in a call; detector-specific HWP tables are not supported.
- The scan-buffer HDF5 drivers record which rings are complete but do not
  resume an interrupted run; the on-the-fly pointing driver resumes from
  verified pixel-block checkpoints.
- Detector noise is not simulated.
- Julia versions older than 1.12 have not yet been validated.

## Testing

Run the test suite with:

```julia
using Pkg
Pkg.test()
```

GPU tests run when `CUDA.functional()` is true and otherwise skip their GPU
bodies. With two functional RTX A6000 GPUs (Julia 1.12.6, CUDA.jl 6.5.1), the
package tests at `a215b37` passed 5,949 assertions. The two-GPU cases of the
HDF5 tests run only with at least two devices and two Julia threads, for
example `Pkg.test(julia_args=["--threads=2"])`. The on-the-fly pointing tests
live in `validation/gpu_pointing_geometry` and run separately (see its README).

The GitHub Actions job uses a CPU-only runner without a functional CUDA device.
A green GitHub Actions run therefore validates the CPU paths and CUDA-less package loading,
not the GPU kernels.

## License

Scanvolver.jl is released under the MIT License. See [`LICENSE`](LICENSE).
