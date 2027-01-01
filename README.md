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
  in `ComplexF32`. No additional Float64
  ringD buffer is allocated.
- Pointing geometry, psi/HWP demodulation, shared-beam group sums and the
  per-pixel normal-equation statistics remain Float64.
- In the on-the-fly pointing path (`convolve_pointing_to_hdf5`) the stored IQU
  maps and raw RHS are always Float64/ComplexF64, so a Float32 run does not
  halve the output size. The scan-buffer drivers store the element type
  selected by `map_precision` (default: the input precision).

Whether Float32 is accurate enough is a scientific decision for each use; see
[Float32 or Float64](docs/src/man/precision.md) for the measured accuracy.

## Installation

Scanvolver.jl is not registered in Julia's General registry. Install it directly
from GitHub, together with Falcons.jl, which generates the pointings:

```julia
using Pkg
Pkg.add([
    PackageSpec(name="CUDA", version="6.5.1"),
    PackageSpec(url="https://github.com/yusuke-takase/Falcons.jl",
                rev="09087784b3f7aff2085b6e8d221d1c4f53e2ef82"),
    PackageSpec(url="https://github.com/yuya-nagano-OU/Scanvolver.jl"),
])
Pkg.pin("CUDA")
```

The on-the-fly driver accepts only this Falcons revision with CUDA.jl 6.5.1 or
5.11.3. The Falcons calls go through a private bridge pinned to that revision; an
upstream public Falcons API has not been agreed yet.

For development, clone the repository and activate it:

```julia
using Pkg
Pkg.activate("path/to/Scanvolver.jl")
Pkg.instantiate()
```

## Quick start

Describe the scan in a TOML file, put the sky and beam coefficients in
`inputs/sky_alm.h5` and `inputs/beam_alm.h5`, and run:

```julia
using Scanvolver, Falcons, CUDA, TOML
cfg = TOML.parsefile("config.toml")
plan = plan_pointing_convolution(cfg, "inputs")
summary = convolve_pointing_to_hdf5(cfg, "inputs", "output"; plan.options...)
result = read_pointing_hdf5("output/maps.h5")   # result.map: (pixel, I/Q/U, sky)
```

The pointings and relative Euler angles are generated on the GPU, so no pointing
file or scan buffer is needed. Many detectors, each with its own beam and weight,
are combined into one IQU map per input sky, with verified pixel-block
checkpoints. Plan with `devices=[0,1]` for one worker per GPU followed by a
verified merge.

A complete example runs from a checkout on a CUDA machine:

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/examples/on_the_fly.jl /tmp/scanvolver-first-run
```

[Getting started](docs/src/getting_started.md) explains the input files and the
configuration, and [On-the-fly pointing](docs/src/man/gpu_pointing.md) lists every
key. To use pointings you already have, build a scan buffer and call
`convolve_to_hdf5`; see
[Using your own pointings](docs/src/man/scan_buffer.md).

## Matched Q/U detector pairs

Supply one Q+ beam per pair and select `detector_pair`:

```julia
# On-the-fly path: each [[detector]] entry is a base trajectory with its Q+ beam.
cfg["convolution"]["detector_pair"] = "qpair"            # or "upair"

# Scan-buffer drivers: one combined pair map per input Q+ beam.
beam = prepare_blm(cp, qplus_blm; detector_pair=:qpair)   # or :upair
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

- Documentation site: [stable](https://yuya-nagano-ou.github.io/Scanvolver.jl/stable/)
  for the latest release and [dev](https://yuya-nagano-ou.github.io/Scanvolver.jl/dev/)
  for `main`. Sources are in [docs/src](docs/src/index.md); build locally with
  `julia --project=docs docs/make.jl`.
- [Matched Q/U detector pairs](docs/src/man/detector_pairs.md): one Q+ beam and
  one trajectory per pair, shared scan-buffer or GPU on-the-fly execution.
- [On-the-fly pointing](docs/src/man/gpu_pointing.md): the configuration keys,
  planning, checkpoints and several GPUs. The
  [validation README](validation/gpu_pointing_geometry/README.md) covers the
  pinned environment, the memory model and the validation tests.
- [Using your own pointings](docs/src/man/scan_buffer.md): the scan-buffer route
  for existing pointing arrays.
- [Float32 or Float64](docs/src/man/precision.md): what Float32 changes,
  the measured accuracy of both precisions, and how to choose.
- [Rotating HWP convolution](docs/src/man/hwp_convolution.md): Mueller mixing, 0f/2f/4f focal-plane Mueller tables in the form of Patanchon et al., the `2ψ+4η` convention, phase-bearing scans, and V=0 scope.
- [Real Stokes spin reduction](docs/src/man/spin_reduction.md): independent sky modes, real contraction and memory accounting.
- [Instrument systematics](docs/src/man/systematics.md): detector-frame pointing errors, signal gain errors and polarization-angle errors, with nominal mapmaking.
- [Kappa estimation](docs/src/man/kappa_estimation.md): choose a candidate Fourier band
  with `estimate_kappa(; nside, lmax, nmax)` on the CPU (default `ε=1e-5`,
  optionally the sole positional argument), including
  the normalization, endpoint-only scope, and convergence-test caveats.
- [HDF5 convolution and output](docs/src/man/hdf5_output.md): complete calls to
  `convolve_to_hdf5` and `convolve_detector_groups_to_hdf5`, runtime parameter
  defaults and tuning guidance, GPU scheduling, and the output-file schema.
- [Tutorial notebook](notebook/tutorial.ipynb): write the inputs and the
  configuration, convolve a one-year scan with on-the-fly pointing, and plot
  the I/Q/U maps next to the expected smoothed sky. See the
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
v0.3.0 package tests passed all 6,549 assertions. The two-GPU cases of the
HDF5 tests run only with at least two devices and two Julia threads, for
example `Pkg.test(julia_args=["--threads=2"])`. The on-the-fly pointing tests
live in `validation/gpu_pointing_geometry` and run separately (see its README).

The GitHub Actions job uses a CPU-only runner without a functional CUDA device.
A green GitHub Actions run therefore validates the CPU paths and CUDA-less package loading,
not the GPU kernels.

## License

Scanvolver.jl is released under the MIT License. See [`LICENSE`](LICENSE).

The MIT License covers the code in this repository. Two packages that Scanvolver
calls are licensed under the GNU General Public License (GPL). They are not
included here and are installed separately:

| Package | License | Use in Scanvolver |
| --- | --- | --- |
| [Healpix.jl](https://github.com/JuliaAstro/Healpix.jl) | GPL, version 2 or later | Required |
| [Falcons.jl](https://github.com/yusuke-takase/Falcons.jl) | GPL, version 3 | Optional, for on-the-fly pointing |

If you distribute Scanvolver together with these packages, for example in a
container image or a compiled application, the combined work must be distributed
under the GPL (version 3 if it includes Falcons.jl).
