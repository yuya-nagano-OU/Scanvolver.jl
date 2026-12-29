# Validation

## CPU documentation checks

The documentation build (`julia --project=docs docs/make.jl`) runs on a CPU.
It builds the HTML site, checks exported docstring coverage and internal
documentation links, and executes the `jldoctest` examples in
[Getting started](getting_started.md) and
[Using your own pointings](man/scan_buffer.md). Those examples write the
on-the-fly input files and prepare phase-bearing scan buffers without calling
GPU convolution. GitHub Actions runs it for every pull request and every push
to `main` (see [Contributing to the docs](contributing.md)); it can also be run
locally.

A successful CPU documentation build confirms those steps. It does not
establish that a GPU convolution example ran.

## GPU examples

On a CUDA machine, use the same documentation environment and example sources:

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/examples/on_the_fly.jl /tmp/scanvolver-docs-gpu-check
julia --project=docs docs/examples/hwp_workflow.jl /tmp/scanvolver-docs-buffer-check
```

`on_the_fly.jl` runs the example of [Getting started](getting_started.md) and
checks that the run is complete and that every pixel is solved. On one RTX A6000
(Julia 1.12.6, CUDA.jl 6.5.1) it took 56 s including compilation. Its map agreed to 2e-13 with [`convolve_to_hdf5`](@ref) run on a
scan buffer of the same Falcons pointings.

`hwp_workflow.jl` checks finite I/Q/U values on every ring, HDF5 readback and agreement
between the ideal-HWP single-detector result and the co-pointed orthogonal
pair's joint result for its controlled, pixel-centred scan. This is a small
workflow smoke check, rather than a test of every Mueller response or a full
mission simulation.

## GPU on-the-fly and detector-pair checks

The on-the-fly pointing tests live in `validation/gpu_pointing_geometry` and
need a CUDA GPU (two for the multi-GPU cases) and the pinned validation
environment described in that directory's README. Matched pairs are checked
against CPU Falcons pointings with independently generated litebird_sim
analyzer beams, for Q and U pairs, Float32/Float64 and every common HWP
response type; `test_detector_pair_parallel.jl` compares one GPU with two GPU
workers plus merge and ordinary resume.

GPU ringD recurrences are evaluated in Float64 for both precisions, and
`test/test_ringd_precision.jl` checks their accuracy near the poles.
[Float32 or Float64](man/precision.md) summarizes the measured accuracy of
both precisions and what has not been evaluated.

## Package tests and science comparisons

Run the package tests separately:

```julia
using Pkg
Pkg.test()
```

GPU test bodies run only with a functional CUDA device. Multi-GPU cases also
need enough devices and Julia threads. The package's existing CI uses a CPU
runner, so CPU and GPU validation should be reported separately.

For comparisons with another convolution tool, record the input coefficients,
Mueller matrix, pointing and HWP conventions, numerical precision, tolerances
and exact source revisions. Distinguish a common pixel-centre comparison from
one using continuous within-pixel pointings. With zero sky V and zero beam V
sensitivity, such a comparison exercises the I/Q/U response; it does not test
V-related Mueller terms. A CMB sky with zero monopole and dipole also needs a
separate low-multipole test for the optional low-ell correction.
