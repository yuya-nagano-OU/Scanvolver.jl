# Validation

## CPU documentation checks

The documentation build (`julia --project=docs docs/make.jl`) runs on a CPU.
It builds the HTML site, checks exported docstring coverage and internal
documentation links, and executes the `jldoctest` examples in
[Getting started](getting_started.md). Those examples prepare nonzero sky/beam
inputs and phase-bearing scan buffers for one and two detectors without calling
GPU convolution. GitHub Actions runs it for every pull request and every push
to `main` (see [Contributing to the docs](contributing.md)); it can also be run
locally.

A successful CPU documentation build confirms those steps. It does not
establish that a GPU convolution example ran.

## GPU example

On a CUDA machine, use the same documentation environment and example source:

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/examples/hwp_workflow.jl /tmp/scanvolver-docs-gpu-check
```

The script checks finite I/Q/U values on every ring, HDF5 readback and agreement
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

GPU ringD recurrences are evaluated in Float64 for both precisions; the
repository note `docs/ringd_precision.md` records the polar accuracy
regression and its independent review. `docs/status.md` lists the review
outcome of every change and what has not been scientifically evaluated.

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
