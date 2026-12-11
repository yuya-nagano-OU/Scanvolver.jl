# Validation

## CPU documentation checks

The documentation workflow runs on a GitHub-hosted CPU runner. It builds the
HTML site, checks exported docstring coverage and internal documentation links,
and executes the `jldoctest` examples in [Getting started](getting_started.md).
Those examples prepare nonzero sky/beam inputs and phase-bearing scan buffers
for one and two detectors without calling GPU convolution.

A green CPU documentation job confirms those steps. It does not establish
that a GPU convolution example ran.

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

The CPU site build and this GPU example were checked on 2026-12-11 with Julia
1.12.6, Documenter 1.20.0 and CUDA.jl 6.6.0. The GPU run used an NVIDIA RTX
A6000; the maximum absolute difference between the individual and grouped
maps was `2.220446049250313e-16`. The CPU build had `CUDA_VISIBLE_DEVICES=""`
and passed the doctests and strict documentation checks.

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
