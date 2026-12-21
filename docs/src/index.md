# Scanvolver.jl

Scanvolver performs GPU-accelerated beam convolution for CMB simulations,
including a rotating half-wave plate (HWP) with a non-ideal Mueller response.
It reuses scan-dependent operators across sky and beam realizations and writes
I/Q/U maps to HDF5, ring by ring.

Start with [Getting started](getting_started.md) for a complete small example.
Then read [Inputs and conventions](man/inputs.md) and
[Skies and detector groups](man/detectors.md) before using your own data.

## Requirements

- Julia 1.12 and the package dependencies in `Project.toml`.
- A functional NVIDIA CUDA GPU for production convolution.
- CPU-only machines can load the package, prepare inputs, run the documentation
  examples marked **CPU**, and build this site.

## What is supported?

- Multiple sky realizations and detector beams, including detector-group maps.
- Matched Q/U detector pairs generated from one Q+ beam.
- GPU on-the-fly pointing with many detectors, automatic memory planning,
  pixel-block checkpoints and two-GPU merge (with Falcons.jl loaded).
- T/E/B harmonic inputs in full HEALPix/healpy packed layout.
- A fixed rotating Mueller matrix or focal-plane 0f/2f/4f response tables.
- Float32 or Float64 computation and one or more CUDA devices.

The HWP implementation assumes zero sky V and zero beam sensitivity to V.
Its effective-beam approximations and optional low-multipole correction are
described in [HWP convolution](man/hwp_convolution.md).
The scan-buffer HDF5 drivers record completed rings but do not resume
interrupted runs; the on-the-fly pointing driver resumes from verified
pixel-block checkpoints. See [Validation](validation.md) for the scope of the
available checks.

## Find a task

| Task | Page |
|---|---|
| Prepare data and run a first calculation | [Getting started](getting_started.md) |
| Choose angle conventions and array shapes | [Inputs](man/inputs.md) |
| Supply an HWP Mueller response | [HWP convolution](man/hwp_convolution.md) |
| Combine detectors before map-making | [Detector groups](man/detectors.md) |
| Simulate Q or U detector pairs from one beam | [Detector pairs](man/detector_pairs.md) |
| Generate pointings on the GPU for many detectors | [GPU on-the-fly pointing](man/gpu_pointing.md) |
| Choose a scan Fourier band | [Kappa estimation](man/kappa_estimation.md) |
| Choose Float32 or Float64 | [Float32 or Float64](man/precision.md) |
| Tune runtime settings or read files | [HDF5 output](man/hdf5_output.md) |
| Look up a function | [API reference](api.md) |

Source and issues: [Scanvolver.jl on GitHub](https://github.com/yuya-nagano-OU/Scanvolver.jl).
