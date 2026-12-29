# Scanvolver.jl

Scanvolver performs GPU-accelerated beam convolution for CMB simulations,
including a rotating half-wave plate (HWP) with a non-ideal Mueller response.
It reuses scan-dependent operators across sky and beam realizations and writes
I/Q/U maps to HDF5, ring by ring.

You describe the scan in a configuration file, supply harmonic coefficients for
the skies and beams, and get one map per sky. The pointings are generated on the
GPU during the convolution, with [Falcons.jl](https://github.com/yusuke-takase/Falcons.jl):

```julia
using Scanvolver, Falcons, CUDA, TOML

cfg = TOML.parsefile("config.toml")
plan = plan_pointing_convolution(cfg, "inputs")
convolve_pointing_to_hdf5(cfg, "inputs", "output"; plan.options...)
result = read_pointing_hdf5("output/maps.h5")   # result.map: (pixel, I/Q/U, sky)
```

[Getting started](getting_started.md) runs a complete small example. Then read
[On-the-fly pointing](man/gpu_pointing.md) and
[Inputs and conventions](man/inputs.md) before using your own data. Existing
pointing arrays can be used through a [scan buffer](man/scan_buffer.md).

## Requirements

- Julia 1.12 and the package dependencies in `Project.toml`.
- A functional NVIDIA CUDA GPU for production convolution.
- For on-the-fly pointing, the Falcons.jl revision and CUDA.jl version given in
  [Getting started](getting_started.md#Install).
- CPU-only machines can load the package, prepare inputs, run the documentation
  examples marked **CPU**, and build this site.

## What is supported?

- GPU on-the-fly pointing with many detectors, automatic memory planning,
  pixel-block checkpoints and two-GPU merge (with Falcons.jl loaded).
- Your own pointing arrays, through a scan buffer.
- Multiple sky realizations and detector beams, including detector-group maps.
- Matched Q/U detector pairs generated from one Q+ beam.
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
|:---|:---|
| Run a first calculation | [Getting started](getting_started.md) |
| Configure the scan, detectors, memory and GPUs | [On-the-fly pointing](man/gpu_pointing.md) |
| Choose angle conventions and array shapes | [Inputs](man/inputs.md) |
| Supply an HWP Mueller response | [HWP convolution](man/hwp_convolution.md) |
| Use several skies, beams and detectors | [Skies and detectors](man/detectors.md) |
| Simulate Q or U detector pairs from one beam | [Detector pairs](man/detector_pairs.md) |
| Convolve with pointings you already have | [Using your own pointings](man/scan_buffer.md) |
| Choose a scan Fourier band | [Kappa estimation](man/kappa_estimation.md) |
| Choose Float32 or Float64 | [Float32 or Float64](man/precision.md) |
| Read the output files or tune the scan-buffer drivers | [HDF5 output](man/hdf5_output.md) |
| Look up a function | [API reference](api.md) |

Source and issues: [Scanvolver.jl on GitHub](https://github.com/yuya-nagano-OU/Scanvolver.jl).
