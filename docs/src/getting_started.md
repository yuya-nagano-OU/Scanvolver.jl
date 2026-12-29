# Getting started

This example convolves one toy sky with one Gaussian beam over a one-year
LiteBIRD-like scan with an ideal half-wave plate (HWP), and reads the I/Q/U map
back. You supply two files of harmonic coefficients and a configuration. The
pointings are generated on the GPU while the convolution runs, so no pointing
file or scan buffer has to be prepared.

The example uses nside 8, lmax 16 and Float64 to stay small. Science
calculations need their own resolution, scan and convergence checks.

If you already have pointings, for example from another simulator, see
[Using your own pointings](man/scan_buffer.md) instead.

## Install

Scanvolver and Falcons.jl, which describes the scan, are installed from GitHub:

```julia
using Pkg
Pkg.add([
    PackageSpec(name="CUDA", version="6.5.1"),
    PackageSpec(url="https://github.com/yusuke-takase/Falcons.jl",
                rev="09087784b3f7aff2085b6e8d221d1c4f53e2ef82"),
    PackageSpec(url="https://github.com/yuya-nagano-OU/Scanvolver.jl"),
])
Pkg.pin("CUDA")
Pkg.add(["HDF5", "TOML"])   # used below to write the inputs and read the configuration
```

The exact versions matter. The on-the-fly driver accepts only this Falcons
revision with CUDA.jl 6.5.1 or 5.11.3, and stops with an error otherwise.

## 1. Write the harmonic inputs (CPU)

Put the sky and beam coefficients in one directory, under these names:

| File | Dataset | Julia axes | h5py axes |
|:---|:---|:---|:---|
| `sky_alm.h5` | `alm_teb` | `(nalm, 3, nsky)` | `(nsky, 3, nalm)` |
| `beam_alm.h5` | `blm_teb` | `(nalm, 3, nbeam)` | `(nbeam, 3, nalm)` |

The three rows are T/E/B, in full healpy packing with
`nalm = (lmax + 1) * (lmax + 2) ÷ 2`. From healpy, the arrays can be stored as
they are:

```python
import h5py, healpy as hp

lmax = 16
alm = hp.map2alm(iqu_map, lmax=lmax, pol=True)   # (3, nalm): T, E, B
with h5py.File("inputs/sky_alm.h5", "x") as f:
    f["alm_teb"] = alm[None]                     # (nsky, 3, nalm)
```

In Julia, transpose each `(3, nalm)` matrix before stacking:

```julia
using HDF5

mkpath("inputs")
h5open("inputs/sky_alm.h5", "cw") do file
    file["alm_teb"] = cat(permutedims(alm_1), permutedims(alm_2); dims=3)
end
```

The example ships a toy sky and beam and a `write_inputs` helper. From a
repository checkout, load them with:

```julia
include("docs/examples/on_the_fly.jl")
using .OnTheFlyExample
```

The site build checks this step without a GPU:

```@meta
DocTestSetup = quote
    using Scanvolver
    using Main.OnTheFlyExample
end
```

```jldoctest
julia> cfg = example_config();

julia> lmax = cfg["harmonics"]["lmax"]
16

julia> size(example_sky(lmax)), size(example_beam(lmax))
((3, 153), (3, 153))

julia> input_dir = write_inputs(mktempdir(), [example_sky(lmax)], [example_beam(lmax)]);

julia> readdir(input_dir)
2-element Vector{String}:
 "beam_alm.h5"
 "sky_alm.h5"
```

## 2. Describe the scan

The scan, the HWP, the detectors and the numerical settings go into one TOML
file. This is the complete configuration of the example,
[docs/examples/on\_the\_fly.toml](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/main/docs/examples/on_the_fly.toml):

```@eval
using Markdown
file = joinpath(dirname(pathof(Main.Scanvolver)), "..", "docs", "examples", "on_the_fly.toml")
Markdown.MD(Markdown.Code("toml", rstrip(read(file, String))))
```

[On-the-fly pointing](man/gpu_pointing.md#Configuration) lists every key.

## 3. Convolve and read the map (GPU)

```julia
using Scanvolver, Falcons, CUDA, TOML

cfg = TOML.parsefile("on_the_fly.toml")
plan = plan_pointing_convolution(cfg, "inputs")
summary = convolve_pointing_to_hdf5(cfg, "inputs", "output"; plan.options...)

result = read_pointing_hdf5("output/maps.h5")
I = result.map[:, 1, 1]      # axes: (pixel, I/Q/U, sky)
Q = result.map[:, 2, 1]
U = result.map[:, 3, 1]
hits = result.hits[:, 1]     # axes: (pixel, detector)
```

- [`plan_pointing_convolution`](@ref) chooses the block and batch sizes that fit
  the GPU memory. It does not run the convolution.
- [`convolve_pointing_to_hdf5`](@ref) writes `maps.h5` and `summary.toml` to the
  output directory, and never overwrites an existing output.
- [`read_pointing_hdf5`](@ref) returns the map in HEALPix RING order, together
  with the hit counts and the map-making statistics. Unobserved pixels, and
  pixels without enough polarization angles, are `NaN`.

## Run the complete example

[docs/examples/on\_the\_fly.jl](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/main/docs/examples/on_the_fly.jl)
contains all of the steps above. On a CUDA machine, choose a new directory:

```sh
git clone https://github.com/yuya-nagano-OU/Scanvolver.jl
cd Scanvolver.jl
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/examples/on_the_fly.jl /tmp/scanvolver-first-run
```

It processes 3,153,600 samples and checks that all 768 pixels are solved. The
toy sky has a unit monopole, so the printed mean of I is close to 1.

The [tutorial notebook](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/main/notebook/tutorial.ipynb)
goes through the same steps at nside 32 with a random sky, plots the maps, and
compares them with the expected smoothed sky. Its
[README](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/main/notebook/README.md)
describes the setup.

## Next steps

- [On-the-fly pointing](man/gpu_pointing.md): all configuration keys, memory,
  checkpoints and several GPUs
- [Skies and detectors](man/detectors.md): several skies, beams and detectors
- [HWP convolution](man/hwp_convolution.md): non-ideal HWP responses
- [Inputs and conventions](man/inputs.md): coordinates, angles and packing
