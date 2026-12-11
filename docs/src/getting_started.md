# Getting started

This example prepares one nonzero toy T/E/B sky, an analytic Gaussian beam,
an ideal HWP, and controlled polarization-angle coverage at every pixel.
It uses nside 4, lmax 8 and Float64 for a small, reproducible API demonstration.
Its synthetic scan and broad beam are teaching inputs; science calculations
need appropriate resolution, scan coverage and convergence checks.

## Install

Scanvolver is currently installed directly from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/yuya-nagano-OU/Scanvolver.jl")
```

To run the checked-in example, clone the repository and instantiate the
documentation environment from its root:

```sh
git clone https://github.com/yuya-nagano-OU/Scanvolver.jl
cd Scanvolver.jl
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
```

## Prepare the inputs (CPU)

The complete example lives in
[docs/examples/hwp_workflow.jl](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/main/docs/examples/hwp_workflow.jl).
The site build checks the following preparation and shapes without a GPU:

```@meta
DocTestSetup = quote
    using Scanvolver
    using Main.ScanvolverDocsExample
end
```

```jldoctest
julia> example = example_inputs();

julia> (example.cp.numofsky, example.cp.numofbeam, example.buffer.stored_samples)
(1, 1, 2304)

julia> (example.alm isa PreparedAlm{Float64}, example.blm isa PreparedHWPBlm{Float64})
(true, true)

julia> pair = example_inputs(detectors=2);

julia> (pair.cp.numofsky, pair.cp.numofbeam)
(1, 2)
```

In your Julia session, load the same helper with:

```julia
include("docs/examples/hwp_workflow.jl")
using .ScanvolverDocsExample
example = example_inputs()
```

It constructs `ConvolutionParams`, a `RingScanBuffer`, and the prepared sky and
HWP beams. Inspect the helper to replace the toy harmonic coefficients and
pointings with your inputs. [Inputs and conventions](man/inputs.md) describes
the shapes and units.

## Convolve and read the result (GPU)

Run the full example on a CUDA machine, choosing a new output directory:

```sh
julia --project=docs docs/examples/hwp_workflow.jl /tmp/scanvolver-first-run
```

This calls `convolve_to_hdf5` for one detector and
`convolve_detector_groups_to_hdf5` for a co-pointed 0/90-degree pair. It writes
`individual.h5` and `grouped.h5`, reads every ring back, checks finite values,
and verifies that the ideal-HWP single and combined maps agree for these
controlled inputs. An existing output file is never overwritten.

The first file can also be read in a Julia session:

```julia
using Scanvolver
path = "/tmp/scanvolver-first-run/individual.h5"
ring_map = read_ring_hdf5(path, 1)
# axes: (sky realization, detector beam, I/Q/U, pixel within this ring)
I = ring_map[1, 1, 1, :]
Q = ring_map[1, 1, 2, :]
U = ring_map[1, 1, 3, :]
```

The [tutorial notebook](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/main/notebook/tutorial.ipynb)
shows scan generation and plotting; its
[setup instructions](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/main/notebook/README.md)
describe the separate plotting/Falcons environment.
For individual versus joint detector maps, continue with
[Skies and detector groups](man/detectors.md).
