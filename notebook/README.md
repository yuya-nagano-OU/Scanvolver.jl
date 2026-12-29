# Tutorial

[tutorial.ipynb](tutorial.ipynb) convolves a simulated sky with a Gaussian beam
over a one-year LiteBIRD-like scan with an ideal rotating half-wave plate. It
writes the two input files and the configuration, generates the pointings on the
GPU during the convolution, plots the I/Q/U maps, and compares them with the
expected smoothed sky. The defaults are nside 32, lmax 64, one detector and
0.1 Hz sampling. They keep the run short and are not science settings.

The notebook is stored with its outputs, so the maps can be viewed on GitHub
without running it.

## Requirements

- Julia 1.12
- An NVIDIA GPU for which `CUDA.functional()` is true. Without one, the cells
  that prepare the configuration and the inputs still run.
- Jupyter, or an editor that can run Julia notebooks

## Setup

From the repository root, install the packages:

```bash
julia --project=notebook -e 'using Pkg; Pkg.instantiate()'
```

Then register a kernel for this environment:

```bash
julia --project=notebook -e 'using IJulia; IJulia.installkernel("Scanvolver tutorial", "--project=$(abspath("notebook"))", "--threads=auto")'
```

Open `tutorial.ipynb`, select this kernel, and run the cells in order. The
working directory of the kernel must be the repository root or `notebook/`.

`notebook/Project.toml` takes Scanvolver from this checkout and fixes the
versions of Falcons.jl and CUDA.jl that on-the-fly pointing accepts. If
`instantiate` fails or loads other versions because an older
`notebook/Manifest.toml` is present, delete that file and run it again. Restart
the kernel after changing the environment.

## Output files

The inputs and the maps are written to a temporary directory, which is deleted
when the kernel stops. To keep them, set `work_dir` to a directory of your own.
An existing output is never overwritten, so use a new output directory for each
run.

## Your own pointings

If the pointings already exist as arrays, see
[Using your own pointings](https://yuya-nagano-ou.github.io/Scanvolver.jl/dev/man/scan_buffer/).
