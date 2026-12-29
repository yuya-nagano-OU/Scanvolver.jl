# Using your own pointings

Use this route when the pointings already exist, for example from another
simulator, a measured attitude or a hand-made scan. You pass the arrays
`phi`, `theta` and `psi`, and Scanvolver sorts them by pixel into a
[`RingScanBuffer`](@ref) in host memory before the convolution. If Falcons.jl
can describe your scan, [on-the-fly pointing](gpu_pointing.md) avoids both the
pointing arrays and the buffer.

| | On-the-fly pointing | Scan buffer |
|:---|:---|:---|
| Pointings | Generated on the GPU from a configuration | Your own arrays |
| Host memory | No per-sample storage | Grows with the number of samples |
| Output | One combined map per sky for all detectors | One map per sky and beam, or per detector group |
| Detectors with different pointings | Combined into one map | One buffer, so co-pointed detectors only |
| Interrupted runs | Resume from pixel-block checkpoints | Not resumed |
| Needs Falcons.jl | Yes | No |

## Steps

```julia
using Scanvolver

cp = ConvolutionParams(
    nside_output=64, lmax=191, lstop=191, bnmax=10, κ=20,
    numofsky=1, numofbeam=1, HWP=true, HWP_rpm=46.0,
)

# phi, theta, psi, eta: per-sample angles in radians; eta is the HWP angle.
buffer = build_ring_scan_buffer(cp, phi, theta, psi; hwp_angle=eta)
sky = prepare_alm(cp, alm_teb; precision=Float64)
beam = prepare_hwp_blm(cp, blm_teb; precision=Float64)   # prepare_blm without a HWP

path = convolve_to_hdf5(cp, buffer, sky, beam; output_path="maps.h5")
ring_map = read_ring_hdf5(path, 1)   # (sky, beam, I/Q/U, pixel within the ring)
```

[Inputs and conventions](inputs.md) describes the angles and the coefficient
packing, and [HDF5 output](hdf5_output.md#Scan-buffer-drivers) the keyword
arguments and the output file.

## HWP angles and chunked scans

With a HWP, supply either the angle of every sample (`hwp_angle`) or absolute
times:

```julia
buffer = build_ring_scan_buffer(cp, phi, theta, psi;
    time_array=seconds_since_reference_epoch, hwp_phase_rad=0.2)
```

The generated phase is `mod(2π * HWP_rpm / 60 * time + hwp_phase_rad, 2π)`.
`HWP_rpm` is required by the configuration even when `hwp_angle` is supplied; it
does not replace those samples. Set it to zero when only explicit phases are
relevant.

For a chunked scan use named tuples `(phi=..., theta=..., psi=...,
hwp_angle=...)` or `(phi=..., theta=..., psi=..., time_array=...)`. A plain
four-tuple is interpreted as `(phi, theta, psi, time_array)`. Times must share
one reference epoch across all chunks. The buffer stores Float64 phases and
permutes them together with the pointing samples.

The chunks can come from a generator, so that only one of them is in memory at a
time. With `rings`, only the samples in those rings are kept:

```julia
# read_month(k) stands for your own function returning the angles and times of month k
chunks = ((phi=p.phi, theta=p.theta, psi=p.psi, time_array=p.time)
          for p in (read_month(k) for k in 1:12))
buffer = build_ring_scan_buffer(cp, chunks; rings=120:135)
convolve_to_hdf5(cp, buffer, sky, beam; output_path="rings.h5")
```

`convolve_to_hdf5` processes the rings held by the buffer. Rings that were left
out cannot be added to it later.

Old HWP-free caches contain neither HWP phases nor original sample times;
their pixel-sorted array index cannot reconstruct the missing time stream.
Build a phase-bearing buffer from the original samples for HWP runs. The old
11-argument `RingScanBuffer` constructor is retained for importing HWP-free
caches. Newly serialized buffers have an additional field.

## Complete example

[docs/examples/hwp\_workflow.jl](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/main/docs/examples/hwp_workflow.jl)
prepares a toy sky, an analytic Gaussian beam, an ideal HWP and controlled
polarization-angle coverage at every pixel, at nside 4 and lmax 8. The site
build checks the preparation without a GPU:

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

julia> (eltype(example.alm), typeof(example.blm))
(ComplexF64, PreparedHWPBlm{Float64})

julia> pair = example_inputs(detectors=2);

julia> (pair.cp.numofsky, pair.cp.numofbeam)
(1, 2)
```

Run it on a CUDA machine from a repository checkout, choosing a new output
directory:

```sh
julia --project=docs docs/examples/hwp_workflow.jl /tmp/scanvolver-buffer-run
```

This calls [`convolve_to_hdf5`](@ref) for one detector and
[`convolve_detector_groups_to_hdf5`](@ref) for a co-pointed 0/90-degree pair. It
writes `individual.h5` and `grouped.h5`, reads every ring back, checks finite
values, and verifies that the ideal-HWP single and combined maps agree for these
controlled inputs.
