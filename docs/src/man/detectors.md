# Skies and detector groups

## Which output do you need?

| Driver | Result |
|---|---|
| [`convolve_to_hdf5`](@ref) | One I/Q/U map for every sky realization and detector beam. |
| [`convolve_detector_groups_to_hdf5`](@ref) | One I/Q/U map for every sky realization and detector group. |

The grouped driver combines the weighted detector sufficient statistics
and the corresponding scan normal matrix **before solving** for I/Q/U.
Detector offsets rotate the nominal map-making weights, and detector weights
set the relative contribution within each group.

Calling both drivers produces individual and joint maps, and repeats the
convolution work. Choose the output you need for a production run.

## One sky and two co-pointed detectors

```julia
cp = ConvolutionParams(nside_output=64, lmax=128, lstop=128,
    numofsky=1, numofbeam=2, bnmax=2, HWP=true, HWP_rpm=46.0)
```

Here one CMB realization is used for both detector beams. `numofsky=1` can
be omitted because it is the default. `numofbeam=2` must match the two beam
matrices supplied to preparation.

For a co-pointed orthogonal pair, both detectors share the same scan buffer
and the physical HWP response is specified in their common focal-plane frame.
Supply the appropriately oriented physical beam coefficients for each
detector, as well as the detector offsets for the nominal map-making weights:

```julia
sky = prepare_alm(cp, sky_teb; precision=Float64)
beams = prepare_hwp_blm(cp, [beam_D0_teb, beam_D1_teb];
    mueller=M, precision=Float64)

path = convolve_detector_groups_to_hdf5(cp, buffer, sky, beams;
    output_path="pair.h5", detector_labels=["D0", "D1"],
    detector_offsets=[0.0, pi/2], detector_weights=[1.0, 1.0])
pair_ring = read_group_ring_hdf5(path, 1)
# axes: (sky realization, detector group, I/Q/U, ring pixel)
```

`detector_offsets` rotates the map-making weights; it does not rotate the
physical beam coefficients supplied to `prepare_hwp_blm`. The complete
[Getting started](../getting_started.md) example constructs both consistently.

## Scope of grouping and HWP tables

Groups contain consecutive detector beams. Their count must be divisible by
the number of `detector_offsets`; each group's beams use the same offset and
weight pattern. Batch sizes for this driver are counted in whole groups.

This driver uses one scan buffer, so it describes co-pointed groups. Distinct
focal-plane positions with different pointings need their own scan handling;
an offset keyword alone does not create a second pointing trajectory. The
[GPU on-the-fly pointing](gpu_pointing.md) path combines detectors with
different trajectories into one map.

For a matched pair that shares one beam shape, supply only the Q+ beam and use
`detector_pair=:qpair` or `:upair`; see [Matched Q/U detector pairs](detector_pairs.md).

One HWP Mueller matrix or set of 0f/2f/4f tables applies to all beams in a
preparation call. See [HWP convolution](hwp_convolution.md) for the table
convention and the zero-V assumption.
