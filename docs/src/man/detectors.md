# Skies and detectors

## Which output do you need?

| Driver | Result |
|:---|:---|
| [`convolve_pointing_to_hdf5`](@ref) | One I/Q/U map for every sky realization, combining all configured detectors. |
| [`convolve_to_hdf5`](@ref) (scan buffer) | One I/Q/U map for every sky realization and detector beam. |
| [`convolve_detector_groups_to_hdf5`](@ref) (scan buffer) | One I/Q/U map for every sky realization and detector group. |

## Several skies

Stack the sky realizations along the last axis of `alm_teb` in `sky_alm.h5`.
The scan-dependent operators are built once and applied to every sky, and the
map gets one entry per sky: `result.map[:, :, sky]`.

## Several detectors

Add one `[[detector]]` entry per detector. Each has its own focal-plane
position, orientation, observing span, weight and beam:

```toml
[[detector]]
name = "A"
focal_theta_deg = 0.0
focal_phi_deg = 0.0
orientation_deg = 0.0
pol_angle_rad = 0.0
start_time_s = 0.0
duration_s = 31536000.0
weight = 1.0
beam_index = 1

[[detector]]
name = "B"
focal_theta_deg = 5.0
focal_phi_deg = 90.0
orientation_deg = 45.0
pol_angle_rad = 0.0
start_time_s = 0.0
duration_s = 31536000.0
weight = 1.0
beam_index = 2          # a second beam in beam_alm.h5
```

The weighted statistics and normal matrices of all detectors are summed
**before solving** for I/Q/U, so the result is a joint map, not an average of
single-detector maps. Detectors with the same `beam_index` share the beam
application. `result.hits[:, d]` holds the hits of each detector.

For one map per detector, run each `[[detector]]` entry separately with its own
output directory.

For a matched pair that shares one beam shape and trajectory, supply only the Q+
beam and set `detector_pair = "qpair"` or `"upair"`; see
[Matched Q/U detector pairs](detector_pairs.md).

## Detector groups with a scan buffer

With [your own pointings](scan_buffer.md), the grouped driver combines the
weighted detector sufficient statistics and the corresponding scan normal matrix
before solving. Detector offsets rotate the nominal map-making weights, and
detector weights set the relative contribution within each group.

Calling both scan-buffer drivers produces individual and joint maps, and repeats
the convolution work. Choose the output you need for a production run.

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
[scan-buffer example](scan_buffer.md#Complete-example) constructs both
consistently.

### Scope of grouping

Groups contain consecutive detector beams. Their count must be divisible by
the number of `detector_offsets`; each group's beams use the same offset and
weight pattern. Batch sizes for this driver are counted in whole groups.

This driver uses one scan buffer, so it describes co-pointed groups. Distinct
focal-plane positions with different pointings need their own scan handling;
an offset keyword alone does not create a second pointing trajectory. Use
on-the-fly pointing to combine detectors with different trajectories into one
map.

## HWP tables

One HWP Mueller matrix or set of 0f/2f/4f tables applies to all detectors of an
on-the-fly run, or to all beams in a preparation call. See [HWP convolution](hwp_convolution.md) for the table
convention and the zero-V assumption.
