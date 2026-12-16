# Inputs and conventions

## Harmonic coefficients

Each sky or beam is a matrix with shape
`(3, (lmax + 1) * (lmax + 2) ÷ 2)`. Rows are T/E/B and columns follow full
HEALPix/healpy non-negative-m, m-major ordering. `input_basis=:spin` instead
accepts the package's spin-0, spin+2 and spin-2 convention; see
[`prepare_alm`](@ref) and [`prepare_blm`](@ref).

Even when a physical beam only has modes through `bnmax`, supply the full
packed array, with higher-m coefficients set to zero. The sky retains its
full m range through `lmax`. `bnmax` limits the input beam, not the sky.
HWP mixing can require effective beam orders through `bnmax + 4`.

`numofsky` counts sky realizations and defaults to 1. `numofbeam` counts
detector beams and also defaults to 1. These counts are independent of the
three T/E/B rows. Supply a vector of matrices for multiple skies or beams.

## Scan samples

Supply `phi`, `theta` and `psi` in radians. `theta` is colatitude and `phi`
is longitude. The sky harmonics and pointing directions must use the same
celestial coordinate system. Scanvolver uses HEALPix **RING** pixel ordering;
Julia pixel indices are one-based.

[`build_ring_scan_buffer`](@ref) bins the samples into pixels and retains their
within-pixel positions and orientations. Real scan coordinates can therefore
be supplied directly. Replacing directions with pixel centres is a choice
for a particular comparison, not a requirement of the API.

With an HWP, supply either `hwp_angle` or absolute `time_array` samples.
Explicit HWP angles are used as supplied, modulo 2pi. When using times, the
phase comes from `HWP_rpm`, absolute time and `hwp_phase_rad`; preserve absolute
times when splitting a scan into chunks.

The mechanical HWP angle is in the beam's focal-plane frame and is distinct
from the internal local Euler angle `Angles.α`. The ideal-HWP pointing model
has phase `2psi + 4eta - 2delta`, where `delta` is a detector polarization
offset. This is the LBS crossing-angle convention; SBM uses the opposite sign
for its crossing angle.

## Precision and resolution

Prepare skies and beams with the same `precision=Float32` or `Float64`.
The HDF5 drivers derive compute precision from these prepared inputs;
`map_precision` controls the saved map and defaults to the input precision.
Changing `map_precision` alone does not change compute precision.

Select `lmax` for the sky and beam bandwidth and `nside_output` for map
resolution. Check convergence in `lmax`, the Fourier band `κ` and the
Chebyshev order `beta_order` for your science case. The estimate in
[Choosing kappa](kappa_estimation.md) is a starting point rather than a
complete error bound.
