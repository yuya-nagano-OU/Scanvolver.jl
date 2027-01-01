# Detector noise

The maps of a convolution contain no noise. [`white_noise_maps`](@ref) makes noise
maps for white detector noise from the finished `maps.h5` file of an
[on-the-fly run](gpu_pointing.md). It repeats neither the convolution nor the scan
and needs no GPU, so many noise realizations can be added to one signal map:

```julia
using Scanvolver

signal = read_pointing_hdf5("output/maps.h5").map                 # (pixel, I/Q/U, sky)
noise = white_noise_maps("output/maps.h5"; net=50.0, seeds=1:10)  # (pixel, I/Q/U, seed)

observed = signal[:, :, 1] .+ noise[:, :, 7]                      # sky 1 with noise realization 7
```

## Noise level

`net` is the noise-equivalent temperature of one detector in the unit of the maps
times √s, for example μK√s for maps in μK. A sample has the standard deviation

```math
\sigma = \mathrm{NET}\,\sqrt{f_\mathrm{samp}},
```

with `sampling_rate_hz` of the run as ``f_\mathrm{samp}``. Give a vector for
different detectors, in the order of the `[[detector]]` entries:

```julia
noise = white_noise_maps("output/maps.h5"; net=[50.0, 62.0, 55.0], seeds=1)
```

For a [detector pair](detector_pairs.md), `net` is the value of each of the two
analyzers. Their noise is independent.

The noise level does not have to be known when the convolution is run, but the
detector weights of the run are used. The combined map has the lowest noise when
`weight` is proportional to ``1/\mathrm{NET}^2``.

## Distribution

The map-maker sums the samples of a pixel, multiplied by 1, ``\cos 2\chi`` and
``\sin 2\chi``, and solves for I, Q and U. For independent Gaussian noise in every
sample, the three sums of a detector are Gaussian, with a covariance that follows
from its hits and its sums of ``e^{2i\chi}`` and ``e^{4i\chi}``. These are stored in
`maps.h5`. `white_noise_maps` draws the three sums of every detector and pixel and
solves them with the same matrix as the signal. The result has the distribution of a
simulation with a noise value for every sample, including uneven hits and the
correlation of I, Q and U within a pixel.

[`white_noise_covariance`](@ref) returns this covariance without drawing noise, for
example to weight the pixels of a map:

```julia
covariance = white_noise_covariance("output/maps.h5"; net=50.0)  # (pixel, 6)
q_variance = covariance[:, 4]                                    # II, IQ, IU, QQ, QU, UU
```

## Seeds

Every seed gives one realization. All maps of a call are held in memory; the seeds
can be split over several calls without changing the maps. The noise of a detector
depends on the seed and on its `name`, `start_time_s`, `duration_s` and the sampling
rate. Therefore

- runs with the same detectors, for example with and without a systematic error, have
  the same noise for the same seed;
- detectors with different names, and different observing spans of one detector, have
  independent noise.

Use different detector names or different seeds for frequency channels that must have
independent noise.

## Scope

The noise is white: samples are uncorrelated in time and between detectors.
Correlated noise, such as 1/f noise, connects different pixels along the scan and
cannot be made from the statistics of single pixels. The gain and pointing errors of
a run change only its signal, not the noise. The
[scan-buffer drivers](scan_buffer.md) do not support noise.
