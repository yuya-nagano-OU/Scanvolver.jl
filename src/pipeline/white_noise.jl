# White detector noise of an on-the-fly run, drawn per pixel from the saved scan
# statistics instead of from time streams.
#
# The map solves A m = b with x_t = (1, cos 2χ_t, sin 2χ_t) and
#
#   A = Σ_d w_d G_d,   b = Σ_d w_d Σ_t S_t x_t,   G_d = Σ_t x_t x_t'.
#
# Independent noise n_t of standard deviation σ_d adds N_d = Σ_t n_t x_t to the sum of
# detector d. N_d is Gaussian with covariance σ_d² G_d, and independent between pixels
# and detectors. Hits and the sums of exp(2iχ) and exp(4iχ) determine G_d, so three
# normal variates per detector and pixel have the distribution of the full time stream.

"""
    white_noise_maps(path; net, seeds, pixels=:, require_complete=true) -> Array{Float64,3}

Noise maps of an [on-the-fly run](@ref "On-the-fly pointing") for white detector noise.
`path` is the `maps.h5` file of [`convolve_pointing_to_hdf5`](@ref) or
[`merge_pointing_hdf5`](@ref). The result has the axes `(pixel, I/Q/U, seed)` and contains
only noise; add it to the `map` of [`read_pointing_hdf5`](@ref). Falcons and a GPU are not
needed, and the convolution is not repeated.

- `net`: noise-equivalent temperature of a detector, in the unit of the maps times √s. One
  sample has the standard deviation `net * sqrt(sampling_rate_hz)`. Give one number for all
  detectors, or a vector with one value per `[[detector]]` entry. For a
  [detector pair](@ref "Matched detector pairs with shared GPU pointing") it is the value
  of each of the two analyzers, whose noise is independent.
- `seeds`: one nonnegative integer, or a collection with one seed per noise map.
- `pixels`, `require_complete`: as in [`read_pointing_hdf5`](@ref).

The maps have the distribution of noise that is added to every sample and solved with the
detector weights and nominal angles of the run. Pixels that are `NaN` in the signal map are
`NaN` here. The draws depend on the seed, the RING pixel, and the name, observing span and
sampling rate of the detector. The order of the detectors, the selected `pixels` and the
other seeds do not change them. Detector names must be unique.

See also [`white_noise_covariance`](@ref).
"""
function white_noise_maps(path::AbstractString; net, seeds, pixels=Colon(), require_complete::Bool=true)
    seed_list = seeds isa Integer ? [seeds] : collect(seeds)
    !isempty(seed_list) && all(_is_pointing_seed, seed_list) || throw(ArgumentError(
        "seeds must be nonnegative signed 64-bit integers, with at least one seed",
    ))
    return h5open(path, "r") do file
        run = _white_noise_run(file, net, pixels, require_complete)
        rhs = zeros(SVector{3,Float64}, length(run.pixels), length(seed_list))
        for (d, detector) in enumerate(run.detectors)
            streams = [_white_noise_stream(seed, detector) for seed in seed_list]
            amplitude = detector.weight * detector.sigma
            _each_detector_gram(file, run, d) do i, gram
                factor = amplitude * _semidefinite_factor(gram)
                for (s, (key, stream)) in enumerate(streams)
                    rhs[i, s] += factor * _white_noise_normals(run.pixels[i], stream, key)
                end
            end
        end
        maps = fill(NaN, length(run.pixels), 3, length(seed_list))
        normal = _normal_matrices(file, run)
        Threads.@threads for i in eachindex(run.pixels)
            run.solved[i] || continue
            inverse = inv(normal[i])
            for s in eachindex(seed_list)
                maps[i, :, s] = inverse * rhs[i, s]
            end
        end
        return maps
    end
end

"""
    white_noise_covariance(path; net, pixels=:, require_complete=true) -> Matrix{Float64}

Covariance of I, Q and U in every pixel for the noise of [`white_noise_maps`](@ref), with
the same arguments. The result has the axes `(pixel, 6)` in the order II, IQ, IU, QQ, QU,
UU, in the squared unit of the maps. Different pixels are uncorrelated. Unsolved pixels are
`NaN`.
"""
function white_noise_covariance(path::AbstractString; net, pixels=Colon(), require_complete::Bool=true)
    return h5open(path, "r") do file
        run = _white_noise_run(file, net, pixels, require_complete)
        rhs_covariance = zeros(SMatrix{3,3,Float64,9}, length(run.pixels))
        for (d, detector) in enumerate(run.detectors)
            variance = (detector.weight * detector.sigma)^2
            _each_detector_gram(file, run, d) do i, gram
                rhs_covariance[i] += variance * gram
            end
        end
        covariance = fill(NaN, length(run.pixels), 6)
        normal = _normal_matrices(file, run)
        Threads.@threads for i in eachindex(run.pixels)
            run.solved[i] || continue
            inverse = inv(normal[i])
            c = inverse * rhs_covariance[i] * inverse'
            covariance[i, :] .= (c[1, 1], c[1, 2], c[1, 3], c[2, 2], c[2, 3], c[3, 3])
        end
        return covariance
    end
end

"Detectors, noise levels and solved pixels of a run. Its configuration is in the provenance."
function _white_noise_run(file, net, pixels, require_complete)
    completion = _pointing_completion(file; require_complete)
    npix, ndet = size(file["hits"])
    range = _pointing_range(pixels, npix, "pixels")
    config = TOML.parse(read(attributes(file)["provenance_toml"]))["config"]
    entries = config["detector"]
    length(entries) == ndet || throw(DimensionMismatch(
        "the configuration has $(length(entries)) detectors, the statistics $ndet",
    ))
    allunique(entry["name"] for entry in entries) || throw(ArgumentError(
        "white noise requires unique detector names",
    ))
    levels = net isa Real ? fill(net, ndet) : collect(net)
    length(levels) == ndet || throw(DimensionMismatch(
        "net must be one number or have one value for each of the $ndet detectors",
    ))
    all(level -> level isa Real && isfinite(level) && level >= 0, levels) ||
        throw(ArgumentError("net must be finite and nonnegative"))
    rate = Float64(config["scan"]["sampling_rate_hz"])
    detectors = map(entries, levels) do entry, level
        (; name=String(entry["name"]), weight=Float64(entry["weight"]),
           sigma=Float64(level) * sqrt(rate), rate,
           start=Float64(entry["start_time_s"]), duration=Float64(entry["duration_s"]))
    end
    pair = Symbol(get(config["convolution"], "detector_pair", "none"))
    pair in (:none, :qpair, :upair) || throw(ArgumentError("unknown detector pair: $pair"))
    # The same conditions as the map solve.
    solved = _committed_pixels(file, completion.done, range) .&
        (file["weight_sum"][range] .> 0) .&
        (file["inverse_condition"][range] .> Float64(config["convolution"]["rcond"]))
    return (; pixels=range, detectors, pair, solved)
end

# x x' summed over samples, from the number of samples and the sums of exp(2iχ), exp(4iχ).
@inline function _stokes_gram(count, spin2, spin4)
    c2, s2 = real(spin2), imag(spin2)
    c4, s4 = real(spin4), imag(spin4)
    return @SMatrix [
        count  c2              s2
        c2     (count + c4)/2  s4/2
        s2     s4/2            (count - c4)/2
    ]
end

"""
Call `f(i, G)` for every solved pixel with the matrix of one detector. The analyzers of a
pair differ by 90 degrees: the sums of exp(2iχ) cancel, and those of exp(4iχ) add, with
opposite sign for `:upair`, whose analyzers are at 45 and 135 degrees.
"""
function _each_detector_gram(f::F, file, run, detector) where {F}
    hits = file["hits"][run.pixels, detector]
    psi2 = file["detector_psi2_sum"][run.pixels, detector]
    psi4 = file["detector_psi4_sum"][run.pixels, detector]
    Threads.@threads for i in eachindex(run.pixels)
        run.solved[i] || continue
        count = Float64(hits[i])
        gram = run.pair === :none ? _stokes_gram(count, psi2[i], psi4[i]) :
            _stokes_gram(2count, zero(ComplexF64), (run.pair === :qpair ? 2 : -2) * psi4[i])
        f(i, gram)
    end
    return nothing
end

"The normal matrices A of the map solve, from the saved combined statistics."
function _normal_matrices(file, run)
    weight = file["weight_sum"][run.pixels]
    h2 = file["h2"][run.pixels]
    h4 = file["h4"][run.pixels]
    return [weight[i] * _stokes_gram(1.0, h2[i], h4[i]) for i in eachindex(run.pixels)]
end

# Lower-triangular L with L L' = G. One or two samples give a singular G; its zero pivots
# have zero columns.
@inline function _semidefinite_factor(gram::SMatrix{3,3,Float64})
    floor = 1e-12 * gram[1, 1]
    pivot(value) = value > floor ? sqrt(value) : 0.0
    column(value, diagonal) = iszero(diagonal) ? 0.0 : value / diagonal
    l11 = pivot(gram[1, 1])
    l21 = column(gram[2, 1], l11)
    l31 = column(gram[3, 1], l11)
    l22 = pivot(gram[2, 2] - l21^2)
    l32 = column(gram[3, 2] - l31 * l21, l22)
    l33 = pivot(gram[3, 3] - l31^2 - l32^2)
    return @SMatrix [l11 0.0 0.0; l21 l22 0.0; l31 l32 l33]
end

# The generator of the pointing jitter, with its own key and the RING pixel as counter.
function _white_noise_stream(seed, detector)
    digest = sha256("Scanvolver.white_noise.v1\n$(Int64(seed))\n$(repr(detector.rate))\n" *
        "$(repr(detector.start))\n$(repr(detector.duration))\n$(detector.name)")
    word(bytes) = foldl((v, b) -> (v << 8) | UInt64(b), bytes; init=UInt64(0))
    return word(@view digest[1:8]), word(@view digest[9:16])
end

@inline function _white_noise_normals(pixel, stream, key)
    a, b = _normal_pair(UInt64(2pixel), stream, key)
    c, _ = _normal_pair(UInt64(2pixel + 1), stream, key)
    return SVector(a, b, c)
end

@inline function _normal_pair(counter, stream, key)
    c0, c1, c2, c3 = _pointing_philox(counter, stream, key)
    radius = sqrt(-2log(_pointing_uniform((UInt64(c0) << 32) | UInt64(c1))))
    sine, cosine = sincos(2pi * _pointing_uniform((UInt64(c2) << 32) | UInt64(c3)))
    return radius * cosine, radius * sine
end
