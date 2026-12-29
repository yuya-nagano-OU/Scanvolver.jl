"""
    RingScanBuffer

Pointing samples sorted by HEALPix pixel, as returned by
[`build_ring_scan_buffer`](@ref).

- `nside`, `first_ring`, `last_ring`, `first_pixel`, `last_pixel`: resolution and
  the 1-based ring and pixel range that the buffer covers.
- `processed_samples`, `stored_samples`: number of samples read, and number kept
  in that range.
- `phi`, `theta`, `psi`: angles of the stored samples in radians.
- `hwp_angle`: HWP angles in radians; empty without a HWP.
- `pixel_offsets`: the samples of pixel `p` are at
  `pixel_offsets[k]:pixel_offsets[k + 1] - 1` with `k = p - first_pixel + 1`. Their
  order within a pixel is arbitrary.
"""
struct RingScanBuffer
    nside::Int
    first_ring::Int
    last_ring::Int
    first_pixel::Int
    last_pixel::Int
    processed_samples::Int
    stored_samples::Int
    phi::Vector{Float64}
    theta::Vector{Float64}
    psi::Vector{Float64}
    pixel_offsets::Vector{Int}
    hwp_angle::Vector{Float64}
end

# Keep the positional construction used when importing legacy HWP-free caches.
RingScanBuffer(nside, first_ring, last_ring, first_pixel, last_pixel,
               processed_samples, stored_samples, phi, theta, psi, offsets) =
    RingScanBuffer(nside, first_ring, last_ring, first_pixel, last_pixel,
                   processed_samples, stored_samples, phi, theta, psi, offsets, Float64[])

Base.length(buffer::RingScanBuffer) = buffer.stored_samples

function Base.show(io::IO, buffer::RingScanBuffer)
    print(
        io,
        "RingScanBuffer(nside=$(buffer.nside), ",
        "rings=$(buffer.first_ring):$(buffer.last_ring), ",
        "$(buffer.stored_samples)/$(buffer.processed_samples) samples, ",
        "$(round(ring_scan_buffer_bytes(buffer) / 2^20; digits=1)) MiB)",
    )
end

"""
    ring_scan_buffer_bytes(buffer)

Host memory of the arrays in a [`RingScanBuffer`](@ref), in bytes.
"""
function ring_scan_buffer_bytes(buffer::RingScanBuffer)
    return sizeof(buffer.phi) +
        sizeof(buffer.theta) +
        sizeof(buffer.psi) +
        sizeof(buffer.pixel_offsets) + sizeof(buffer.hwp_angle)
end

"""
    ring_hit_count(buffer, ring)

Number of samples stored for ring number `ring`, which must lie in the buffer.
"""
function ring_hit_count(buffer::RingScanBuffer, ring::Integer)
    ring_index = Int(ring)
    buffer.first_ring <= ring_index <= buffer.last_ring ||
        throw(ArgumentError(
            "ring $ring_index is outside the buffered range " *
            "$(buffer.first_ring):$(buffer.last_ring)",
        ))
    info = getringinfo(Resolution(buffer.nside), ring_index)
    first_pixel = Int(info.firstPixIdx)
    last_pixel = first_pixel + Int(info.numOfPixels) - 1
    return buffer.pixel_offsets[last_pixel - buffer.first_pixel + 2] -
        buffer.pixel_offsets[first_pixel - buffer.first_pixel + 1]
end

function _grow_scan_arrays!(phi, theta, psi, pixels, required, eta=nothing)
    required <= length(phi) && return nothing
    capacity = length(phi)
    new_capacity = max(required, max(1024, capacity + capacity ÷ 2))
    resize!(phi, new_capacity)
    resize!(theta, new_capacity)
    resize!(psi, new_capacity)
    resize!(pixels, new_capacity)
    eta === nothing || resize!(eta, new_capacity)
    return nothing
end

"""
    _sort_scan_by_pixel!(phi, theta, psi, pixels, counts) -> offsets

In-place American-flag sort into pixel buckets. Doing this in place rather than
scattering into a second set of arrays halves the peak memory: at 19 Hz for a
year the pointing arrays alone are about 14 GB.

`pixels` holds 1-based bucket indices, not HEALPix pixel indices.
"""
function _sort_scan_by_pixel!(
    phi::Vector{Float64},
    theta::Vector{Float64},
    psi::Vector{Float64},
    pixels::Vector{Int32},
    counts::Vector{Int},
    eta=nothing,
    sample_indices=nothing,
)
    bucket_count = length(counts)
    offsets = Vector{Int}(undef, bucket_count + 1)
    offsets[1] = 1
    @inbounds for bucket in 1:bucket_count
        offsets[bucket + 1] = offsets[bucket] + counts[bucket]
    end
    next_positions = copy(@view(offsets[1:bucket_count]))

    @inbounds for target in 1:bucket_count
        position = next_positions[target]
        bucket_stop = offsets[target + 1] - 1
        while position <= bucket_stop
            bucket = Int(pixels[position])
            if bucket == target
                position += 1
                next_positions[target] = position
                continue
            end
            destination = next_positions[bucket]
            phi[position], phi[destination] =
                phi[destination], phi[position]
            theta[position], theta[destination] =
                theta[destination], theta[position]
            psi[position], psi[destination] =
                psi[destination], psi[position]
            if eta !== nothing
                eta[position], eta[destination] = eta[destination], eta[position]
            end
            if sample_indices !== nothing
                sample_indices[position], sample_indices[destination] =
                    sample_indices[destination], sample_indices[position]
            end
            pixels[position], pixels[destination] =
                pixels[destination], pixels[position]
            next_positions[bucket] = destination + 1
        end
    end
    return offsets
end

function _check_scan_chunk(phi, theta, psi)
    sample_count = length(phi)
    length(theta) == sample_count || throw(DimensionMismatch(
        "theta has $(length(theta)) samples; phi has $sample_count",
    ))
    length(psi) == sample_count || throw(DimensionMismatch(
        "psi has $(length(psi)) samples; phi has $sample_count",
    ))
    return sample_count
end

"""
    build_ring_scan_buffer(cp, phi, theta, psi; hwp_angle=nothing, time_array=nothing,
                           kwargs...) -> RingScanBuffer
    build_ring_scan_buffer(cp, chunks; kwargs...) -> RingScanBuffer

Sort pointing samples by HEALPix pixel. The first form takes a scan held in
memory. The second reads `chunks`, any iterable, one chunk at a time.

- `phi`, `theta`: longitude and colatitude in radians, in the celestial frame of
  the sky coefficients.
- `psi`: orientation in radians. At `psi = 0` the +x axis of the beam frame points
  towards increasing `theta` (South), and `psi` grows towards increasing `phi`
  (East). See [Orientation angle](@ref).
- `hwp_angle`: mechanical HWP angle in radians, in the frame of the beam.
- `time_array`: sample times in seconds, in place of `hwp_angle`. The HWP angle is
  then `mod(2π * cp.HWP_rpm / 60 * t + hwp_phase_rad, 2π)`, so all chunks must share
  one time origin.

With `cp.HWP`, give either `hwp_angle` or `time_array`, not both. `hwp_angle` is
rejected without a HWP.

A chunk is a named tuple `(; phi, theta, psi)`, with `hwp_angle` or `time_array`
added for a HWP. The plain tuples `(phi, theta, psi)` and
`(phi, theta, psi, time_array)` are also accepted.

Keywords of both forms:

- `rings=1:ring_count(cp)`: contiguous range of rings to keep. Other samples are
  counted and dropped.
- `hwp_phase_rad=0.0`: HWP angle at time zero, used with `time_array`.
- `progress_callback=nothing`: called after every chunk with a named tuple
  `(chunk_index, processed_samples, stored_samples, capacity)`.
- `capacity_hint=nothing`: expected number of stored samples, to avoid regrowing
  the arrays. The first form sets it to `length(phi)`.
"""
function build_ring_scan_buffer(
    cp::ConvolutionParams,
    chunks;
    rings::AbstractUnitRange{<:Integer}=1:ring_count(cp),
    capacity_hint::Union{Nothing,Integer}=nothing,
    progress_callback=nothing,
    hwp_phase_rad::Real=0.0,
    _retained_indices::Union{Nothing,Vector{Int}}=nothing,
)
    _retained_indices === nothing || isempty(_retained_indices) ||
        throw(ArgumentError("retained sample index array must start empty"))
    isfinite(hwp_phase_rad) || throw(ArgumentError("hwp_phase_rad must be finite"))
    isempty(rings) && throw(ArgumentError("rings must be non-empty"))
    first_ring = Int(first(rings))
    last_ring = Int(last(rings))
    first_pixel, _ = ring_pixel_range(cp, first_ring)
    _, last_pixel = ring_pixel_range(cp, last_ring)
    bucket_count = last_pixel - first_pixel + 1

    capacity = capacity_hint === nothing ? 1024 : max(1, Int(capacity_hint))
    phi_store = Vector{Float64}(undef, capacity)
    theta_store = Vector{Float64}(undef, capacity)
    psi_store = Vector{Float64}(undef, capacity)
    pixel_store = Vector{Int32}(undef, capacity)
    eta_store = cp.HWP ? Vector{Float64}(undef, capacity) : nothing
    counts = zeros(Int, bucket_count)

    processed_samples = 0
    stored_samples = 0
    chunk_index = 0
    for chunk in chunks
        !cp.HWP && chunk isa NamedTuple && haskey(chunk, :hwp_angle) &&
            throw(ArgumentError("hwp_angle requires HWP=true"))
        phi, theta, psi = chunk isa NamedTuple ?
            (chunk.phi, chunk.theta, chunk.psi) : chunk
        sample_count = _check_scan_chunk(phi, theta, psi)
        eta_chunk = nothing
        if cp.HWP
            chunk isa NamedTuple && haskey(chunk, :hwp_angle) && haskey(chunk, :time_array) &&
                throw(ArgumentError("provide hwp_angle or time_array, not both"))
            if chunk isa NamedTuple && haskey(chunk, :hwp_angle)
                eta_chunk = chunk.hwp_angle
            else
                times = chunk isa NamedTuple && haskey(chunk, :time_array) ?
                    chunk.time_array : length(chunk) == 4 ? chunk[4] : nothing
                times === nothing && throw(ArgumentError(
                    "HWP chunks require hwp_angle or absolute time_array"))
                eta_chunk = mod.((2π * cp.HWP_rpm / 60) .* Float64.(times) .+ hwp_phase_rad, 2π)
            end
            length(eta_chunk) == sample_count && all(isfinite, eta_chunk) ||
                throw(ArgumentError("HWP chunk requires one finite angle per hit"))
        end
        _grow_scan_arrays!(
            phi_store,
            theta_store,
            psi_store,
            pixel_store,
            stored_samples + sample_count,
            eta_store,
        )
        next_position = stored_samples + 1
        @inbounds for (ordinal, sample_index) in enumerate(eachindex(phi, theta, psi))
            pixel = ang2pixRing(
                cp.resol,
                Float64(theta[sample_index]),
                Float64(phi[sample_index]),
            )
            first_pixel <= pixel <= last_pixel || continue
            _retained_indices === nothing || push!(_retained_indices, processed_samples + ordinal)
            phi_store[next_position] = Float64(phi[sample_index])
            theta_store[next_position] = Float64(theta[sample_index])
            psi_store[next_position] = Float64(psi[sample_index])
            eta_store === nothing || (eta_store[next_position] = mod(Float64(eta_chunk[sample_index]), 2π))
            bucket = pixel - first_pixel + 1
            pixel_store[next_position] = Int32(bucket)
            counts[bucket] += 1
            next_position += 1
        end
        processed_samples += sample_count
        stored_samples = next_position - 1
        chunk_index += 1
        progress_callback === nothing || progress_callback((
            chunk_index=chunk_index,
            processed_samples=processed_samples,
            stored_samples=stored_samples,
            capacity=length(phi_store),
        ))
    end

    resize!(phi_store, stored_samples)
    resize!(theta_store, stored_samples)
    resize!(psi_store, stored_samples)
    resize!(pixel_store, stored_samples)
    eta_store === nothing || resize!(eta_store, stored_samples)
    offsets = _sort_scan_by_pixel!(
        phi_store,
        theta_store,
        psi_store,
        pixel_store,
        counts,
        eta_store,
        _retained_indices,
    )

    return RingScanBuffer(
        cp.nside_output,
        first_ring,
        last_ring,
        first_pixel,
        last_pixel,
        processed_samples,
        stored_samples,
        phi_store,
        theta_store,
        psi_store,
        offsets,
        eta_store === nothing ? Float64[] : eta_store,
    )
end

function build_ring_scan_buffer(
    cp::ConvolutionParams,
    phi::AbstractVector{<:Real},
    theta::AbstractVector{<:Real},
    psi::AbstractVector{<:Real};
    hwp_angle=nothing,
    time_array=nothing,
    kwargs...,
)
    hwp_angle === nothing || time_array === nothing ||
        throw(ArgumentError("provide hwp_angle or time_array, not both"))
    chunk = hwp_angle !== nothing ? (; phi, theta, psi, hwp_angle) :
        time_array !== nothing ? (; phi, theta, psi, time_array) : (phi, theta, psi)
    return build_ring_scan_buffer(
        cp,
        (chunk,);
        capacity_hint=length(phi),
        kwargs...,
    )
end

"""
    make_ring_angles(cp, geometry, buffer; pointing_error=nothing) -> (active, angles)

Take the samples of one ring from a [`RingScanBuffer`](@ref). The result is that of
the method for pointing arrays, up to the order of the samples within a pixel.

With a [`PointingError`](@ref) or [`AlignedPointingError`](@ref) as `pointing_error`, the
Euler angles follow the true orientation of the beam. The pixels and `ψ` stay nominal.
"""
function make_ring_angles(
    cp::ConvolutionParams,
    geometry::RingGeometry,
    buffer::RingScanBuffer;
    pointing_error::_BufferedPointingError=nothing,
)
    signal_error=_pointing_error_for_buffer(pointing_error,buffer)
    buffer.nside == cp.nside_output || throw(ArgumentError(
        "buffer was built at nside=$(buffer.nside); cp has " *
        "nside=$(cp.nside_output)",
    ))
    cp.HWP && length(buffer.hwp_angle) != buffer.stored_samples &&
        throw(ArgumentError("HWP buffer requires one angle per stored sample"))
    buffer.first_ring <= geometry.ring <= buffer.last_ring ||
        throw(ArgumentError(
            "ring $(geometry.ring) is outside the buffered range " *
            "$(buffer.first_ring):$(buffer.last_ring)",
        ))

    positions = Int[]
    angles = Angles[]
    for position in 1:geometry.pixel_count
        pixel = geometry.first_pixel + position - 1
        bucket = pixel - buffer.first_pixel + 1
        first_sample = buffer.pixel_offsets[bucket]
        last_sample = buffer.pixel_offsets[bucket + 1] - 1
        last_sample >= first_sample || continue
        span = first_sample:last_sample
        push!(positions, position)
        angle = Angles(
            cp;
            pix=pixel,
            φ=buffer.phi[span],
            θ=buffer.theta[span],
            ψ=buffer.psi[span],
            hwp_angle=cp.HWP ? buffer.hwp_angle[span] : nothing,
        )
        _apply_pointing_error!(angle, signal_error, span)
        push!(angles, angle)
    end
    isempty(positions) && return nothing, Angles[]
    return ActiveRingPixels(positions, geometry.pixel_count), angles
end
