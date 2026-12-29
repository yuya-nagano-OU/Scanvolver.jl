"""
    ActiveRingPixels

Hit pixels of one ring, stored on the GPU. `positions` are their ascending 1-based
positions within the ring, and `complete` tells whether every pixel of the ring is hit.
"""
struct ActiveRingPixels
    positions::CuVector{Int32}
    ring_pixel_count::Int
    active_count::Int
    complete::Bool
end

Base.length(active::ActiveRingPixels) = active.active_count

function Base.show(io::IO, active::ActiveRingPixels)
    print(
        io,
        "ActiveRingPixels($(active.active_count)/",
        "$(active.ring_pixel_count) pixels",
        active.complete ? ", complete)" : ")",
    )
end

"""
    ActiveRingPixels(positions, ring_pixel_count; device_id=nothing)

Copy the hit positions of a ring with `ring_pixel_count` pixels to a GPU, by default the
current one. `positions` must be strictly ascending and lie in `1:ring_pixel_count`.
"""
function ActiveRingPixels(
    positions::AbstractVector{<:Integer},
    ring_pixel_count::Integer;
    device_id::Union{Nothing,Integer}=nothing,
)
    CUDA.functional() || throw(ArgumentError(
        "CUDA.jl is loaded but no functional GPU is available",
    ))
    total_pixels = Int(ring_pixel_count)
    total_pixels > 0 || throw(ArgumentError(
        "ring_pixel_count must be positive, got $total_pixels",
    ))
    total_pixels <= typemax(Int32) || throw(ArgumentError(
        "ring_pixel_count must fit in Int32, got $total_pixels",
    ))
    active_count = length(positions)
    active_count > 0 || throw(ArgumentError(
        "positions must contain at least one active pixel",
    ))
    active_count <= total_pixels || throw(ArgumentError(
        "positions has $active_count entries, more than the " *
        "$total_pixels pixels in the ring",
    ))

    previous = 0
    @inbounds for position in positions
        value = Int(position)
        1 <= value <= total_pixels || throw(ArgumentError(
            "ring position $value is outside 1:$total_pixels",
        ))
        value > previous || throw(ArgumentError(
            "positions must be strictly ascending; $value follows " *
            "$previous",
        ))
        previous = value
    end

    device_id === nothing || CUDA.device!(Int(device_id))
    return ActiveRingPixels(
        CuArray(Int32[Int32(position) for position in positions]),
        total_pixels,
        active_count,
        active_count == total_pixels,
    )
end

function _gather_active_sky_ring_kernel!(
    active,
    full,
    positions,
    sky_count::Int64,
    term_count::Int64,
    active_count::Int64,
)
    linear_index =
        (Int64(blockIdx().x) - Int64(1)) * Int64(blockDim().x) +
        Int64(threadIdx().x)
    total = sky_count * term_count * active_count
    linear_index > total && return nothing
    index = linear_index - Int64(1)
    sky_index = index % sky_count + Int64(1)
    index ÷= sky_count
    term_index = index % term_count + Int64(1)
    active_index = index ÷ term_count + Int64(1)
    @inbounds ring_position = Int64(positions[active_index])
    @inbounds active[sky_index, term_index, active_index] =
        full[sky_index, term_index, ring_position]
    return nothing
end

"""
    select_active_sky_ring_gpu(sky_ring, active) -> CuArray

Keep the hit pixels of a sky tile from [`build_sky_ring_gpu`](@ref). `active` is an
[`ActiveRingPixels`](@ref), and the result has the axes `(sky, (spin,M,l), active_pixel)`.

If `active.complete` is true, `sky_ring` itself is returned without a copy. Release the
result with [`free_active_sky_ring!`](@ref), which handles both cases.
"""
select_active_sky_ring_gpu(sky_ring::CuArray{Complex{T},3}, active::ActiveRingPixels) where {T<:_HARMONIC_PRECISIONS} =
    _select_active_sky_ring_values(sky_ring, active)

function _select_active_sky_ring_values(
    sky_ring::CuArray{T,3},
    active::ActiveRingPixels,
) where {T}
    CUDA.functional() || throw(ArgumentError(
        "CUDA.jl is loaded but no functional GPU is available",
    ))
    sky_count, term_count, pixel_count = size(sky_ring)
    pixel_count == active.ring_pixel_count || throw(DimensionMismatch(
        "sky_ring has $pixel_count pixels; ActiveRingPixels describes a " *
        "ring of $(active.ring_pixel_count)",
    ))
    sky_count > 0 || throw(ArgumentError(
        "sky_ring must contain at least one sky",
    ))
    term_count > 0 || throw(ArgumentError(
        "the (spin, M, l) term axis must be non-empty",
    ))

    active.complete && return sky_ring

    total =
        Int128(sky_count) * term_count * active.active_count
    total <= typemax(Int64) || throw(ArgumentError(
        "active sky-ring tile has $total elements, exceeding Int64 " *
        "indexing; reduce the l tile",
    ))

    gathered = CUDA.zeros(
        T,
        sky_count,
        term_count,
        active.active_count,
    )
    succeeded = false
    try
        @cuda threads=_SKY_RING_THREADS blocks=cld(
            Int(total),
            _SKY_RING_THREADS,
        ) _gather_active_sky_ring_kernel!(
            gathered,
            sky_ring,
            active.positions,
            Int64(sky_count),
            Int64(term_count),
            Int64(active.active_count),
        )
        CUDA.synchronize()
        succeeded = true
        return gathered
    finally
        succeeded || CUDA.unsafe_free!(gathered)
    end
end

"""
    free_active_sky_ring!(active_sky_ring, sky_ring)

Release the result of [`select_active_sky_ring_gpu`](@ref). If it is `sky_ring` itself,
nothing is released.
"""
function free_active_sky_ring!(
    active_sky_ring::CuArray,
    sky_ring::CuArray,
)
    active_sky_ring === sky_ring && return nothing
    CUDA.unsafe_free!(active_sky_ring)
    return nothing
end
