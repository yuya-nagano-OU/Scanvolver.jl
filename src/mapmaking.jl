"""
    RingConvolution{T}

Convolution result of one HEALPix ring before the map solution.

`accumulated[sky, beam, active_pixel, scan_weight]` holds the averages over the
samples of a pixel: `<S>` for the first scan weight and `<S exp(2iψ)>` for the second,
with `ψ + 2η` in place of `ψ` behind a HWP. `positions` are the ascending 1-based
positions of the hit pixels within the ring, and `pixels` their RING indices.
[`ring_stokes`](@ref) converts the result to I, Q and U.
"""
struct RingConvolution{T<:_HARMONIC_PRECISIONS}
    ring::Int
    first_pixel::Int
    ring_pixel_count::Int
    positions::Vector{Int}
    pixels::Vector{Int}
    accumulated::CuArray{Complex{T},4}
end

Base.length(result::RingConvolution) = length(result.positions)
Base.eltype(::RingConvolution{T}) where {T} = Complex{T}

function Base.show(io::IO, result::RingConvolution{T}) where {T}
    print(
        io,
        "RingConvolution{$T}(ring=$(result.ring), ",
        "$(length(result.positions))/$(result.ring_pixel_count) ",
        "pixels, size=$(size(result.accumulated)))",
    )
end

"""
    ring_stokes(result, angles; rcond=1e-2, unseen=NaN, precision=Float64)

Solve one ring for I, Q and U. `result` is a [`RingConvolution`](@ref), and `angles[k]`
the [`Angles`](@ref) of the pixel at `result.positions[k]`. Returns an array of type
`precision` with the axes `(sky, beam, I/Q/U, active_pixel)`.

The signal model is `S = I + Q cos(2ψ) + U sin(2ψ)`, with `ψ + 2η` in place of `ψ` for
samples with a HWP angle `η`. Q and U follow the HEALPix convention. With
`h2 = <exp(2iψ)>` and `h4 = <exp(4iψ)>` over the samples of a pixel, the system is

```
[ 1             0.5*conj(h2)   0.5*h2     ] [ I      ]   [ <S>                   ]
[ 0.5*h2        0.25           0.25*h4    ] [ Q + iU ] = [ <S exp(2iψ)>/2        ]
[ 0.5*conj(h2)  0.25*conj(h4)  0.25       ] [ Q - iU ]   [ conj(<S exp(2iψ)>)/2  ]
```

A pixel becomes `unseen` when it has no samples, or when the reciprocal condition
number of this matrix is at most `rcond`, that is, when the scan does not cover
enough polarization angles. A smaller `rcond` keeps more poorly constrained pixels.
"""
function ring_stokes(
    result::RingConvolution{T},
    angles::AbstractVector{<:Angles};
    rcond::Real=1e-2,
    unseen::Real=NaN,
    precision::Type=Float64,
) where {T<:_HARMONIC_PRECISIONS}
    precision in (Float32, Float64) || throw(ArgumentError(
        "precision must be Float32 or Float64, got $precision",
    ))
    active_count = length(result.positions)
    length(angles) == active_count || throw(DimensionMismatch(
        "got $(length(angles)) Angles for $active_count active pixels; " *
        "they must be in the order make_ring_angles returns",
    ))
    rcond >= 0 || throw(ArgumentError(
        "rcond must be non-negative, got $rcond",
    ))

    sky_count = size(result.accumulated, 1)
    beam_count = size(result.accumulated, 2)
    stokes = fill(
        precision(unseen),
        sky_count,
        beam_count,
        3,
        active_count,
    )
    values = Array(result.accumulated)

    for active_index in 1:active_count
        angle = angles[active_index]
        angle.num == 0 && continue

        inverse_hits = 1.0 / angle.num
        h2 = inverse_hits * sum(cis(2 * _nominal_pol_angle(angle, i)) for i in 1:angle.num)
        h4 = inverse_hits * sum(cis(4 * _nominal_pol_angle(angle, i)) for i in 1:angle.num)
        h_matrix = ComplexF64[
            1.0              0.5*conj(h2)     0.5*h2
            0.5*h2           0.25             0.25*h4
            0.5*conj(h2)     0.25*conj(h4)    0.25
        ]
        condition = cond(h_matrix)
        (!isfinite(condition) || inv(condition) <= rcond) && continue

        factorization = lu(h_matrix)
        for beam_index in 1:beam_count, sky_index in 1:sky_count
            spin0 = ComplexF64(
                values[sky_index, beam_index, active_index, 1],
            )
            half_spin2 = ComplexF64(
                values[sky_index, beam_index, active_index, 2],
            ) / 2
            solution = factorization \
                ComplexF64[spin0, half_spin2, conj(half_spin2)]
            stokes[sky_index, beam_index, 1, active_index] =
                precision(real(solution[1]))
            stokes[sky_index, beam_index, 2, active_index] =
                precision(real(solution[2]))
            stokes[sky_index, beam_index, 3, active_index] =
                precision(imag(solution[2]))
        end
    end

    return stokes
end
