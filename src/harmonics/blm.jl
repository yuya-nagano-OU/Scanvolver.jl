"""
    PreparedBlm{T}

Beam harmonic coefficients arranged for convolution. `slices[l_index]`
contains the three spin blocks `(0, +2, -2)` for
`l = lstart + l_index - 1`. Each block is a matrix with axes `(n, beam)`;
its rows are ordered as `n = -nmax(l):nmax(l)`.

The stored values include the complex conjugation required by the
convolution contraction.
"""
struct PreparedBlm{T<:_HARMONIC_PRECISIONS}
    slices::Vector{NTuple{3,Matrix{Complex{T}}}}
    lstart::Int
    lstop::Int
    lmax::Int
    bnmax::Int
    numofbeam::Int
end

Base.length(blm::PreparedBlm) = length(blm.slices)
Base.eltype(::Type{PreparedBlm{T}}) where {T} = Complex{T}
Base.eltype(::PreparedBlm{T}) where {T} = Complex{T}

function Base.show(io::IO, blm::PreparedBlm{T}) where {T}
    print(
        io,
        "PreparedBlm{$T}(l=$(blm.lstart):$(blm.lstop), " *
        "bnmax=$(blm.bnmax), numofbeam=$(blm.numofbeam))",
    )
end

"""
    blm_slice(blm::PreparedBlm, l)

Return the three `(0, +2, -2)` spin blocks for multipole `l`.
Each block has shape `(2*nmax(l)+1, blm.numofbeam)`, with its first axis
ordered from negative to positive `n`.
"""
function blm_slice(blm::PreparedBlm, l::Integer)
    blm.lstart <= l <= blm.lstop || throw(ArgumentError(
        "l must be in $(blm.lstart):$(blm.lstop), got $l",
    ))
    return blm.slices[Int(l) - blm.lstart + 1]
end

function _check_blm_inputs(
    cp::ConvolutionParams,
    blms::AbstractVector,
    input_basis::Symbol,
    precision::Type,
)
    cp.HWP == false || throw(ArgumentError(
        "prepare_blm currently supports HWP=false",
    ))
    input_basis in (:teb, :spin) || throw(ArgumentError(
        "input_basis must be :teb or :spin, got $input_basis",
    ))
    precision in (Float32, Float64) || throw(ArgumentError(
        "precision must be Float32 or Float64, got $precision",
    ))
    isempty(blms) && throw(ArgumentError(
        "blms must contain at least one beam",
    ))
    length(blms) == cp.numofbeam || throw(ArgumentError(
        "expected cp.numofbeam=$(cp.numofbeam) beam inputs, got $(length(blms))",
    ))

    coefficient_count = (cp.lmax + 1) * (cp.lmax + 2) ÷ 2
    for (beam_index, blm) in pairs(blms)
        blm isa AbstractMatrix || throw(ArgumentError(
            "blms[$beam_index] must be a matrix with axes (T/E/B or spin, coefficient)",
        ))
        size(blm) == (3, coefficient_count) || throw(DimensionMismatch(
            "blms[$beam_index] has size $(size(blm)); expected " *
            "(3, $coefficient_count) for cp.lmax=$(cp.lmax)",
        ))
    end
    return nothing
end

"""
    prepare_blm(cp, blm; input_basis=:teb, precision=Float64, detector_pair=:none)
    prepare_blm(cp, blms; input_basis=:teb, precision=Float64, detector_pair=:none)

Prepare the harmonic coefficients of one beam, or of a vector of beams, for a
convolution without a HWP. Use [`prepare_hwp_blm`](@ref) when `cp.HWP` is true.

- `blm`: matrix of size `(3, (cp.lmax + 1) * (cp.lmax + 2) ÷ 2)`, packed like the
  sky coefficients of [`prepare_alm`](@ref) with the beam order `n >= 0` in place
  of `m`. A vector must hold `cp.numofbeam` matrices. Orders above `cp.bnmax` are
  ignored.
- `input_basis`: `:teb` for rows `(T, E, B)`, or `:spin` for rows `(0, +2, -2)`.
- `precision`: `Float32` or `Float64`, the same as for the sky.
- `detector_pair`: `:none`, or `:qpair` / `:upair` to treat each input as a Q+
  beam and add its orthogonal partner. The result is then a
  [`PreparedDetectorPair`](@ref), and `cp.numofbeam` still counts the supplied Q+
  beams. See [`detector_pair_beams`](@ref).

The beam is given in its own frame: it points along +z, and its polarization
direction is measured from +x. [Orientation angle](@ref) describes how this frame
is placed on the sky. A beam with `b_00 = 1 / sqrt(4π)` in T leaves a uniform sky
unchanged.

T/E/B rows are converted with

```math
b_{+2}=-(b_E+i b_B), \\qquad b_{-2}=-(b_E-i b_B).
```

Do not conjugate the coefficients beforehand: the result already contains the
complex conjugation that the convolution needs. Negative orders obey
`B_s(l,-n) = (-1)^n conj(B_{-s}(l,n))` for the conjugated coefficients `B`.
"""
function prepare_blm(
    cp::ConvolutionParams,
    blm::AbstractMatrix;
    input_basis::Symbol=:teb,
    precision::Type=Float64,
    detector_pair::Symbol=:none,
)
    return prepare_blm(
        cp,
        [blm];
        input_basis=input_basis,
        precision=precision,
        detector_pair=detector_pair,
    )
end

function prepare_blm(
    cp::ConvolutionParams,
    blms::AbstractVector;
    input_basis::Symbol=:teb,
    precision::Type=Float64,
    detector_pair::Symbol=:none,
)
    _check_blm_inputs(cp, blms, input_basis, precision)
    detector_pair === :none || return _prepare_detector_pair(
        cp, blms; detector_pair, input_basis, precision)
    return _prepare_blm(cp, blms, input_basis, precision)
end

function _prepare_blm(
    cp::ConvolutionParams,
    blms::AbstractVector,
    input_basis::Symbol,
    ::Type{T},
) where {T<:_HARMONIC_PRECISIONS}
    slices = Vector{NTuple{3,Matrix{Complex{T}}}}(
        undef,
        cp.lstop - cp.lstart + 1,
    )

    for (l_index, l) in enumerate(cp.lstart:cp.lstop)
        nmax = calc_nmax(cp, l)
        blocks = ntuple(
            _ -> zeros(Complex{T}, 2 * nmax + 1, cp.numofbeam),
            3,
        )
        for n in 0:nmax
            packed_index = _packed_alm_index(l, n, cp.lmax)
            positive_index = n + nmax + 1
            negative_index = -n + nmax + 1
            phase = isodd(n) ? -one(T) : one(T)
            for beam_index in eachindex(blms)
                spin0, spin_plus2, spin_minus2 =
                    _positive_spin_coefficients(
                        blms[beam_index],
                        packed_index,
                        input_basis,
                        T,
                    )

                # Beam coefficients enter the convolution conjugated.
                blocks[1][positive_index, beam_index] = conj(spin0)
                blocks[2][positive_index, beam_index] = conj(spin_plus2)
                blocks[3][positive_index, beam_index] = conj(spin_minus2)
                if n > 0
                    # This is conjugate(±1 reconstructed input).  The spin
                    # +2/-2 blocks swap under n -> -n.
                    blocks[1][negative_index, beam_index] = phase * spin0
                    blocks[2][negative_index, beam_index] =
                        phase * spin_minus2
                    blocks[3][negative_index, beam_index] =
                        phase * spin_plus2
                end
            end
        end
        slices[l_index] = blocks
    end

    return PreparedBlm{T}(
        slices,
        cp.lstart,
        cp.lstop,
        cp.lmax,
        cp.bnmax,
        cp.numofbeam,
    )
end

"""
    beam_batches(blm, batch_size)

Split prepared beams into batches of at most `batch_size` beams. Returns a vector
of named tuples `(indices, blm)`: the beam numbers of the batch and its prepared
beams.
"""
function beam_batches(blm::PreparedBlm{T}, batch_size::Integer) where {T}
    batch_size > 0 || throw(ArgumentError("beam_batch_size must be positive"))
    return [
        (indices=first:min(first + Int(batch_size) - 1, blm.numofbeam),
         blm=PreparedBlm{T}(
             [ntuple(spin -> block[spin][:, first:min(first + Int(batch_size) - 1, blm.numofbeam)], 3)
              for block in blm.slices],
             blm.lstart, blm.lstop, blm.lmax, blm.bnmax,
             min(Int(batch_size), blm.numofbeam - first + 1),
         ))
        for first in 1:Int(batch_size):blm.numofbeam
    ]
end
