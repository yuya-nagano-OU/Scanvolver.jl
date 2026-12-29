"""
    GPUAlm{T}

Sky coefficients on a GPU, as returned by [`upload_alm_gpu`](@ref). `values` has the axes
`(m_index, spin, sky, l_index)` with the spin order `(0, +2, -2)`, or `(0, +2)` with
`spin_reduction=true`. For each `l`, the first `2l + 1` entries of the first axis are
`m = -l:l`, and the others are zero.
"""
struct GPUAlm{T<:_HARMONIC_PRECISIONS}
    values::CuArray{Complex{T},4}
    lstart::Int
    lstop::Int
    lmax::Int
    numofsky::Int
end

Base.eltype(::Type{GPUAlm{T}}) where {T} = Complex{T}
Base.eltype(::GPUAlm{T}) where {T} = Complex{T}

function Base.show(io::IO, alm::GPUAlm{T}) where {T}
    print(
        io,
        "GPUAlm{$T}(l=$(alm.lstart):$(alm.lstop), " *
        "numofsky=$(alm.numofsky), size=$(size(alm.values)))",
    )
end

function _check_prepared_alm_for_upload(alm::PreparedAlm)
    0 <= alm.lstart <= alm.lstop <= alm.lmax || throw(ArgumentError(
        "PreparedAlm bounds must satisfy 0 <= lstart <= lstop <= lmax",
    ))
    alm.numofsky > 0 || throw(ArgumentError(
        "PreparedAlm must contain at least one sky",
    ))
    length(alm.slices) == alm.lstop - alm.lstart + 1 ||
        throw(DimensionMismatch(
            "PreparedAlm slice count does not match its l bounds",
        ))
    for l in alm.lstart:alm.lstop
        blocks = alm_slice(alm, l)
        for spin_index in 1:3
            size(blocks[spin_index]) == (alm.numofsky, 2 * l + 1) ||
                throw(DimensionMismatch(
                    "PreparedAlm spin block has the wrong shape for l=$l",
                ))
        end
    end
    return nothing
end

"""
    upload_alm_gpu(prepared_alm; device_id=nothing, spin_reduction=false) -> GPUAlm

Copy a [`PreparedAlm`](@ref) to a GPU, by default the current one. The result can be used
for all rings and multipoles.

With `spin_reduction=true`, only the spins `(0, +2)` are copied. An `ArgumentError` is thrown
if the coefficients are not those of real I, Q and U maps; see
[Real Stokes spin reduction](@ref).
"""
function upload_alm_gpu(
    alm::PreparedAlm{T};
    device_id::Union{Nothing,Integer}=nothing,
    spin_reduction::Bool=false,
) where {T<:_HARMONIC_PRECISIONS}
    _check_prepared_alm_for_upload(alm)
    CUDA.functional() || throw(ArgumentError(
        "CUDA.jl is loaded but no functional GPU is available",
    ))
    device_id === nothing || CUDA.device!(Int(device_id))

    packed = _pack_alm_host(alm; spin_reduction)

    return GPUAlm{T}(
        CuArray(packed),
        alm.lstart,
        alm.lstop,
        alm.lmax,
        alm.numofsky,
    )
end

"Pack one validated sky batch on the CPU, without requiring a CUDA device."
function _pack_alm_host(alm::PreparedAlm{T}; spin_reduction::Bool=false) where {T}
    _check_prepared_alm_for_upload(alm)
    spin_reduction && !_alm_has_spin_reality(alm) && throw(ArgumentError(
        "spin reduction requires real-Stokes sky coefficients, including m=0",
    ))
    spin_count = spin_reduction ? 2 : 3
    l_count = alm.lstop - alm.lstart + 1
    packed = zeros(
        Complex{T},
        2 * alm.lstop + 1,
        spin_count,
        alm.numofsky,
        l_count,
    )
    for (l_index, l) in enumerate(alm.lstart:alm.lstop)
        blocks = alm_slice(alm, l)
        m_count = 2 * l + 1
        for spin_index in 1:spin_count
            @views packed[
                1:m_count,
                spin_index,
                :,
                l_index,
            ] .= permutedims(blocks[spin_index], (2, 1))
        end
    end

    return packed
end
