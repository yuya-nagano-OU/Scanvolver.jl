"""
    PreparedDetectorPair

Matched pairs of co-pointed orthogonal analyzers, made from Q+ beams by
[`prepare_blm`](@ref) or [`prepare_hwp_blm`](@ref) with `detector_pair=:qpair` or
`:upair`. Pass it to [`convolve_to_hdf5`](@ref) in place of the beams.

`mode` is `:qpair` or `:upair`, `source_numofbeam` the number of supplied Q+ beams,
and `beams` holds the prepared analyzers in the order Q+/Q- or U+/U- for each of
them.
"""
struct PreparedDetectorPair{T,B<:Union{PreparedBlm{T},PreparedHWPBlm{T}}}
    beams::B
    mode::Symbol
    source_numofbeam::Int
end

function Base.show(io::IO, pair::PreparedDetectorPair{T}) where {T}
    print(io, "PreparedDetectorPair{$T}($(pair.mode), " *
              "source_beams=$(pair.source_numofbeam), analyzers=$(pair.beams.numofbeam))")
end

function _detector_pair_spec(mode::Symbol)
    mode === :qpair && return (("Qp", "Qm"), (0.0, pi / 2))
    mode === :upair && return (("Up", "Um"), (pi / 4, 3pi / 4))
    throw(ArgumentError("detector_pair must be :none, :qpair or :upair, got $mode"))
end

"""
    detector_pair_beams(blm; detector_pair=:qpair, input_basis=:teb)

Make the unprepared coefficients of two orthogonal analyzers from each Q+ beam.
`blm` is one matrix or a vector of matrices, packed as for [`prepare_blm`](@ref).
Returns a vector with two matrices per input beam, in consecutive order. The input
is not modified.

The polarization direction is rotated about the beam axis by `δ` = 0° and 90° for
`:qpair` (Q+/Q-), and by 45° and 135° for `:upair` (U+/U-):
`E' = cos(2δ) E - sin(2δ) B` and `B' = sin(2δ) E + cos(2δ) B`, or a factor
`exp(±2iδ)` on the spin ±2 rows. The intensity beam, including the orientation of an
elliptical beam, does not change.
"""
detector_pair_beams(blm::AbstractMatrix; kwargs...) =
    detector_pair_beams([blm]; kwargs...)

function detector_pair_beams(blms::AbstractVector;
                             detector_pair::Symbol=:qpair, input_basis::Symbol=:teb)
    _detector_pair_spec(detector_pair)
    input_basis in (:teb, :spin) || throw(ArgumentError("input_basis must be :teb or :spin"))
    isempty(blms) && throw(ArgumentError("at least one Q+ beam is required"))
    return [begin
        blm isa AbstractMatrix && size(blm, 1) == 3 ||
            throw(ArgumentError("each beam must be a matrix with three rows"))
        out = complex.(blm)
        if detector_pair === :upair
            if input_basis === :teb
                out[2, :] .= .-blm[3, :]
                out[3, :] .= blm[2, :]
            else
                out[2, :] .*= im
                out[3, :] .*= -im
            end
        end
        member == 2 && (out[2:3, :] .*= -1)
        out
    end for blm in blms for member in 1:2]
end

function _prepare_detector_pair(cp, blms; detector_pair, input_basis, precision, kwargs...)
    _check_blm_inputs(ConvolutionParams(cp; HWP=false), blms, input_basis, precision)
    expanded = detector_pair_beams(blms; detector_pair, input_basis)
    pair_cp = ConvolutionParams(cp; numofbeam=2cp.numofbeam)
    beams = cp.HWP ? prepare_hwp_blm(pair_cp, expanded; input_basis, precision, kwargs...) :
                    prepare_blm(pair_cp, expanded; input_basis, precision, kwargs...)
    return PreparedDetectorPair{precision,typeof(beams)}(beams, detector_pair, cp.numofbeam)
end

"""
    convolve_to_hdf5(cp, buffer, alm, pair::PreparedDetectorPair; output_path, kwargs...)

Convolve a matched Q+/Q- or U+/U- pair for every supplied Q+ beam, and write one
combined map per sky and pair. Read a ring with [`read_group_ring_hdf5`](@ref).

`beam_batch_size`, `beam_ids` and `beam_metadata` count the supplied Q+ beams. The
other keywords are those of the method for single beams. The two analyzers have
equal weight, and the recorded hit counts are those of the shared trajectory, not
twice that number.
"""
function convolve_to_hdf5(cp::ConvolutionParams, buffer::RingScanBuffer,
                          alm::PreparedAlm{T}, pair::PreparedDetectorPair{T};
                          beam_batch_size=:auto,
                          beam_ids=string.(1:cp.numofbeam),
                          beam_metadata=Dict{String,Any}(),
                          metadata=Dict{String,Any}(), kwargs...) where {T}
    cp.numofbeam == pair.source_numofbeam ||
        throw(ArgumentError("cp.numofbeam must count supplied Q+ beams"))
    length(beam_ids) == cp.numofbeam || throw(ArgumentError("beam_ids length mismatch"))
    labels, offsets = _detector_pair_spec(pair.mode)
    pair_metadata = Dict{String,Any}(string(k)=>v for (k,v) in metadata)
    for (key, value) in ("detector_pair" => String(pair.mode),
                         "source_numofbeam" => string(cp.numofbeam),
                         "shared_trajectory" => "true")
        haskey(pair_metadata, key) && pair_metadata[key] != value &&
            throw(ArgumentError("metadata $key conflicts with generated detector pair"))
        pair_metadata[key] = value
    end
    input_ids = [string(id, "/", label) for id in beam_ids for label in labels]
    return convolve_detector_groups_to_hdf5(
        ConvolutionParams(cp; numofbeam=2cp.numofbeam), buffer, alm, pair.beams;
        group_batch_size=beam_batch_size, detector_labels=labels,
        detector_offsets=offsets, detector_weights=ones(2),
        input_beam_ids=input_ids, group_ids=beam_ids, group_metadata=beam_metadata,
        metadata=pair_metadata, kwargs...)
end
