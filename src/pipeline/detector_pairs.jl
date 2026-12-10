"""
    PreparedDetectorPair

Two co-pointed polarization analyzers per supplied Q+ beam. Construct with
`prepare_blm(...; detector_pair=:qpair)` or
`prepare_hwp_blm(...; detector_pair=:upair)`, then pass to `convolve_to_hdf5`.
`cp.numofbeam` counts supplied Q+ beams, and the output has one combined IQU
map per supplied beam. The internal beams are ordered Q+/Q- or U+/U-.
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

Make two raw beams from each Q+ beam, in consecutive pairs. Inputs use the
same packed coefficients as `prepare_blm` (one matrix or a vector of matrices).
The intensity pattern, including the orientation of an elliptical beam, is
unchanged. Only the polarization response rotates: Q+/Q- by 0/90 degrees,
or U+/U- by 45/135 degrees. Both analyzers share one pointing trajectory.

For T/E/B coefficients the rotation is E'=cos(2δ)E-sin(2δ)B,
B'=sin(2δ)E+cos(2δ)B. Spin +/-2 coefficients acquire exp(+/-2iδ).
The quarter-turn factors are exact; the input arrays are never modified.
This models matched beams with identical intensity and opposite polarization
response, not arbitrary beam mismatch or separate detector noise.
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

Convolve a Q+/Q- or U+/U- pair for every supplied Q+ beam. Reuses the single
`RingScanBuffer`, scan moments, ringD and sky synthesis for both analyzers.
`beam_batch_size` counts source beams (pairs); `beam_ids` and `beam_metadata`
describe source beams. Other keywords match the ordinary HDF5 driver.

Output uses the detector-grouped HDF5 schema, with one IQU map per pair;
read with `read_group_ring_hdf5`. The recorded hit count is the number of
base-trajectory samples, not twice that number. Both analyzers have equal
weight. A pair still needs scan-angle/HWP coverage to determine both Q and U.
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
