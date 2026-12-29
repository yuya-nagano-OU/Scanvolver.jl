module StreamingBeamBank
using HDF5,Scanvolver
using ..StreamingSkyBank: file_stamp,assert_unchanged
using ..PointingHWPConfig: prepare_detector_beam,detector_pair_mode
export H5BeamBank,PreparedBeamCache,get_beam!,get_pair_beams!,cache_summary
struct H5BeamBank
    path::String
    nalm::Int
    nbeam::Int
    lmax::Int
    stamp::Tuple
end
function H5BeamBank(path::AbstractString,lmax::Integer)
    before=file_stamp(path)
    h5open(path,"r") do f
        shape=size(f["blm_teb"])
        length(shape)==3 && shape[2]==3 && shape[3]>0 || throw(DimensionMismatch("blm_teb must have Julia axes (alm,TEB,beam)"))
        shape[1]==(lmax+1)*(lmax+2)÷2 || throw(DimensionMismatch("beam alm packing does not match lmax"))
        before==file_stamp(path) || throw(ArgumentError("beam input changed while opening"))
        H5BeamBank(abspath(path),shape[1],shape[3],Int(lmax),before)
    end
end
mutable struct PreparedBeamCache
    bank::H5BeamBank
    cp::ConvolutionParams
    cfg::AbstractDict
    precision::DataType
    pair_mode::Symbol
    budget::Int
    values::Dict{Tuple{Int,Float64},Any}
    order::Vector{Tuple{Int,Float64}}
    sizes::Dict{Tuple{Int,Float64},Int}
    bytes::Int
    peak_bytes::Int
    peak_live_bytes::Int
    reads::Int
    hits::Int
    max_input_bytes::Int
end
function PreparedBeamCache(bank,cp,cfg;precision=Float64,budget=256<<20)
    budget>=0 || throw(ArgumentError("beam cache budget must be nonnegative"))
    PreparedBeamCache(bank,cp,cfg,precision,detector_pair_mode(cfg),Int(budget),Dict{Tuple{Int,Float64},Any}(),Tuple{Int,Float64}[],Dict{Tuple{Int,Float64},Int}(),0,0,0,0,0,0)
end
_nonzero_components(beam::PreparedBlm) =
    [any(blocks->any(block->any(!iszero,block),blocks),beam.slices)]
_nonzero_components(beam::PreparedHWPBlm) =
    [only(_nonzero_components(component)) for component in beam.components]

function prepare_pair_channels(cache,raw)
    # Sum/difference the physical analyzers before HWP mixing, in the input
    # precision. This keeps common intensity out of the polarization
    # operator without subtracting two rounded, intensity-dominated signals.
    intensity=2 .* raw
    intensity[2:3,:].=0
    polarization=2 .* first(detector_pair_beams(raw;detector_pair=cache.pair_mode))
    polarization[1,:].=0
    both=prepare_detector_beam(ConvolutionParams(cache.cp;numofbeam=2),
                              [intensity,polarization],cache.cfg;precision=cache.precision)
    split=beam_batches(both,1)
    # Splitting one preparation retains the union of HWP modes in both
    # channels. Each application has one beam, preserving the memory model.
    (intensity=split[1].blm,polarization=split[2].blm,
     intensity_active=_nonzero_components(split[1].blm),
     polarization_active=_nonzero_components(split[2].blm))
end
function _get_beam_value!(cache::PreparedBeamCache,key::Tuple{Int,Float64})
    index,angle=key
    bank=cache.bank
    1<=index<=bank.nbeam || throw(BoundsError(1:bank.nbeam,index))
    assert_unchanged(bank)
    if haskey(cache.values,key)
        cache.hits+=1
        deleteat!(cache.order,findfirst(==(key),cache.order));push!(cache.order,key)
        return cache.values[key]
    end
    raw=h5open(bank.path,"r") do f;f["blm_teb"][:,:,index];end
    assert_unchanged(bank)
    all(isfinite,raw) || throw(ArgumentError("beam coefficients must be finite"))
    cache.reads+=1;cache.max_input_bytes=max(cache.max_input_bytes,sizeof(raw))
    packed=Scanvolver._polarization_angle_beam(permutedims(raw,(2,1)),angle;
        delta=Scanvolver._polarization_angle_delta_output(cache.cfg))
    value=cache.pair_mode===:none ? prepare_detector_beam(cache.cp,packed,cache.cfg;precision=cache.precision) :
                                  prepare_pair_channels(cache,packed)
    bytes=Base.summarysize(value)
    cache.peak_live_bytes=max(cache.peak_live_bytes,cache.bytes+bytes)
    while !isempty(cache.order) && cache.bytes+bytes>cache.budget
        evicted=popfirst!(cache.order)
        cache.bytes-=pop!(cache.sizes,evicted);delete!(cache.values,evicted)
    end
    if bytes<=cache.budget
        cache.values[key]=value;cache.sizes[key]=bytes;push!(cache.order,key);cache.bytes+=bytes
        cache.peak_bytes=max(cache.peak_bytes,cache.bytes)
    end
    value
end
get_beam!(cache::PreparedBeamCache,index::Integer)=get_beam!(cache,(Int(index),0.0))
function get_beam!(cache::PreparedBeamCache,key::Tuple{Int,Float64})
    value=_get_beam_value!(cache,key)
    cache.pair_mode===:none ? value : value.intensity
end
get_pair_beams!(cache::PreparedBeamCache,index::Integer)=get_pair_beams!(cache,(Int(index),0.0))
function get_pair_beams!(cache::PreparedBeamCache,key::Tuple{Int,Float64})
    cache.pair_mode===:none && throw(ArgumentError("detector pair mode is disabled"))
    _get_beam_value!(cache,key)
end
cache_summary(c)=Dict("budget_bytes"=>c.budget,"peak_cached_object_bytes"=>c.peak_bytes,
    "peak_live_prepared_object_bytes"=>c.peak_live_bytes,"max_input_array_bytes"=>c.max_input_bytes,
    "hyperslab_reads"=>c.reads,"cache_hits"=>c.hits,"bank_beams"=>c.bank.nbeam,
    "detector_pair"=>String(c.pair_mode))
end
