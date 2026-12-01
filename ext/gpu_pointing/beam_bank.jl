module StreamingBeamBank
using HDF5,Scanvolver
using ..StreamingSkyBank: file_stamp,assert_unchanged
using ..PointingHWPConfig: prepare_detector_beam
export H5BeamBank,PreparedBeamCache,get_beam!,cache_summary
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
    budget::Int
    values::Dict{Int,Any}
    order::Vector{Int}
    sizes::Dict{Int,Int}
    bytes::Int
    peak_bytes::Int
    peak_live_bytes::Int
    reads::Int
    hits::Int
    max_input_bytes::Int
end
function PreparedBeamCache(bank,cp,cfg;precision=Float64,budget=256<<20)
    budget>=0 || throw(ArgumentError("beam cache budget must be nonnegative"))
    PreparedBeamCache(bank,cp,cfg,precision,Int(budget),Dict{Int,Any}(),Int[],Dict{Int,Int}(),0,0,0,0,0,0)
end
function get_beam!(cache::PreparedBeamCache,index::Integer)
    bank=cache.bank
    1<=index<=bank.nbeam || throw(BoundsError(1:bank.nbeam,index))
    assert_unchanged(bank)
    if haskey(cache.values,index)
        cache.hits+=1
        deleteat!(cache.order,findfirst(==(index),cache.order));push!(cache.order,index)
        return cache.values[index]
    end
    raw=h5open(bank.path,"r") do f;f["blm_teb"][:,:,index];end
    assert_unchanged(bank)
    all(isfinite,raw) || throw(ArgumentError("beam coefficients must be finite"))
    cache.reads+=1;cache.max_input_bytes=max(cache.max_input_bytes,sizeof(raw))
    value=prepare_detector_beam(cache.cp,permutedims(raw,(2,1)),cache.cfg;precision=cache.precision)
    bytes=Base.summarysize(value)
    cache.peak_live_bytes=max(cache.peak_live_bytes,cache.bytes+bytes)
    while !isempty(cache.order) && cache.bytes+bytes>cache.budget
        evicted=popfirst!(cache.order)
        cache.bytes-=pop!(cache.sizes,evicted);delete!(cache.values,evicted)
    end
    if bytes<=cache.budget
        cache.values[index]=value;cache.sizes[index]=bytes;push!(cache.order,index);cache.bytes+=bytes
        cache.peak_bytes=max(cache.peak_bytes,cache.bytes)
    end
    value
end
cache_summary(c)=Dict("budget_bytes"=>c.budget,"peak_cached_object_bytes"=>c.peak_bytes,
    "peak_live_prepared_object_bytes"=>c.peak_live_bytes,"max_input_array_bytes"=>c.max_input_bytes,
    "hyperslab_reads"=>c.reads,"cache_hits"=>c.hits,"bank_beams"=>c.bank.nbeam)
end
