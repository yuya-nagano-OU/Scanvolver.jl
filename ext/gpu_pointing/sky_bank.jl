module StreamingSkyBank
using HDF5,Scanvolver
export H5SkyBank,load_sky_batch,sky_batches,file_stamp,assert_unchanged,PackedSkyCache,get_sky!,sky_cache_summary

"A harmonic bank descriptor; construction reads dataset metadata, not the bank."
struct H5SkyBank
    path::String
    nalm::Int
    nsky::Int
    lmax::Int
    stamp::Tuple
end
function file_stamp(path)
    info=stat(path)
    (info.size,info.mtime,info.ctime,info.inode)
end
function assert_unchanged(bank)
    file_stamp(bank.path)==bank.stamp || throw(ArgumentError("harmonic bank changed during the run: $(bank.path)"))
    nothing
end
function H5SkyBank(path::AbstractString,lmax::Integer;coordinates=nothing)
    lmax>=0 || throw(ArgumentError("invalid lmax"))
    before=file_stamp(path)
    h5open(path,"r") do f
        attrs=HDF5.attributes(f)
        if coordinates!==nothing && haskey(attrs,"coordinates")
            lowercase(string(read(attrs["coordinates"])))==lowercase(string(coordinates)) ||
                throw(ArgumentError("sky-file coordinate metadata disagrees with the configured sky frame"))
        end
        haskey(f,"alm_teb") || throw(ArgumentError("missing alm_teb dataset"))
        shape=size(f["alm_teb"])
        length(shape)==3 && shape[2]==3 && shape[3]>0 ||
            throw(DimensionMismatch("alm_teb must have Julia axes (alm,TEB,sky)"))
        shape[1]==(lmax+1)*(lmax+2)÷2 || throw(DimensionMismatch("alm packing does not match lmax"))
        before==file_stamp(path) || throw(ArgumentError("sky input changed while opening"))
        H5SkyBank(abspath(path),shape[1],shape[3],Int(lmax),before)
    end
end
function sky_batches(bank::H5SkyBank,batch_size::Integer)
    batch_size>0 || throw(ArgumentError("sky batch size must be positive"))
    (i:min(i+batch_size-1,bank.nsky) for i in 1:batch_size:bank.nsky)
end
function load_sky_batch(bank::H5SkyBank,cp,indices::UnitRange{Int};precision=Float64)
    1<=first(indices)<=last(indices)<=bank.nsky || throw(BoundsError(1:bank.nsky,indices))
    cp.numofsky==length(indices) && cp.lmax==bank.lmax || throw(DimensionMismatch("sky batch does not match convolution params"))
    assert_unchanged(bank)
    raw=h5open(bank.path,"r") do f
        # Hyperslab read: no array proportional to the full bank is allocated.
        f["alm_teb"][:,:,indices]
    end
    assert_unchanged(bank)
    all(isfinite,raw) || throw(ArgumentError("sky coefficients must be finite"))
    skies=[permutedims(raw[:,:,s],(2,1)) for s in axes(raw,3)]
    prepare_alm(cp,skies;precision)
end
"CPU packed-alm LRU; at most the budget plus the current input batch is live."
mutable struct PackedSkyCache
    bank::H5SkyBank
    precision::DataType
    budget::Int
    values::Dict{NTuple{4,Int},Any}
    sizes::Dict{NTuple{4,Int},Int}
    order::Vector{NTuple{4,Int}}
    bytes::Int
    peak_bytes::Int
    peak_live_bytes::Int
    reads::Int
    hits::Int
end
function PackedSkyCache(bank;precision=Float64,budget=2<<30)
    budget>=0 || throw(ArgumentError("sky cache budget must be nonnegative"))
    PackedSkyCache(bank,precision,Int(budget),Dict{NTuple{4,Int},Any}(),Dict{NTuple{4,Int},Int}(),NTuple{4,Int}[],0,0,0,0,0)
end
function get_sky!(cache::PackedSkyCache,cp,indices::UnitRange{Int})
    assert_unchanged(cache.bank)
    cp.numofsky==length(indices) && cp.lmax==cache.bank.lmax || throw(DimensionMismatch("cached sky batch metadata differs"))
    key=(first(indices),last(indices),cp.lstart,cp.lstop)
    if haskey(cache.values,key)
        cache.hits+=1
        deleteat!(cache.order,findfirst(==(key),cache.order));push!(cache.order,key)
        return cache.values[key]
    end
    prepared=load_sky_batch(cache.bank,cp,indices;precision=cache.precision)
    packed=Scanvolver._pack_alm_host(prepared)
    cache.reads+=1;bytes=Base.summarysize(packed)
    cache.peak_live_bytes=max(cache.peak_live_bytes,cache.bytes+bytes)
    while !isempty(cache.order) && cache.bytes+bytes>cache.budget
        evicted=popfirst!(cache.order);cache.bytes-=pop!(cache.sizes,evicted);delete!(cache.values,evicted)
    end
    if bytes<=cache.budget
        cache.values[key]=packed;cache.sizes[key]=bytes;push!(cache.order,key);cache.bytes+=bytes
        cache.peak_bytes=max(cache.peak_bytes,cache.bytes)
    end
    packed
end
sky_cache_summary(c)=Dict("budget_bytes"=>c.budget,"peak_cached_object_bytes"=>c.peak_bytes,
    "peak_live_packed_object_bytes"=>c.peak_live_bytes,"batch_reads"=>c.reads,"cache_hits"=>c.hits,"bank_skies"=>c.bank.nsky)

end
