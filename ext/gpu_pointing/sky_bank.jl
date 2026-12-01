module StreamingSkyBank
using HDF5,Scanvolver
export H5SkyBank,load_sky_batch,sky_batches,file_stamp,assert_unchanged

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
function H5SkyBank(path::AbstractString,lmax::Integer)
    lmax>=0 || throw(ArgumentError("invalid lmax"))
    before=file_stamp(path)
    h5open(path,"r") do f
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
end
