module GPUTimeBlocks

using CUDA,Falcons
using ..FalconsDeviceAdapter,..GPUPointingGeometry
export CoverageTable,build_coverage,selected_blocks,geometry_blocks,scan_signature

struct CoverageTable
    signature::Dict{String,Any}
    block_size::Int
    minimum_pixel::Vector{Int32}
    maximum_pixel::Vector{Int32}
    pixel_block_ends::Vector{Int32}
    expected_hits::Vector{Int64}
    observed_beta_max::Union{Nothing,Float64}
    measurement_fingerprint::Union{Nothing,String}
end
CoverageTable(signature,block_size,low,high,ends,hits)=CoverageTable(signature,block_size,low,high,ends,hits,nothing,nothing)
CoverageTable(signature,block_size,low,high)=CoverageTable(signature,block_size,low,high,Int32[],Int64[])

function scan_signature(plan,grid,detector)
    p=plan.host
    p.attitude isa SpinningScanningStrategy || throw(ArgumentError("coverage currently supports analytic attitudes"))
    p.perturbation===nothing || throw(ArgumentError("coverage currently excludes time-series perturbations"))
    all(iszero,p.dets.len) || throw(ArgumentError("coverage currently requires constant detector poses"))
    components(q)=[q.x,q.y,q.z,q.w]
    return Dict{String,Any}("samples"=>plan.nsamples,"npix"=>length(grid.theta),"detector"=>detector,
        "scan"=>[getfield(p.attitude,f) for f in fieldnames(typeof(p.attitude))],
        "start_time"=>p.start_time_s,"dt"=>p.dt,"bore"=>components(p.b),"coordinates"=>components(p.g),
        "galactic"=>p.galactic,"interpolated"=>p.interp,
        "anchor_grid"=>[p.anchor_j0,p.anchor_tsim,p.anchor_dt,p.anchor_t0,p.anchor_rate,p.n_anchors],"detectors"=>[components(q) for q in p.dets.constant])
end

struct SparseBlocks{V}
    ids::V
    block_size::Int
end
@inline GPUPointingGeometry.sample_index(source::SparseBlocks,i)=
    (Int(source.ids[(i-1)÷source.block_size+1])-1)*source.block_size+(i-1)%source.block_size+1

function geometry_blocks(plan,grid,ids::AbstractVector{<:Integer},block_size::Integer;
                         detector::Int=1,pointing_error=nothing,beta_limit::Real=Inf,gain_error=nothing,gain_delta::Bool=false)
    scan_signature(plan,grid,detector)
    block_size>0 || throw(ArgumentError("block size must be positive"))
    isempty(ids) && throw(ArgumentError("empty block batch"))
    issorted(ids) && allunique(ids) || throw(ArgumentError("block ids must be sorted and unique"))
    1<=first(ids)<=last(ids)<=cld(plan.nsamples,block_size) || throw(ArgumentError("invalid block id"))
    first_sample=(Int(first(ids))-1)*block_size+1
    FalconsDeviceAdapter.check_range(plan,first_sample:first_sample,detector)
    grid.closed && throw(ArgumentError("pixel grid is closed"))
    CUDA.device()==grid.device || throw(ArgumentError("pixel grid is on another device"))
    tail=last(ids)==cld(plan.nsamples,block_size) ? cld(plan.nsamples,block_size)*block_size-plan.nsamples : 0
    n=length(ids)*block_size-tail
    n<=plan.max_chunk_samples || throw(ArgumentError("block batch exceeds chunk capacity"))
    d_ids=out=bad=nothing
    try
        d_ids=CuArray(Int32.(ids))
        out,bad=GPUPointingGeometry.allocate_geometry(n,plan.host.has_hwp,gain_error,gain_delta)
        source=SparseBlocks(CUDA.cudaconvert(d_ids),Int(block_size))
        # Exact and analytic interpolation modes borrow the same resident plan.
        # Interpolation anchors are evaluated on device for each sample pair.
        device_block(plan,first_sample:first_sample,detector) do data
            GC.@preserve d_ids begin
                @cuda threads=256 blocks=min(cld(n,256),65535) GPUPointingGeometry.geometry_kernel!(
                    out.pixel,out.psi,out.alpha,out.beta,out.gamma,bad,data,grid.theta,grid.phi,
                    grid.resolution,source,detector,n,hasproperty(out,:eta) ? out.eta : nothing,
                    pointing_error,Float64(beta_limit),get(out,:gain_mean,nothing),get(out,:gain_diff,nothing),gain_error,gain_delta)
                CUDA.synchronize()
            end
        end
        GPUPointingGeometry.check_geometry_error(Array(bad)[1], beta_limit)
        return out
    catch
        out===nothing || free_chunk!(out);rethrow()
    finally
        CUDA.synchronize()
        d_ids===nothing || CUDA.unsafe_free!(d_ids)
        bad===nothing || CUDA.unsafe_free!(bad)
    end
end

function coverage_kernel!(minimum_pixel,maximum_pixel,pixels,block_size)
    j=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if j<=length(minimum_pixel)
        lo=typemax(Int32);hi=Int32(0)
        for i in ((j-1)*block_size+1):min(j*block_size,length(pixels))
            p=Int32(pixels[i]);lo=min(lo,p);hi=max(hi,p)
        end
        minimum_pixel[j]=lo;maximum_pixel[j]=hi
    end
    return nothing
end

"""
Build conservative per-detector coverage with one GPU scan and bounded host metadata.
`other_errors` lists further pointing errors of the same scan. They hit the same
nominal pixels, and only their largest beta is checked and measured.
"""
@inline function pixel_block_index(ends,pixel)
    lo=1;hi=length(ends)
    while lo<hi
        mid=(lo+hi)>>>1
        if pixel<=ends[mid];hi=mid;else;lo=mid+1;end
    end
    lo
end
function block_hits_kernel!(hits,ends,pixels)
    i=(Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    stride=Int(gridDim().x)*Int(blockDim().x)
    while i<=length(pixels)
        block=pixel_block_index(ends,pixels[i])
        CUDA.atomic_add!(pointer(hits,block),Int64(1))
        i+=stride
    end
    nothing
end

function build_coverage(plan,grid,block_size::Integer;detector::Int=1,pixel_blocks=nothing,
                        pointing_error=nothing,beta_limit::Real=Inf,measurement_fingerprint=nothing,other_errors=())
    signature=scan_signature(plan,grid,detector)
    0<block_size<=plan.max_chunk_samples || throw(ArgumentError("invalid coverage block size"))
    nblocks=cld(plan.nsamples,block_size)
    lows=Vector{Int32}(undef,nblocks);highs=similar(lows)
    ends=Int32[]
    if pixel_blocks!==nothing
        next_pixel=1
        for block in pixel_blocks
            block.first_pixel==next_pixel && block.last_pixel>=next_pixel || throw(ArgumentError("verification blocks must partition the whole pixel grid"))
            push!(ends,Int32(block.last_pixel));next_pixel=block.last_pixel+1
        end
        next_pixel==length(grid.theta)+1 || throw(ArgumentError("verification blocks must cover all pixels"))
    end
    observed_beta_max=measurement_fingerprint===nothing ? nothing : 0.0
    device_ends=device_hits=nothing
    try
    if !isempty(ends)
        device_ends=CuArray(ends);device_hits=CUDA.zeros(Int64,length(ends))
    end
    stride=(plan.max_chunk_samples÷block_size)*block_size
    for first_sample in 1:stride:plan.nsamples
        range=first_sample:min(first_sample+stride-1,plan.nsamples)
        chunk=geometry_chunk(plan,grid,range;detector,pointing_error,beta_limit,
            measure_joint_beta=measurement_fingerprint!==nothing)
        nb=cld(length(range),block_size)
        lo=hi=nothing
        try
            if observed_beta_max!==nothing
                observed_beta_max=max(observed_beta_max,Float64(maximum(chunk.beta)))
            end
            lo=CuArray{Int32}(undef,nb);hi=similar(lo)
            @cuda threads=256 blocks=cld(nb,256) coverage_kernel!(lo,hi,chunk.pixel,Int(block_size))
            if device_hits!==nothing
                @cuda threads=256 blocks=min(cld(length(chunk.pixel),256),65535) block_hits_kernel!(device_hits,device_ends,chunk.pixel)
            end
            offset=(first_sample-1)÷block_size
            lows[offset+1:offset+nb]=Array(lo);highs[offset+1:offset+nb]=Array(hi)
            for other_error in other_errors
                other=geometry_chunk(plan,grid,range;detector,pointing_error=other_error,beta_limit,
                    measure_joint_beta=measurement_fingerprint!==nothing)
                try
                    observed_beta_max===nothing || (observed_beta_max=max(observed_beta_max,Float64(maximum(other.beta))))
                finally
                    CUDA.synchronize();free_chunk!(other)
                end
            end
        finally
            CUDA.synchronize()
            lo===nothing || CUDA.unsafe_free!(lo);hi===nothing || CUDA.unsafe_free!(hi);free_chunk!(chunk)
        end
    end
    hits=device_hits===nothing ? Int64[] : Array(device_hits)
    isempty(hits) || sum(hits)==plan.nsamples || error("prepass pixel-block hit histogram does not match the observation")
    return CoverageTable(signature,Int(block_size),lows,highs,ends,hits,observed_beta_max,measurement_fingerprint)
    finally
        CUDA.synchronize()
        device_hits===nothing || CUDA.unsafe_free!(device_hits)
        device_ends===nothing || CUDA.unsafe_free!(device_ends)
    end
end

function selected_blocks(table::CoverageTable,plan,grid,pixels::UnitRange{Int};detector::Int=1)
    table.signature==scan_signature(plan,grid,detector) || throw(ArgumentError("coverage belongs to another scan, detector or grid"))
    1<=first(pixels)<=last(pixels)<=table.signature["npix"] || throw(ArgumentError("invalid pixel range"))
    return Int32.(findall((table.minimum_pixel .<=last(pixels)).&(table.maximum_pixel .>=first(pixels))))
end

end
