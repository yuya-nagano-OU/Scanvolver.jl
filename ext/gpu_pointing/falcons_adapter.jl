module FalconsDeviceAdapter

# Experimental, pinned bridge. These private Falcons calls are confined to this
# file; the upstream public GPU API has not been adopted yet.
using CUDA, Falcons, TOML, Scanvolver, LinearAlgebra

export DevicePlan, device_block, sample_quaternion, pixel_index, close!, assert_pinned_environment, sample_hwp
export DevicePlanCache,with_device_plan,plan_cache_summary

const FALCONS_REV = "09087784b3f7aff2085b6e8d221d1c4f53e2ef82"
gpu_extension() = Base.get_extension(Falcons, :FalconsCUDAExt)

function assert_pinned_environment()
    CUDA.functional() || error("T3/T4 requires a functional CUDA device; skipping is not success")
    pkgversion(CUDA) in (v"5.11.3",v"6.5.1") || error("the pinned GPU bridge requires tested CUDA.jl 5.11.3 or 6.5.1")
    pkgversion(Falcons) == v"1.1.0" || error("unsupported Falcons version")
    realpath(pkgdir(Scanvolver))==realpath(joinpath(@__DIR__,"..","..")) || error("load Scanvolver from this checkout")
    gpu_extension() === nothing && error("FalconsCUDAExt did not load")
    manifest = TOML.parsefile(joinpath(dirname(Base.active_project()), "Manifest.toml"))
    entry = only(manifest["deps"]["Falcons"])
    get(entry, "repo-rev", "") == FALCONS_REV || error("Falcons must be installed by URL at $FALCONS_REV")
    return nothing
end

mutable struct DevicePlan{H,D}
    host::H
    device_data::D
    owned::Vector{CuArray}
    device::CUDA.CuDevice
    nsamples::Int
    ndetectors::Int
    max_chunk_samples::Int
    closed::Bool
end

function DevicePlan(obs::Observation; coordinates=Ecliptic, max_chunk_samples=1 << 18)
    assert_pinned_environment()
    new_device_plan(obs;coordinates,max_chunk_samples)
end

function new_device_plan(obs::Observation; coordinates=Ecliptic, max_chunk_samples=1 << 18)
    max_chunk_samples > 0 || throw(ArgumentError("max_chunk_samples must be positive"))
    host, indices = Falcons._plan_data(obs, coordinates, :all)
    data, owned = gpu_extension()._upload(host)
    return DevicePlan(host, data, owned, CUDA.device(), obs.n_samples,
                      length(indices), Int(max_chunk_samples), false)
end

# Plans belong to one run and device. Retain a bounded prefix rather than
# evicting in a cyclic detector loop, which would produce repeated misses.
mutable struct DevicePlanCache{O,C,E}
    observations::O
    coordinates::C
    capacity::Int
    device::CUDA.CuDevice
    environment::E
    budget::Int
    values::Dict{Int,Any}
    bytes::Int
    peak_bytes::Int
    gpu_bytes::Int
    peak_gpu_bytes::Int
    builds::Int
    hits::Int
    requests::Int
    transient_builds::Int
    setup_seconds::Float64
    closed::Bool
end
function environment_files()
    project=Base.active_project()
    project===nothing && throw(ArgumentError("a pinned project is required"))
    (abspath(project),joinpath(dirname(abspath(project)),"Manifest.toml"))
end
function environment_stamp(paths)
    map(paths) do path
        s=stat(path);(s.size,s.mtime,s.ctime,s.inode)
    end
end
function DevicePlanCache(observations;coordinates=Ecliptic,max_chunk_samples=1<<18,budget=8<<20)
    budget>=0 && max_chunk_samples>0 || throw(ArgumentError("invalid plan cache budget or chunk capacity"))
    paths=environment_files();before=environment_stamp(paths)
    assert_pinned_environment()
    environment_files()==paths && before==environment_stamp(paths) || throw(ArgumentError("pinned environment changed during validation"))
    DevicePlanCache(observations,coordinates,Int(max_chunk_samples),CUDA.device(),(;paths,stamp=before),
        Int(budget),Dict{Int,Any}(),0,0,0,0,0,0,0,0,0.0,false)
end
function with_device_plan(f,cache::DevicePlanCache,index::Integer)
    started=time_ns()
    cache.closed && throw(ArgumentError("device plan cache is closed"))
    CUDA.device()==cache.device || throw(ArgumentError("device plan cache belongs to another CUDA device"))
    environment_files()==cache.environment.paths && environment_stamp(cache.environment.paths)==cache.environment.stamp ||
        throw(ArgumentError("pinned environment changed during this run; start a new run"))
    1<=index<=length(cache.observations) || throw(BoundsError(cache.observations,index))
    cache.requests+=1
    if haskey(cache.values,index)
        plan=cache.values[index];plan.closed && throw(ArgumentError("borrowed device plan was closed"))
        cache.hits+=1;cache.setup_seconds+=(time_ns()-started)/1e9
        return f(plan)
    end
    plan=new_device_plan(cache.observations[index];coordinates=cache.coordinates,max_chunk_samples=cache.capacity)
    cache.builds+=1;retained=false
    try
        gpu=sum(sizeof,plan.owned;init=0)
        # Count the host plan, logical device payload and conservative wrapper
        # overhead. Allocator/library reserve remains separate in the model.
        charge=Base.summarysize(plan.host)+gpu+512+256length(plan.owned)
        if charge<=cache.budget-cache.bytes
            cache.values[Int(index)]=plan;retained=true
            cache.bytes+=charge;cache.gpu_bytes+=gpu
            cache.peak_bytes=max(cache.peak_bytes,cache.bytes);cache.peak_gpu_bytes=max(cache.peak_gpu_bytes,cache.gpu_bytes)
        else
            cache.transient_builds+=1
        end
        cache.setup_seconds+=(time_ns()-started)/1e9
        return f(plan)
    finally
        retained || close!(plan)
    end
end
function close!(cache::DevicePlanCache)
    cache.closed && return nothing
    failure=nothing
    for plan in values(cache.values)
        try;close!(plan);catch err;failure===nothing && (failure=err);end
    end
    empty!(cache.values);cache.bytes=0;cache.gpu_bytes=0;cache.closed=true
    failure===nothing || throw(failure)
    nothing
end
plan_cache_summary(cache)=Dict("budget_bytes"=>cache.budget,"peak_accounted_bytes"=>cache.peak_bytes,
    "peak_device_payload_bytes"=>cache.peak_gpu_bytes,"cached_plans"=>length(cache.values),
    "builds"=>cache.builds,"hits"=>cache.hits,"requests"=>cache.requests,"transient_builds"=>cache.transient_builds,
    "full_environment_validations"=>1,"host_setup_seconds"=>cache.setup_seconds)

function check_range(plan::DevicePlan, samples::UnitRange{Int}, detector::Int)
    plan.closed && throw(ArgumentError("device plan is closed"))
    CUDA.device() == plan.device || throw(ArgumentError("select the plan's CUDA device before evaluation"))
    1 <= detector <= plan.ndetectors || throw(ArgumentError("invalid detector index"))
    isempty(samples) && throw(ArgumentError("empty sample range"))
    1 <= first(samples) <= last(samples) <= plan.nsamples || throw(ArgumentError("sample range outside observation"))
    length(samples) <= plan.max_chunk_samples || throw(ArgumentError("range exceeds bounded chunk capacity"))
    return nothing
end

# For analytic constant-detector scans evaluate the two interpolation anchors
# on the device. This follows Falcons' anchor times and normalization, without
# uploading CPU anchor arrays or retaining anchors across the full scan.
struct AnalyticInterpolation{P}
    data::P
end
@inline function sample_quaternion(source::AnalyticInterpolation,k,n)
    p=source.data
    i,fi=Falcons._anchor_index(p,Falcons._plan_time(p,k))
    t0=p.anchor_tsim+(p.anchor_j0+i)*p.anchor_dt
    t1=p.anchor_tsim+(p.anchor_j0+i+1)*p.anchor_dt
    a=normalize(Falcons._boresight_at(p,t0)*p.dets.constant[n])
    b=normalize(Falcons._boresight_at(p,t1)*p.dets.constant[n])
    Falcons.slerp(a,b,fi-i)
end
@inline sample_hwp(source::AnalyticInterpolation,k)=Falcons._hwp_at(source.data,k)

function device_analytic_interpolation(plan)
    p=plan.host
    p.interp && p.attitude isa SpinningScanningStrategy && p.perturbation===nothing && all(iszero,p.dets.len)
end

function device_block(f, plan::DevicePlan, samples::UnitRange{Int}, detector::Int)
    check_range(plan, samples, detector)
    data, anchors = device_analytic_interpolation(plan) ?
        (AnalyticInterpolation(plan.device_data),nothing) :
        gpu_extension()._device_block(plan.device_data, plan.host, first(samples), last(samples))
    # data contains non-owning CuDeviceArrays; retain their CuArray owners
    # across both kernel launch and completion, including exception paths.
    GC.@preserve plan anchors begin
        try
            return f(data)
        finally
            CUDA.synchronize()
            gpu_extension()._free!(anchors)
        end
    end
end

@inline sample_hwp(data,k)=Falcons._hwp_at(data,k)

@inline sample_quaternion(data, sample, detector) = Falcons._sample_quat(data, sample, detector)
@inline pixel_index(resolution,theta,phi) = Falcons._ang2pix_ring(resolution,theta,phi)

function close!(plan::DevicePlan)
    plan.closed && return nothing
    previous = CUDA.device()
    try
        CUDA.device!(plan.device)
        CUDA.synchronize()
        foreach(CUDA.unsafe_free!, plan.owned)
        empty!(plan.owned)
        plan.closed = true
    finally
        CUDA.device!(previous)
    end
    return nothing
end

end
