module FalconsDeviceAdapter

# Experimental, pinned bridge. These private Falcons calls are confined to this
# file; the upstream public GPU API has not been adopted yet.
using CUDA, Falcons, TOML, Scanvolver, LinearAlgebra

export DevicePlan, device_block, sample_quaternion, pixel_index, close!, assert_pinned_environment, sample_hwp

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
    max_chunk_samples > 0 || throw(ArgumentError("max_chunk_samples must be positive"))
    host, indices = Falcons._plan_data(obs, coordinates, :all)
    data, owned = gpu_extension()._upload(host)
    return DevicePlan(host, data, owned, CUDA.device(), obs.n_samples,
                      length(indices), Int(max_chunk_samples), false)
end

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
