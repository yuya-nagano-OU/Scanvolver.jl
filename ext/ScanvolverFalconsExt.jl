module ScanvolverFalconsExt
using Scanvolver,Falcons
include("gpu_pointing/falcons_adapter.jl")
include("gpu_pointing/gpu_geometry.jl")
include("gpu_pointing/gpu_moments.jl")
include("gpu_pointing/gpu_blocks.jl")
include("gpu_pointing/on_the_fly.jl")
include("gpu_pointing/parallel.jl")

function Scanvolver.plan_pointing_convolution(cfg::AbstractDict,input_dir::AbstractString;kwargs...)
    GPUOnTheFly.plan_case(cfg,input_dir;kwargs...)
end

function Scanvolver.convolve_pointing_to_hdf5(cfg::AbstractDict,input_dir::AbstractString,output_dir::AbstractString;devices=nothing,kwargs...)
    devices===nothing ? GPUOnTheFly.convolve_case(cfg,input_dir,output_dir;kwargs...) :
                        GPUParallelCases.parallel_case(cfg,input_dir,output_dir,devices;kwargs...)
end
function Scanvolver.merge_pointing_hdf5(paths::AbstractVector{<:AbstractString},output_dir::AbstractString;kwargs...)
    GPUParallelCases.merge_pointing_shards(paths,output_dir;kwargs...)
end
end
