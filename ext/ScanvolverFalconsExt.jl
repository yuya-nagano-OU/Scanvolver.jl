module ScanvolverFalconsExt
using Scanvolver,Falcons
include("gpu_pointing/falcons_adapter.jl")
include("gpu_pointing/gpu_geometry.jl")
include("gpu_pointing/gpu_moments.jl")
include("gpu_pointing/gpu_blocks.jl")
include("gpu_pointing/on_the_fly.jl")

function Scanvolver.convolve_pointing_to_hdf5(cfg::AbstractDict,input_dir::AbstractString,output_dir::AbstractString;kwargs...)
    GPUOnTheFly.convolve_case(cfg,input_dir,output_dir;kwargs...)
end
end
